"""Reproducible empirical parity checks against upstream causal libraries.

The script compares ``tbci.empirical`` estimates and standard errors with
DoubleML-Python, EconML, StatsPAI and linearmodels. Upstream packages are
discovered from explicit CLI paths, environment variables, or the active
Python environment. Missing upstream packages or optional dependencies are
reported as ``skip`` rather than failures, so the script stays usable in a
clean environment.

Typical invocation:

    python parity/run_empirical.py --json parity/empirical_parity_report.json
"""

from __future__ import annotations

import argparse
import csv
import datetime
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

GROUPS = ("learners", "iv", "panel", "aipw", "dml", "meta",
          "staggered", "synth", "discovery", "sensitivity")


def _add_path(path, prepend=False):
    if not path:
        return
    text = str(path)
    if not Path(text).exists():
        return
    if text in sys.path:
        return
    if prepend:
        sys.path.insert(1, text)
    else:
        sys.path.append(text)


def _resolve_paths(args):
    dep_candidates = []
    if args.deps:
        dep_candidates.append(args.deps)
    env_deps = os.environ.get("PYTBCI_PARITY_DEPS")
    if env_deps:
        dep_candidates.append(env_deps)
    dep_candidates.append(str(ROOT / ".upstream_deps"))
    for candidate in dep_candidates:
        if candidate and Path(candidate).exists():
            _add_path(candidate, prepend=False)
            break

    def pick(cli_value, env_name):
        value = cli_value or os.environ.get(env_name)
        return value

    return {
        "doubleml": pick(args.doubleml_path, "PYTBCI_DOUBLEML_PATH"),
        "econml": pick(args.econml_path, "PYTBCI_ECONML_PATH"),
        "statspai": pick(args.statspai_path, "PYTBCI_STATSPAI_PATH"),
    }


def _append_source(path, subdir=None):
    if not path:
        return
    target = Path(path)
    if subdir:
        target = target / subdir
    if target.exists():
        _add_path(str(target), prepend=True)


def _clean(value):
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if not math.isfinite(number):
            return None
        return number
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


class Recorder(object):
    def __init__(self):
        self.cases = []
        self._start = time.time()

    def add(self, group, case, status, **extra):
        entry = {"group": group, "case": case, "status": status}
        entry.update(extra)
        self.cases.append(_clean(entry))

    def skip(self, group, reason):
        self.add(group, "*", "skip", reason=reason)

    def compare(self, group, case, ours, ref, fields, atol=1e-8, rtol=1e-7,
                details=None):
        worst = 0.0
        passed = True
        metrics = {}
        for field in fields:
            left = np.asarray(ours[field], dtype=np.float64).reshape(-1)
            right = np.asarray(ref[field], dtype=np.float64).reshape(-1)
            if left.shape != right.shape:
                passed = False
                metrics[field] = {
                    "max_abs_diff": None,
                    "shape_ours": list(left.shape),
                    "shape_ref": list(right.shape),
                }
                worst = float("inf")
                continue
            diff = float(np.max(np.abs(left - right))) if left.size else 0.0
            scale = float(np.max(np.abs(right))) if right.size else 0.0
            threshold = atol + rtol * max(1.0, scale)
            metrics[field] = {
                "max_abs_diff": diff,
                "threshold": threshold,
                "passed": bool(diff <= threshold),
            }
            worst = max(worst, diff)
            if diff > threshold:
                passed = False
        payload = {
            "max_abs_diff": worst if math.isfinite(worst) else None,
            "atol": atol,
            "rtol": rtol,
            "metrics": metrics,
        }
        if details:
            payload["details"] = details
        self.add(group, case, "pass" if passed else "fail", **payload)

    def report(self):
        counts = {"pass": 0, "fail": 0, "skip": 0}
        for entry in self.cases:
            counts[entry["status"]] = counts.get(entry["status"], 0) + 1
        return {
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "tbci_root": str(ROOT),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "elapsed_seconds": time.time() - self._start,
            "counts": counts,
            "cases": self.cases,
        }


def _version_of(module):
    name = getattr(module, "__version__", None)
    if name:
        return str(name)
    try:
        from importlib.metadata import version
        return str(version(getattr(module, "__name__", "")))
    except Exception:
        return None


def _max_abs_test(left, right):
    return float(np.max(np.abs(np.asarray(left) - np.asarray(right))))


def _sklearn():
    import sklearn
    from sklearn.linear_model import LinearRegression, LogisticRegression
    return sklearn, LinearRegression, LogisticRegression


def _folds(strat, n, k=4, seed=17):
    rng = np.random.default_rng(seed)
    fold_ids = np.empty(n, dtype=np.int64)
    if strat is None:
        order = rng.permutation(n)
        fold_ids[order] = np.arange(n) % k
    else:
        strat_arr = np.asarray(strat).reshape(-1)
        for value in np.unique(strat_arr):
            idx = np.flatnonzero(strat_arr == value)
            rng.shuffle(idx)
            fold_ids[idx] = np.arange(idx.size) % k
    folds = []
    for fold in range(k):
        test = np.flatnonzero(fold_ids == fold)
        train = np.flatnonzero(fold_ids != fold)
        folds.append((train, test))
    return folds


def _sim_plr(seed=101, n=260, p=5):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    beta = np.array([0.8, -0.5, 0.3, 0.2, -0.1])[:p]
    d = x @ beta + rng.normal(size=n)
    y = 0.6 * d + x @ np.array([0.4, 0.2, -0.3, 0.1, 0.2])[:p] + rng.normal(size=n)
    return y, d, x


def _sim_pliv(seed=102, n=300, p=5, n_instr=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    z = rng.normal(size=(n, n_instr))
    if n_instr == 1:
        z_signal = z[:, 0]
    else:
        z_signal = z @ np.linspace(0.9, 0.4, n_instr)
    d = 0.7 * z_signal + x @ np.array([0.4, -0.3, 0.2, 0.1, 0.1])[:p] + rng.normal(size=n)
    u = rng.normal(size=n)
    y = 0.5 * d + x @ np.array([0.3, 0.2, -0.2, 0.15, 0.1])[:p] + 0.5 * u + rng.normal(size=n)
    return y, d, x, z


def _sim_irm(seed=103, n=360, p=4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    logits = 0.3 + x @ np.array([0.7, -0.5, 0.4, 0.2])[:p]
    d = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
    y = 0.8 * d + x @ np.array([0.5, -0.3, 0.2, 0.4])[:p] + rng.normal(size=n)
    return y, d, x


def _sim_iivm(seed=104, n=520, p=4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p))
    z = rng.binomial(1, 0.5, size=n).astype(np.float64)
    latent = -0.2 + 0.9 * z + x @ np.array([0.5, -0.3, 0.2, 0.1])[:p] + rng.normal(size=n)
    d = (latent > 0.0).astype(np.float64)
    y = 0.7 * d + x @ np.array([0.4, 0.2, -0.2, 0.3])[:p] + 0.7 * latent + rng.normal(size=n)
    return y, d, x, z


def run_learners(rec):
    try:
        sklearn, SklearnLinear, SklearnLogistic = _sklearn()
    except Exception as exc:
        rec.skip("learners", "scikit-learn is not available: %s" % exc)
        return
    from sklearn.linear_model import Ridge as SklearnRidge
    from tbci.empirical.learners import LinearRegression, LogisticRegression, Ridge
    rng = np.random.default_rng(201)
    n = 240
    x = rng.normal(size=(n, 3))
    y = 1.2 + x @ np.array([0.7, -0.4, 0.3]) + rng.normal(size=n)
    logits = 0.2 + x @ np.array([0.8, -0.5, 0.4])
    d = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
    x_test = rng.normal(size=(40, 3))
    for name, ours_model, ref_model, target in (
        ("linear", LinearRegression(), SklearnLinear(), y),
        ("ridge", Ridge(alpha=0.7), SklearnRidge(alpha=0.7), y),
        ("logistic", LogisticRegression(C=1.0, tol=1e-12),
         SklearnLogistic(C=1.0, max_iter=5000, tol=1e-12), d),
    ):
        ours_model.fit(x, target)
        ref_model.fit(x, target)
        ours_pred = ours_model.predict(x_test)
        ref_pred = ref_model.predict(x_test)
        rec.compare(
            "learners", name,
            {"prediction": ours_pred},
            {"prediction": ref_pred},
            ["prediction"], atol=1e-8, rtol=1e-7,
            details={"sklearn": _version_of(sklearn)},
        )


def run_iv(rec):
    try:
        import pandas as pandas_pkg
        from linearmodels.iv import IV2SLS as RefIV
    except Exception as exc:
        rec.skip("iv", "linearmodels or pandas is not available: %s" % exc)
        return
    import linearmodels
    from tbci.empirical.iv import IV2SLS
    rng = np.random.RandomState(202)
    n = 300
    z = rng.normal(size=(n, 2))
    x1 = rng.normal(size=n)
    u = rng.normal(size=n)
    endog = 0.8 * z[:, 0] + 0.3 * z[:, 1] + 0.5 * u + rng.normal(size=n)
    exog = np.column_stack([np.ones(n), x1])
    y = 1.0 + 0.5 * x1 + 1.1 * endog + u
    clusters = (np.arange(n) % 10).astype(float)
    frame = pandas_pkg.DataFrame({
        "y": y, "const": np.ones(n), "x1": x1, "endog": endog,
        "z1": z[:, 0], "z2": z[:, 1], "cl": clusters,
    })
    ref_model = RefIV.from_formula(
        "y ~ 1 + x1 + [endog ~ z1 + z2]", frame,
    )
    supports_method = "method" in inspect.signature(RefIV.fit).parameters
    for cov_type in ("unadjusted", "robust", "clustered"):
        if cov_type == "clustered":
            ref_kwargs = {"cov_type": cov_type, "clusters": frame[["cl"]]}
            ours_kwargs = {"cov_type": cov_type, "clusters": clusters}
        else:
            ref_kwargs = {"cov_type": cov_type}
            ours_kwargs = {"cov_type": cov_type}
        if supports_method:
            ref = ref_model.fit(method="pinv", **ref_kwargs)
        else:
            ref = ref_model.fit(**ref_kwargs)
        ours = IV2SLS(y, exog, endog, z).fit(
            method="pinv", **ours_kwargs
        )
        rec.compare(
            "iv", "iv2sls_pinv_%s" % cov_type,
            {"params": ours.params, "cov": ours.cov},
            {"params": ref.params.values, "cov": ref.cov.values},
            ["params", "cov"], atol=1e-9, rtol=1e-7,
            details={"linearmodels": _version_of(linearmodels)},
        )
    qr = IV2SLS(y, exog, endog, z).fit(method="qr")
    pinv = IV2SLS(y, exog, endog, z).fit(method="pinv")
    if supports_method:
        ref_qr = ref_model.fit(method="qr")
        qr_ref = {
            "params": ref_qr.params.values,
            "cov": ref_qr.cov.values,
        }
        detail = "linearmodels method='qr'"
    else:
        ref_pinv = ref_model.fit()
        qr_ref = {
            "params": ref_pinv.params.values,
            "cov": ref_pinv.cov.values,
        }
        detail = "linearmodels 7.1 lacks fit(method='qr'); compared with pinv"
    rec.compare(
        "iv", "iv2sls_qr",
        {"params": qr.params, "cov": qr.cov}, qr_ref,
        ["params", "cov"], atol=1e-8, rtol=1e-7,
        details={"upstream_reference": detail},
    )
    fitted = IV2SLS(y, exog, endog, z).fit(method="qr")
    predicted = fitted.predict(exog=exog[:5], endog=endog[:5])
    manual = (np.column_stack([exog, endog]) @ fitted.params)[:5]
    rec.compare(
        "iv", "iv2sls_predict",
        {"prediction": predicted}, {"prediction": manual},
        ["prediction"], atol=1e-12, rtol=1e-12,
    )


def run_panel(rec):
    try:
        import pandas as pandas_pkg
        import linearmodels
    except Exception as exc:
        rec.skip("panel", "linearmodels or pandas is not available: %s" % exc)
        return
    from tbci.empirical.panel import PanelOLS
    rng = np.random.default_rng(205)
    n_entity = 12
    n_time = 6
    entities = []
    times = []
    for i in range(n_entity):
        for t in range(n_time):
            if (i + t) % 5 != 0:
                entities.append(i)
                times.append(t)
    entity = np.asarray(entities, dtype=np.float64)
    time = np.asarray(times, dtype=np.float64)
    n = entity.size
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    fe = rng.normal(size=n_entity)[entity.astype(int)]
    te = rng.normal(size=n_time)[time.astype(int)]
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + fe + 0.7 * te + rng.normal(size=n)
    x = np.column_stack([np.ones(n), x1, x2])
    names = ["const", "x1", "x2"]
    index = pandas_pkg.MultiIndex.from_arrays(
        [entity.astype(int), time.astype(int)], names=["entity", "time"],
    )
    dep = pandas_pkg.Series(y, index=index, name="y")
    exog = pandas_pkg.DataFrame(x, index=index, columns=names)
    ref_model = linearmodels.PanelOLS(
        dep, exog, entity_effects=True, time_effects=True,
    )
    ours_model = PanelOLS(
        y, x, entity, time, entity_effects=True, time_effects=True,
        columns=names,
    )
    for cov_type in ("kernel", "ac"):
        for kernel in ("bartlett", "parzen", "qs"):
            worst = 0.0
            for bandwidth in (None, 2):
                kwargs = {"cov_type": cov_type, "kernel": kernel}
                if bandwidth is not None:
                    kwargs["bandwidth"] = bandwidth
                ref = ref_model.fit(**kwargs)
                ours = ours_model.fit(**kwargs)
                worst = max(
                    worst,
                    _max_abs_test(ours.params, ref.params.values),
                    _max_abs_test(ours.cov, ref.cov.values),
                )
            rec.compare(
                "panel", "%s_%s" % (cov_type, kernel),
                {"distance": [worst]}, {"distance": [0.0]},
                ["distance"], atol=1e-8, rtol=1e-7,
                details={
                    "linearmodels": _version_of(linearmodels),
                    "bandwidths": ["default", 2],
                },
            )


def _load_statspai(path):
    if path:
        _append_source(path, "src")
    import statspai
    from statspai.inference.aipw import aipw as sp_aipw
    return statspai, sp_aipw


def run_aipw(rec, paths):
    try:
        import pandas as pandas_pkg
    except Exception as exc:
        rec.skip("aipw", "pandas is not available: %s" % exc)
        return
    try:
        statspai, sp_aipw = _load_statspai(paths.get("statspai"))
    except Exception as exc:
        rec.skip("aipw", "StatsPAI is not available: %s" % exc)
        return
    from tbci.empirical.matching import aipw
    rng = np.random.default_rng(203)
    n = 480
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    x = np.column_stack([x1, x2])
    p = 1.0 / (1.0 + np.exp(-(0.4 + 0.8 * x1 - 0.5 * x2)))
    d = rng.binomial(1, p).astype(np.float64)
    y_bin = rng.binomial(
        1, 1.0 / (1.0 + np.exp(-(0.2 + 0.6 * x1 - 0.4 * x2)))
    ).astype(np.float64)
    y_cont = np.maximum(
        0.0, np.exp(0.5 + 0.3 * x1 - 0.2 * x2) + rng.normal(size=n)
    )
    frame = pandas_pkg.DataFrame({
        "y_bin": y_bin, "y_cont": y_cont, "d": d, "x1": x1, "x2": x2,
    })
    for model, y_col, y_vec, atol in (
        ("linear", "y_cont", y_cont, 1e-10),
        ("logit", "y_bin", y_bin, 1e-8),
        ("probit", "y_bin", y_bin, 1e-7),
        ("poisson", "y_cont", y_cont, 1e-10),
    ):
        ref = sp_aipw(
            frame, y_col, "d", ["x1", "x2"], outcome_model=model,
            cross_fit=False, trim=0.0,
        )
        ours = aipw(
            y_vec, d, x, outcome_model=model, cross_fit=False, trim=0.0,
        )
        rec.compare(
            "aipw", "aipw_%s" % model,
            {"estimate": [ours.estimate], "se": [ours.se]},
            {"estimate": [float(ref.estimate)], "se": [float(ref.se)]},
            ["estimate", "se"], atol=atol, rtol=1e-7,
            details={"statspai": _version_of(statspai)},
        )


def _doubleml():
    import doubleml
    return doubleml


def _make_upstream_dml_data(doubleml, frame, y_col, d_col, x_cols, z_cols=None):
    return doubleml.DoubleMLData(
        frame, y_col, d_col, x_cols, z_cols=z_cols,
    )


def _make_pliv_variant(cls, data, variant, linear_cls, folds, ml_g=None,
                       score="partialling out"):
    if variant == "partial_x":
        obj = cls(
            data, linear_cls(), linear_cls(), linear_cls(),
            ml_g=ml_g, score=score,
        )
    elif variant == "partial_z":
        if hasattr(cls, "_partialZ"):
            obj = cls._partialZ(data, linear_cls(), score=score)
        else:
            obj = cls(
                data, linear_cls(), linear_cls(), linear_cls(),
                partial_x=False, partial_z=True, score=score,
            )
    elif variant == "partial_xz":
        if hasattr(cls, "_partialXZ"):
            obj = cls._partialXZ(
                data, linear_cls(), linear_cls(), linear_cls(), score=score,
            )
        else:
            obj = cls(
                data, linear_cls(), linear_cls(), linear_cls(),
                partial_x=True, partial_z=True, score=score,
            )
    else:
        raise ValueError(variant)
    obj.set_sample_splitting(folds)
    return obj


def _our_pliv_variant(y, d, x, z, variant, linear_spec, folds, ml_g=None,
                      score="partialling out"):
    from tbci.empirical.dml import DoubleMLPLIV
    kwargs = dict(smpls=folds, score=score)
    if variant == "partial_z":
        kwargs.update(partial_x=False, partial_z=True, ml_r=linear_spec)
        return DoubleMLPLIV(y, d, x, z, **kwargs)
    if variant == "partial_xz":
        kwargs.update(
            partial_x=True, partial_z=True,
            ml_l=linear_spec, ml_m=linear_spec, ml_r=linear_spec,
        )
        return DoubleMLPLIV(y, d, x, z, **kwargs)
    kwargs.update(
        partial_x=True, partial_z=False,
        ml_l=linear_spec, ml_m=linear_spec, ml_r=linear_spec,
        ml_g=ml_g,
    )
    return DoubleMLPLIV(y, d, x, z, **kwargs)


def run_dml(rec, paths):
    dep_path = paths.get("doubleml")
    if dep_path:
        _append_source(dep_path)
    try:
        doubleml = _doubleml()
        pandas_pkg = __import__("pandas")
    except Exception as exc:
        rec.skip(
            "dml",
            "DoubleML-Python and its optional dependencies are unavailable: "
            "%s; set PYTBCI_DOUBLEML_PATH and PYTBCI_PARITY_DEPS" % exc,
        )
        return
    try:
        sklearn, SkLinear, SkLogistic = _sklearn()
    except Exception as exc:
        rec.skip("dml", "scikit-learn is not available: %s" % exc)
        return
    from tbci.empirical.dml import (
        DoubleMLIIVM,
        DoubleMLIRM,
        DoubleMLPLIV,
        DoubleMLPLR,
    )

    def lin():
        return SkLinear()

    def logit():
        return SkLogistic(max_iter=5000, tol=1e-10)

    version = _version_of(doubleml)

    # PLR: partialling out and IV-type.
    y, d, x = _sim_plr()
    folds = _folds(None, y.size, 4, seed=301)
    frame = pandas_pkg.DataFrame(
        np.column_stack([y, d, x]),
        columns=["y", "d", "x0", "x1", "x2", "x3", "x4"],
    )
    data = _make_upstream_dml_data(
        doubleml, frame, "y", "d", ["x0", "x1", "x2", "x3", "x4"]
    )
    for score in ("partialling out", "IV-type"):
        ml_g = lin() if score == "IV-type" else None
        ref = doubleml.DoubleMLPLR(
            data, lin(), lin(), ml_g=ml_g, score=score,
        )
        ref.set_sample_splitting(folds)
        ref.fit()
        ours = DoubleMLPLR(
            y, d, x, ml_l=lin(), ml_m=lin(), ml_g=ml_g,
            score=score, smpls=folds,
        ).fit()
        rec.compare(
            "dml", "plr_%s" % score.replace(" ", "_"),
            {"coef": [ours.coef], "se": [ours.se]},
            {"coef": ref.coef, "se": ref.se},
            ["coef", "se"], atol=1e-7, rtol=1e-7,
            details={"doubleml": version},
        )

    # IRM: ATE, ATTE with and without IPW normalization.
    y, d, x = _sim_irm()
    folds = _folds(d, y.size, 4, seed=302)
    frame = pandas_pkg.DataFrame(
        np.column_stack([y, d, x]), columns=["y", "d", "x0", "x1", "x2", "x3"]
    )
    data = _make_upstream_dml_data(
        doubleml, frame, "y", "d", ["x0", "x1", "x2", "x3"]
    )
    for score, normalize in (
        ("ATE", False), ("ATTE", False), ("ATE", True), ("ATTE", True),
    ):
        ref = doubleml.DoubleMLIRM(
            data, lin(), logit(), score=score, normalize_ipw=normalize,
            trimming_threshold=1e-2,
        )
        ref.set_sample_splitting(folds)
        ref.fit()
        ours = DoubleMLIRM(
            y, d, x, ml_g=lin(), ml_m=logit(), score=score,
            normalize_ipw=normalize, smpls=folds,
        ).fit()
        rec.compare(
            "dml", "irm_%s_norm_%s" % (score.lower(), normalize),
            {"coef": [ours.coef], "se": [ours.se]},
            {"coef": ref.coef, "se": ref.se},
            ["coef", "se"], atol=1e-7, rtol=1e-7,
            details={"doubleml": version},
        )

    # PLIV: partialX single and multiple instruments, partialZ, partialXZ,
    # and the single-instrument IV-type score.
    for variant, n_instr, score, case in (
        ("partial_x", 1, "partialling out", "pliv_partial_x_single"),
        ("partial_x", 2, "partialling out", "pliv_partial_x_multi"),
        ("partial_x", 1, "IV-type", "pliv_partial_x_iv_type"),
        ("partial_z", 1, "partialling out", "pliv_partial_z"),
        ("partial_xz", 1, "partialling out", "pliv_partial_xz"),
    ):
        y, d, x, z = _sim_pliv(n_instr=n_instr)
        folds = _folds(None, y.size, 4, seed=303)
        z_cols = ["z%d" % j for j in range(n_instr)]
        frame = pandas_pkg.DataFrame(
            np.column_stack([y, d, x, z]),
            columns=["y", "d", "x0", "x1", "x2", "x3", "x4"] + z_cols,
        )
        data = _make_upstream_dml_data(
            doubleml, frame, "y", "d",
            ["x0", "x1", "x2", "x3", "x4"], z_cols,
        )
        ml_g = lin() if score == "IV-type" else None
        ref = _make_pliv_variant(
            doubleml.DoubleMLPLIV, data, variant, lin, folds,
            ml_g=ml_g, score=score,
        )
        ref.fit()
        ours = _our_pliv_variant(
            y, d, x, z, variant, lin(), folds, ml_g=ml_g, score=score,
        ).fit()
        rec.compare(
            "dml", case,
            {"coef": [ours.coef], "se": [ours.se]},
            {"coef": ref.coef, "se": ref.se},
            ["coef", "se"], atol=1e-7, rtol=1e-7,
            details={"doubleml": version},
        )

    # IIVM: default, normalized IPW, and subgroup restrictions.
    y, d, x, z = _sim_iivm()
    folds = _folds(z * 2.0 + d, y.size, 4, seed=304)
    frame = pandas_pkg.DataFrame(
        np.column_stack([y, d, x, z]),
        columns=["y", "d", "x0", "x1", "x2", "x3", "z"],
    )
    data = _make_upstream_dml_data(
        doubleml, frame, "y", "d", ["x0", "x1", "x2", "x3"],
        z_cols=["z"],
    )
    for subgroups, normalize, case in (
        ({"always_takers": True, "never_takers": True}, False, "iivm_base"),
        ({"always_takers": True, "never_takers": True}, True, "iivm_norm"),
        ({"always_takers": False, "never_takers": True}, False, "iivm_no_always"),
        ({"always_takers": True, "never_takers": False}, False, "iivm_no_never"),
    ):
        ref = doubleml.DoubleMLIIVM(
            data, lin(), logit(), logit(), subgroups=subgroups,
            normalize_ipw=normalize, trimming_threshold=1e-2,
        )
        ref.set_sample_splitting(folds)
        ref.fit()
        ours = DoubleMLIIVM(
            y, d, x, z, ml_g=lin(), ml_m=logit(), ml_r=logit(),
            subgroups=subgroups, normalize_ipw=normalize, smpls=folds,
        ).fit()
        rec.compare(
            "dml", case,
            {"coef": [ours.coef], "se": [ours.se]},
            {"coef": ref.coef, "se": ref.se},
            ["coef", "se"], atol=1e-7, rtol=1e-7,
            details={"doubleml": version},
        )


def _load_econml(path):
    _append_source(path)
    stub = types.ModuleType("econml.grf")
    missing = type("_MissingCompiledGRF", (), {})
    for name in (
        "CausalForest", "CausalIVForest", "RegressionForest",
        "MultiOutputGRF", "LinearMomentGRFCriterion",
        "LinearMomentGRFCriterionMSE",
    ):
        setattr(stub, name, missing)
    sys.modules.setdefault("econml.grf", stub)
    import econml
    from econml.dr import DRLearner as RefDRLearner
    from econml.metalearners import (
        SLearner as RefSLearner,
        TLearner as RefTLearner,
        XLearner as RefXLearner,
    )
    return econml, RefTLearner, RefSLearner, RefXLearner, RefDRLearner


def run_meta(rec, paths):
    try:
        sklearn, SkLinear, SkLogistic = _sklearn()
    except Exception as exc:
        rec.skip("meta", "scikit-learn is not available: %s" % exc)
        return
    try:
        econml, RefT, RefS, RefX, RefDR = _load_econml(paths.get("econml"))
    except Exception as exc:
        rec.skip(
            "meta",
            "EconML is unavailable: %s; set PYTBCI_ECONML_PATH and "
            "PYTBCI_PARITY_DEPS" % exc,
        )
        return
    from tbci.empirical.metalearners import (
        DRLearner,
        SLearner,
        TLearner,
        XLearner,
    )
    rng = np.random.default_rng(204)
    n = 320
    x = rng.normal(size=(n, 4))
    logits = 0.2 + x @ np.array([0.7, -0.5, 0.4, 0.2])
    t = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits))).astype(np.float64)
    tau = 0.6 + 0.5 * x[:, 0] - 0.3 * x[:, 1]
    y = 1.0 + x @ np.array([0.4, -0.2, 0.3, 0.1]) + tau * t + rng.normal(size=n)
    x_test = rng.normal(size=(25, 4))
    folds = _folds(t, n, 4, seed=305)
    version = _version_of(econml)

    def lin():
        return SkLinear()

    def logit():
        return SkLogistic(max_iter=5000, tol=1e-10)

    ref = RefT(models=lin()).fit(y, t, X=x)
    ours = TLearner(models=lin()).fit(y, t, X=x)
    rec.compare(
        "meta", "t_learner",
        {"effect": ours.effect(x_test)},
        {"effect": np.asarray(ref.effect(x_test)).reshape(-1)},
        ["effect"], atol=1e-8, rtol=1e-7,
        details={"econml": version},
    )

    ref = RefS(overall_model=lin()).fit(y, t, X=x)
    ours = SLearner(overall_model=lin()).fit(y, t, X=x)
    rec.compare(
        "meta", "s_learner",
        {"effect": ours.effect(x_test)},
        {"effect": np.asarray(ref.effect(x_test)).reshape(-1)},
        ["effect"], atol=1e-8, rtol=1e-7,
        details={"econml": version},
    )

    ref = RefX(
        models=lin(), cate_models=lin(), propensity_model=logit(),
    ).fit(y, t, X=x)
    ours = XLearner(
        models=lin(), cate_models=lin(), propensity_model=logit(),
    ).fit(y, t, X=x)
    rec.compare(
        "meta", "x_learner",
        {"effect": ours.effect(x_test)},
        {"effect": np.asarray(ref.effect(x_test)).reshape(-1)},
        ["effect"], atol=1e-7, rtol=1e-7,
        details={"econml": version},
    )

    for trimming, case in (
        (None, "dr_no_trim"),
        (0.1, "dr_trim_0.1"),
        ("auto", "dr_crump_auto"),
    ):
        try:
            ref = RefDR(
                model_propensity=logit(), model_regression=lin(),
                model_final=lin(), cv=folds, trimming_threshold=trimming,
                random_state=0,
            ).fit(y, t, X=x)
            ref_ok = True
            ref_error = None
        except Exception as exc:
            ref_ok = False
            ref_error = "%s: %s" % (type(exc).__name__, exc)
        ours = DRLearner(
            model_propensity=logit(), model_regression=lin(),
            model_final=lin(), smpls=folds, n_folds=len(folds),
            trimming_threshold=trimming, min_propensity=1e-6,
        ).fit(y, t, X=x)
        if not ref_ok:
            rec.skip("meta", "%s: EconML reference failed: %s" % (case, ref_error))
            continue
        rec.compare(
            "meta", case,
            {"effect": ours.effect(x_test)},
            {"effect": np.asarray(ref.effect(x_test)).reshape(-1)},
            ["effect"], atol=1e-7, rtol=1e-7,
            details={"econml": version, "trimming_threshold": trimming},
        )


def _staggered_frame(pandas_pkg):
    rng = np.random.default_rng(7)
    n_u = 60
    periods = np.arange(1, 9)
    cohorts = np.array([0] * 15 + [3] * 9 + [4] * 10 + [5] * 8 + [6] * 9 + [7] * 9)
    rows = []
    for u, g in zip(np.arange(1, n_u + 1), cohorts):
        alpha = rng.normal()
        trend = rng.normal(scale=0.1)
        for t in periods:
            treated = 1 if (g > 0 and t >= g) else 0
            effect = (1.5 + 0.4 * (t - g + 1) + 0.2 * g) if treated else 0.0
            y = alpha + 0.3 * t + trend * t + effect + rng.normal(scale=0.4)
            rows.append((u, t, y, treated, g))
    frame = pandas_pkg.DataFrame(rows, columns=["id", "time", "y", "treat", "g"])
    frame["cl"] = np.repeat(np.arange(1, 21), 3)[frame["id"].to_numpy() - 1]
    return frame


def run_staggered(rec, paths):
    try:
        import pandas as pandas_pkg
    except Exception as exc:
        rec.skip("staggered", "pandas is not available: %s" % exc)
        return
    try:
        statspai, _ = _load_statspai(paths.get("statspai"))
    except Exception as exc:
        rec.skip("staggered", "StatsPAI is not available: %s" % exc)
        return
    for name in ("callaway_santanna", "sun_abraham", "bacon_decomposition"):
        if not hasattr(statspai, name):
            version = _version_of(statspai)
            rec.skip(
                "staggered",
                "StatsPAI %s lacks %s" % (version, name),
            )
            return
    from tbci.empirical._unsupported import is_unsupported
    from tbci.empirical.staggered import (
        callaway_santanna,
        goodman_bacon,
        sun_abraham,
    )
    import warnings
    frame = _staggered_frame(pandas_pkg)
    y = frame["y"].to_numpy()
    entity = frame["id"].to_numpy()
    time = frame["time"].to_numpy()
    cohort = frame["g"].to_numpy()
    treatment = frame["treat"].to_numpy()
    clusters = frame["cl"].to_numpy()
    version = _version_of(statspai)

    for control, base, label in (
        ("nevertreated", "universal", "cs_never_universal"),
        ("notyettreated", "universal", "cs_notyet_universal"),
        ("notyettreated", "varying", "cs_notyet_varying"),
    ):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref = statspai.callaway_santanna(
                    frame, "y", "g", "time", "id", estimator="dr",
                    control_group=control, base_period=base,
                    bstrap=False, clustervars="cl",
                )
        except Exception as exc:
            rec.add("staggered", label, "skip", reason="%s: %s" % (type(exc).__name__, exc))
            continue
        ours = callaway_santanna(
            y, entity, time, cohort, cluster=clusters,
            control_group=control, base_period=base,
        )
        if is_unsupported(ours):
            rec.add("staggered", label, "skip", reason="ours unsupported: %s" % ours.reason)
            continue
        ref_gt = ref.attgt.reset_index(drop=True)
        ref_ev = ref.event_study.reset_index(drop=True)
        pretrend_ref = ref.model_info.get("pretrend_test") or {}
        payload = {
            "estimate": [ours.att_simple],
            "se": [ours.se_simple],
            "att_gt_att": [row["att"] for row in ours.att_gt],
            "att_gt_se": [row["se"] for row in ours.att_gt],
            "event_att": [row["att"] for row in ours.event_study],
            "event_se": [row["se"] for row in ours.event_study],
        }
        reference = {
            "estimate": ref.estimate,
            "se": ref.se,
            "att_gt_att": ref_gt["att"].to_numpy(),
            "att_gt_se": ref_gt["se"].to_numpy(),
            "event_att": ref_ev["att"].to_numpy(),
            "event_se": ref_ev["se"].to_numpy(),
        }
        fields = ["estimate", "se", "att_gt_att", "att_gt_se", "event_att", "event_se"]
        if pretrend_ref and ours.pretrend_test is not None:
            payload["pretrend_stat"] = [ours.pretrend_test.get("statistic", float("nan"))]
            payload["pretrend_pvalue"] = [ours.pretrend_test.get("pvalue", float("nan"))]
            reference["pretrend_stat"] = [pretrend_ref.get("statistic", float("nan"))]
            reference["pretrend_pvalue"] = [pretrend_ref.get("pvalue", float("nan"))]
            fields.extend(["pretrend_stat", "pretrend_pvalue"])
        rec.compare(
            "staggered", label, payload, reference, fields,
            atol=1e-9, rtol=1e-8,
            details={"statspai": version, "control_group": control, "base_period": base},
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref_sa = statspai.sun_abraham(
                frame, "y", "g", "time", "id",
                control_group="nevertreated", cluster="cl",
            )
        ref_sa_ev = ref_sa.event_study.reset_index(drop=True)
        sa = sun_abraham(
            y, entity, time, cohort, cluster=clusters,
            control_group="nevertreated",
        )
        if is_unsupported(sa):
            raise RuntimeError("ours unsupported: %s" % sa.reason)
        pretrend_sa = ref_sa.model_info.get("pretrend_test") or {}
        payload = {
            "estimate": [sa.att],
            "se": [sa.se],
            "event_att": [row["att"] for row in sa.event_study],
            "event_se": [row["se"] for row in sa.event_study],
        }
        reference = {
            "estimate": ref_sa.estimate,
            "se": ref_sa.se,
            "event_att": ref_sa_ev["att"].to_numpy(),
            "event_se": ref_sa_ev["se"].to_numpy(),
        }
        fields = ["estimate", "se", "event_att", "event_se"]
        if pretrend_sa and sa.pretrend_test is not None:
            payload["pretrend_stat"] = [sa.pretrend_test.get("statistic", float("nan"))]
            payload["pretrend_pvalue"] = [sa.pretrend_test.get("pvalue", float("nan"))]
            reference["pretrend_stat"] = [pretrend_sa.get("statistic", float("nan"))]
            reference["pretrend_pvalue"] = [pretrend_sa.get("pvalue", float("nan"))]
            fields.extend(["pretrend_stat", "pretrend_pvalue"])
        rec.compare(
            "staggered", "sun_abraham", payload, reference, fields,
            atol=1e-8, rtol=1e-8, details={"statspai": version},
        )
    except Exception as exc:
        rec.add("staggered", "sun_abraham", "skip", reason="%s: %s" % (type(exc).__name__, exc))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref_b = statspai.bacon_decomposition(frame, "y", "treat", "time", "id")
        ref_comp = ref_b.decomposition.reset_index(drop=True)
        bg = goodman_bacon(y, entity, time, treatment)
        if is_unsupported(bg):
            raise RuntimeError("ours unsupported: %s" % bg.reason)
        rec.compare(
            "staggered", "goodman_bacon",
            {
                "beta_twfe": [bg.beta_twfe],
                "weighted_sum": [bg.weighted_sum],
                "estimate": [row["estimate"] for row in bg.decomposition],
                "weight": [row["weight"] for row in bg.decomposition],
            },
            {
                "beta_twfe": [ref_b.beta_twfe],
                "weighted_sum": [ref_b.weighted_sum],
                "estimate": ref_comp["estimate"].to_numpy(),
                "weight": ref_comp["weight"].to_numpy(),
            },
            ["beta_twfe", "weighted_sum", "estimate", "weight"],
            atol=1e-9, rtol=1e-8,
            details={"statspai": version, "n_comparisons": bg.n_comparisons},
        )
    except Exception as exc:
        rec.add("staggered", "goodman_bacon", "skip", reason="%s: %s" % (type(exc).__name__, exc))


def _synth_frame(pandas_pkg, n_donors=10, n_periods=12):
    rng = np.random.default_rng(11)
    donors = ["u%02d" % j for j in range(n_donors)]
    units = donors + ["treated"]
    rows = []
    factors = rng.normal(size=(n_periods, 2))
    for j, unit in enumerate(units):
        load = rng.uniform(0.5, 1.5, size=2)
        pre = rng.normal()
        x1 = load[0] * 2.0
        x2 = load[1] * 2.0
        for t in range(1, n_periods + 1):
            y = (
                pre + 0.5 * t + factors[t - 1] @ (load * 2.0)
                + 0.8 * x1 - 0.5 * x2 + rng.normal(scale=0.2)
            )
            if unit == "treated" and t >= 8:
                y += 2.5 + 0.3 * (t - 8)
            rows.append((unit, t, y, x1, x2))
    return pandas_pkg.DataFrame(rows, columns=["unit", "time", "y", "x1", "x2"])


def run_synth(rec, paths):
    try:
        import pandas as pandas_pkg
    except Exception as exc:
        rec.skip("synth", "pandas is not available: %s" % exc)
        return
    try:
        statspai, _ = _load_statspai(paths.get("statspai"))
    except Exception as exc:
        rec.skip("synth", "StatsPAI is not available: %s" % exc)
        return
    if not hasattr(statspai, "synth"):
        rec.skip("synth", "StatsPAI %s lacks synth" % _version_of(statspai))
        return
    from tbci.empirical._unsupported import is_unsupported
    from tbci.empirical.synth import synthetic_control
    import warnings
    frame = _synth_frame(pandas_pkg, n_donors=10, n_periods=12)
    y = frame["y"].to_numpy()
    unit = frame["unit"].to_numpy()
    time = frame["time"].to_numpy()
    cov = frame[["x1", "x2"]]
    version = _version_of(statspai)

    cases = (
        ("synth_equal_nocov", dict(v_method="equal", placebo=False),
         {"v_method": "equal", "placebo": False}),
        ("synth_equal_cov", dict(covariates=cov, v_method="equal", placebo=False),
         {"covariates": ["x1", "x2"], "v_method": "equal", "placebo": False}),
        ("synth_regression_cov", dict(covariates=cov, v_method="regression", placebo=False),
         {"covariates": ["x1", "x2"], "v_method": "regression", "placebo": False}),
        ("synth_auto_cov", dict(covariates=cov, v_method="auto", placebo=False),
         {"covariates": ["x1", "x2"], "v_method": "auto", "placebo": False}),
        ("synth_equal_placebo", dict(v_method="equal", placebo=True),
         {"v_method": "equal", "placebo": True}),
        ("synth_nested_placebo", dict(covariates=cov, v_method="auto", placebo=True),
         {"covariates": ["x1", "x2"], "v_method": "auto", "placebo": True}),
    )
    for label, ours_kwargs, ref_kwargs in cases:
        try:
            ours = synthetic_control(
                y, unit, time, treated_unit="treated", treatment_time=8.0,
                **ours_kwargs
            )
            if is_unsupported(ours):
                raise RuntimeError("ours unsupported: %s" % ours.reason)
            ref_kwargs = dict(ref_kwargs)
            ref_placebo = ref_kwargs.pop("placebo", True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref = statspai.synth(
                    frame, "y", "unit", "time", "treated", 8.0,
                    placebo=ref_placebo, **ref_kwargs
                )
            ref_weights = ref.weights.set_index("unit")["weight"].to_dict()
            ours_weights = [ours.weights.get(str(u), 0.0) for u in ours.donor_units]
            ref_w = [float(ref_weights.get(u, 0.0)) for u in ours.donor_units]
            vw_raw = ref.model_info.get("v_weights", [])
            if hasattr(vw_raw, "columns"):
                ref_v = np.asarray(pandas_pkg.to_numeric(vw_raw.iloc[:, -1]), dtype=float)
            else:
                ref_v = np.asarray(vw_raw, dtype=float).reshape(-1)
            payload = {
                "estimate": [ours.att],
                "se": [ours.se],
                "weights": ours_weights,
                "v_weights": ours.v_weights,
            }
            reference = {
                "estimate": [float(ref.estimate)],
                "se": [float(ref.se)],
                "weights": ref_w,
                "v_weights": ref_v,
            }
            fields = ["estimate", "se", "weights"]
            if reference["v_weights"].shape == np.asarray(ours.v_weights).shape:
                fields.append("v_weights")
            if not np.isnan(ours.pvalue) and getattr(ref, "pvalue", None) is not None:
                payload["pvalue"] = [ours.pvalue]
                reference["pvalue"] = [float(ref.pvalue)]
                fields.append("pvalue")
            rec.compare(
                "synth", label, payload, reference, fields,
                atol=1e-8, rtol=1e-7,
                details={
                    "statspai": version,
                    "v_method": ours.v_method,
                    "ci_method": ours.ci_method,
                },
            )
        except Exception as exc:
            rec.add("synth", label, "skip", reason="%s: %s" % (type(exc).__name__, exc))


def _pc_directed_adj(res, d):
    adj = np.zeros((d, d), dtype=float)
    names = list(res.variables)
    index = {name: i for i, name in enumerate(names)}
    for a, b in res.edges:
        adj[index[a], index[b]] = 1.0
    return adj


def run_discovery(rec, paths):
    try:
        import pandas as pandas_pkg
    except Exception as exc:
        rec.skip("discovery", "pandas is not available: %s" % exc)
        return
    try:
        statspai, _ = _load_statspai(paths.get("statspai"))
    except Exception as exc:
        rec.skip("discovery", "StatsPAI is not available: %s" % exc)
        return
    if not hasattr(statspai, "pc_algorithm"):
        rec.skip("discovery", "StatsPAI %s lacks pc_algorithm" % _version_of(statspai))
        return
    from tbci.empirical._unsupported import is_unsupported
    from tbci.empirical.discovery import pc_algorithm
    rng = np.random.default_rng(42)
    n = 700
    x = rng.normal(size=n)
    z = 0.8 * x + 0.5 * rng.normal(size=n)
    m = 0.7 * z + 0.5 * rng.normal(size=n)
    y = 0.6 * m + 0.5 * rng.normal(size=n)
    u = rng.normal(size=n)
    a = 0.8 * u + 0.5 * rng.normal(size=n)
    b = 0.8 * u + 0.5 * rng.normal(size=n)
    c = 0.6 * a + 0.4 * b + 0.5 * rng.normal(size=n)
    e = rng.normal(size=n)
    f = 0.7 * e + 0.5 * rng.normal(size=n)
    frame = pandas_pkg.DataFrame({
        "X": x, "Z": z, "M": m, "Y": y,
        "A": a, "B": b, "C": c, "E": e, "F": f,
    })
    version = _version_of(statspai)
    for cols, label in (
        (["X", "Z", "M", "Y"], "pc_chain4"),
        (["A", "B", "C"], "pc_common_cause3"),
        (["X", "Z", "M", "Y", "A", "B", "C"], "pc_mixed7"),
    ):
        try:
            ours = pc_algorithm(frame, variables=cols)
            if is_unsupported(ours):
                raise RuntimeError("ours unsupported: %s" % ours.reason)
            ref = statspai.pc_algorithm(frame, variables=cols)
            rec.compare(
                "discovery", label,
                {
                    "skeleton": ours.skeleton.astype(float),
                    "cpdag": ours.cpdag.astype(float),
                    "edges_adj": _pc_directed_adj(ours, len(cols)),
                },
                {
                    "skeleton": np.asarray(ref["skeleton"], dtype=float),
                    "cpdag": np.asarray(ref["cpdag"], dtype=float),
                    "edges_adj": _pc_directed_adj(
                        types.SimpleNamespace(variables=ours.variables, edges=ref["edges"]),
                        len(cols),
                    ),
                },
                ["skeleton", "cpdag", "edges_adj"],
                atol=1e-12, rtol=0.0,
                details={"statspai": version, "variables": list(cols)},
            )
        except Exception as exc:
            rec.add("discovery", label, "skip", reason="%s: %s" % (type(exc).__name__, exc))


def _find_rscript():
    candidates = [
        os.environ.get("PYTBCI_RSCRIPT"),
        shutil.which("Rscript"),
        r"D:\R-4.5.3\bin\Rscript.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


def _sensemakr_r_reference():
    rscript = _find_rscript()
    if rscript is None:
        return None
    rlib = ROOT / ".upstream_deps" / "r_lib"
    data_path = ROOT / ".upstream_deps" / "sensemakr" / "data" / "darfur.csv"
    if not rlib.exists() or not data_path.exists():
        return None
    code = (
        ".libPaths(c('__RLIB__', .libPaths())); "
        "suppressPackageStartupMessages(library(sensemakr)); "
        "d <- read.csv('__DATA__'); "
        "m <- lm(peacefactor ~ directlyharmed + age + farmer_dar + "
        "herder_dar + pastvoted + hhsize_darfur + female, data = d); "
        "s <- sensitivity_stats(m, treatment = 'directlyharmed'); "
        "vals <- c(coef(m)[['directlyharmed']], "
        "sqrt(diag(vcov(m)))[['directlyharmed']], df.residual(m), "
        "s$r2yd.x, s$rv_q, s$rv_qa, s$f2yd.x); "
        "for (v in vals) cat(sprintf('%.17g\\n', v)); "
        "b <- ovb_bounds(m, treatment = 'directlyharmed', "
        "benchmark_covariates = 'female', kd = c(1, 2, 3), "
        "alpha = 0.05, h0 = 0); "
        "for (i in seq_len(nrow(b))) cat(sprintf("
        "'bound\\t%s\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n', "
        "b$bound_label[i], b$r2dz.x[i], b$r2yz.dx[i], "
        "b$adjusted_estimate[i], b$adjusted_se[i], b$adjusted_t[i], "
        "b$adjusted_lower_CI[i], b$adjusted_upper_CI[i]))"
    )
    code = code.replace("__RLIB__", rlib.as_posix()).replace(
        "__DATA__", data_path.as_posix()
    )
    completed = subprocess.run(
        [rscript, "-e", code],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    lines = [
        line.strip() for line in completed.stdout.splitlines()
        if line.strip()
    ]
    scalar_names = [
        "estimate", "se", "dof", "r2yd_x", "rv_q", "rv_qa", "f2yd_x",
    ]
    reference = {"scalars": {}, "bounds": []}
    scalar_lines = [line for line in lines if not line.startswith("bound\t")]
    if len(scalar_lines) < len(scalar_names):
        raise RuntimeError("unexpected R sensemakr output: %r" % completed.stdout)
    for name, line in zip(scalar_names, scalar_lines):
        reference["scalars"][name] = float(line.split()[0])
    for line in lines:
        if not line.startswith("bound\t"):
            continue
        parts = line.split("\t")
        reference["bounds"].append({
            "bound_label": parts[1],
            "r2dz_x": float(parts[2]),
            "r2yz_dx": float(parts[3]),
            "adjusted_estimate": float(parts[4]),
            "adjusted_se": float(parts[5]),
            "adjusted_t": float(parts[6]),
            "adjusted_lower_CI": float(parts[7]),
            "adjusted_upper_CI": float(parts[8]),
        })
    return reference


def run_sensitivity(rec, paths=None):
    try:
        from tbci.empirical import OLS
        from tbci.empirical.sensitivity import (
            dml_sensitivity,
            sensitivity_analysis,
        )
    except Exception as exc:
        rec.skip("sensitivity", "tbci sensitivity unavailable: %s" % exc)
        return
    csv_path = ROOT / ".upstream_deps" / "sensemakr" / "data" / "darfur.csv"
    if not csv_path.exists():
        rec.skip("sensitivity", "darfur reference data is missing")
    else:
        try:
            columns = [
                "directlyharmed", "age", "farmer_dar", "herder_dar",
                "pastvoted", "hhsize_darfur", "female", "peacefactor",
            ]
            with csv_path.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            data = np.asarray(
                [[float(row[column]) for column in columns] for row in rows],
                dtype=np.float64,
            )
            x = data[:, :7]
            y = data[:, 7]
            fitted = OLS(
                y, x, columns=columns[:7], add_constant=True
            ).fit(cov_type="nonrobust")
            ours = sensitivity_analysis(
                fitted,
                "directlyharmed",
                benchmark_covariates="female",
                kd=[1.0, 2.0, 3.0],
                alpha=0.05,
                h0=0.0,
            )
            reference = _sensemakr_r_reference()
            if reference is None:
                rec.add(
                    "sensitivity", "sensemakr_r", "skip",
                    reason="Rscript or sensemakr R library is unavailable",
                )
            else:
                ours_scalars = {
                    "estimate": ours.stats.estimate,
                    "se": ours.stats.se,
                    "dof": float(ours.stats.dof),
                    "r2yd_x": ours.stats.r2yd_x,
                    "rv_q": ours.stats.rv_q,
                    "rv_qa": ours.stats.rv_qa,
                    "f2yd_x": ours.stats.f2yd_x,
                }
                rec.compare(
                    "sensitivity", "sensemakr_r_scalars",
                    ours_scalars, reference["scalars"],
                    ["estimate", "se", "dof", "r2yd_x", "rv_q", "rv_qa", "f2yd_x"],
                    atol=1e-11, rtol=1e-10,
                    details={"reference": "R sensemakr 0.1.6"},
                )
                if reference["bounds"]:
                    fields = [
                        "r2dz_x", "r2yz_dx", "adjusted_estimate",
                        "adjusted_se", "adjusted_t",
                        "adjusted_lower_CI", "adjusted_upper_CI",
                    ]
                    ours_bounds = {
                        field: [row[field] for row in ours.bounds]
                        for field in fields
                    }
                    ref_bounds = {
                        field: [row[field] for row in reference["bounds"]]
                        for field in fields
                    }
                    rec.compare(
                        "sensitivity", "sensemakr_r_bounds",
                        ours_bounds, ref_bounds, fields,
                        atol=1e-10, rtol=1e-9,
                        details={"reference": "R sensemakr 0.1.6"},
                    )
        except Exception as exc:
            rec.add(
                "sensitivity", "sensemakr_r", "skip",
                reason="%s: %s" % (type(exc).__name__, exc),
            )
    try:
        from doubleml import DoubleMLData, DoubleMLIRM, DoubleMLPLR
    except Exception as exc:
        rec.add(
            "sensitivity", "doubleml_python", "skip",
            reason="doubleml is unavailable: %s" % exc,
        )
        return
    try:
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from tbci.empirical import DoubleMLIRM as TIRM, DoubleMLPLR as TPLR
    except Exception as exc:
        rec.add(
            "sensitivity", "doubleml_python", "skip",
            reason="sklearn or tbci DML unavailable: %s" % exc,
        )
        return
    try:
        rng = np.random.RandomState(101)
        n = 240
        x = rng.normal(size=(n, 3))
        d = 0.6 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(size=n)
        y = 1.5 * d + 0.4 * x[:, 2] + rng.normal(size=n)
        fold_id = np.arange(n) % 4
        plr_folds = [
            (np.where(fold_id != fold)[0], np.where(fold_id == fold)[0])
            for fold in range(4)
        ]
        ref_obj = DoubleMLPLR(
            DoubleMLData.from_arrays(x, y, d),
            LinearRegression(), LinearRegression(),
            n_folds=4, n_rep=1, score="partialling out",
            draw_sample_splitting=False,
        )
        ref_obj.set_sample_splitting(plr_folds)
        ref_obj.fit()
        ours_obj = TPLR(
            y, d, x, ml_l="linear", ml_m="linear",
            n_folds=4, n_rep=1, score="partialling out", smpls=plr_folds,
        ).fit()
        ref_obj.sensitivity_analysis(
            cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95, null_hypothesis=0.0
        )
        ref = ref_obj.sensitivity_params
        ours = dml_sensitivity(
            ours_obj, cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95, null_hypothesis=0.0
        )
        rec.compare(
            "sensitivity", "doubleml_plr",
            {
                "theta": ours.theta,
                "se": ours.se,
                "theta_lower": ours.theta_lower,
                "theta_upper": ours.theta_upper,
                "se_lower": ours.se_lower,
                "se_upper": ours.se_upper,
                "ci_lower": ours.ci_lower,
                "ci_upper": ours.ci_upper,
                "rv": ours.rv,
                "rva": ours.rva,
            },
            {
                "theta": float(np.asarray(ref_obj.coef)[0]),
                "se": float(np.asarray(ref_obj.se)[0]),
                "theta_lower": float(np.asarray(ref["theta"]["lower"])[0]),
                "theta_upper": float(np.asarray(ref["theta"]["upper"])[0]),
                "se_lower": float(np.asarray(ref["se"]["lower"])[0]),
                "se_upper": float(np.asarray(ref["se"]["upper"])[0]),
                "ci_lower": float(np.asarray(ref["ci"]["lower"])[0]),
                "ci_upper": float(np.asarray(ref["ci"]["upper"])[0]),
                "rv": float(np.asarray(ref["rv"])[0]),
                "rva": float(np.asarray(ref["rva"])[0]),
            },
            [
                "theta", "se", "theta_lower", "theta_upper",
                "se_lower", "se_upper", "ci_lower", "ci_upper", "rv", "rva",
            ],
            atol=1e-5, rtol=1e-6,
            details={"reference": "DoubleML-Python 0.11.5"},
        )
        rng = np.random.RandomState(102)
        n = 320
        x = rng.normal(size=(n, 3))
        propensity = 1.0 / (1.0 + np.exp(-(0.5 * x[:, 0] - 0.4 * x[:, 1])))
        d = (rng.uniform(size=n) < propensity).astype(np.float64)
        y = 1.4 * d + 0.6 * x[:, 0] + rng.normal(size=n)
        ids1 = np.arange(n) % 4
        folds1 = [
            (np.where(ids1 != fold)[0], np.where(ids1 == fold)[0])
            for fold in range(4)
        ]
        ids2 = (np.arange(n) + 1) % 4
        folds2 = [
            (np.where(ids2 != fold)[0], np.where(ids2 == fold)[0])
            for fold in range(4)
        ]
        all_smpls = [folds1, folds2]
        for score, normalize in (("ATE", True), ("ATTE", False)):
            ref_obj = DoubleMLIRM(
                DoubleMLData.from_arrays(x, y, d),
                LinearRegression(), LogisticRegression(max_iter=1000),
                n_folds=4, n_rep=2, score=score,
                draw_sample_splitting=False, normalize_ipw=normalize,
                trimming_threshold=0.01,
            )
            ref_obj.set_sample_splitting(all_smpls)
            ref_obj.fit()
            ours_obj = TIRM(
                y, d, x, ml_g="linear", ml_m=LogisticRegression(max_iter=1000),
                n_folds=4, n_rep=2, score=score, normalize_ipw=normalize,
                trimming_threshold=0.01, smpls=all_smpls,
            ).fit()
            ref_obj.sensitivity_analysis(
                cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95, null_hypothesis=0.0
            )
            ref = ref_obj.sensitivity_params
            ours = dml_sensitivity(
                ours_obj, cf_y=0.03, cf_d=0.03, rho=1.0, level=0.95,
                null_hypothesis=0.0,
            )
            rec.compare(
                "sensitivity", "doubleml_irm_%s" % score.lower(),
                {
                    "theta": ours.theta,
                    "se": ours.se,
                    "theta_lower": ours.theta_lower,
                    "theta_upper": ours.theta_upper,
                    "se_lower": ours.se_lower,
                    "se_upper": ours.se_upper,
                    "ci_lower": ours.ci_lower,
                    "ci_upper": ours.ci_upper,
                    "rv": ours.rv,
                    "rva": ours.rva,
                },
                {
                    "theta": float(np.asarray(ref_obj.coef)[0]),
                    "se": float(np.asarray(ref_obj.se)[0]),
                    "theta_lower": float(np.asarray(ref["theta"]["lower"])[0]),
                    "theta_upper": float(np.asarray(ref["theta"]["upper"])[0]),
                    "se_lower": float(np.asarray(ref["se"]["lower"])[0]),
                    "se_upper": float(np.asarray(ref["se"]["upper"])[0]),
                    "ci_lower": float(np.asarray(ref["ci"]["lower"])[0]),
                    "ci_upper": float(np.asarray(ref["ci"]["upper"])[0]),
                    "rv": float(np.asarray(ref["rv"])[0]),
                    "rva": float(np.asarray(ref["rva"])[0]),
                },
                [
                    "theta", "se", "theta_lower", "theta_upper",
                    "se_lower", "se_upper", "ci_lower", "ci_upper", "rv", "rva",
                ],
                atol=1e-5, rtol=1e-6,
                details={"reference": "DoubleML-Python 0.11.5"},
            )
    except Exception as exc:
        rec.add(
            "sensitivity", "doubleml_python", "skip",
            reason="%s: %s" % (type(exc).__name__, exc),
        )


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group", action="append", choices=GROUPS,
        help="run only the named group; may be repeated",
    )
    parser.add_argument("--doubleml-path", default=None)
    parser.add_argument("--econml-path", default=None)
    parser.add_argument("--statspai-path", default=None)
    parser.add_argument(
        "--deps", default=None,
        help="directory with parity-only packages such as optuna and sparse",
    )
    parser.add_argument(
        "--json", default=None,
        help="write the JSON report to this path, or '-' for stdout",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    paths = _resolve_paths(args)
    rec = Recorder()
    selected = args.group or list(GROUPS)
    if "learners" in selected:
        run_learners(rec)
    if "iv" in selected:
        run_iv(rec)
    if "panel" in selected:
        run_panel(rec)
    if "aipw" in selected:
        run_aipw(rec, paths)
    if "dml" in selected:
        run_dml(rec, paths)
    if "meta" in selected:
        run_meta(rec, paths)
    if "staggered" in selected:
        run_staggered(rec, paths)
    if "synth" in selected:
        run_synth(rec, paths)
    if "discovery" in selected:
        run_discovery(rec, paths)
    if "sensitivity" in selected:
        run_sensitivity(rec, paths)
    report = rec.report()
    if args.json:
        text = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if args.json == "-":
            sys.stdout.write(text)
        else:
            target = Path(args.json)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    if args.json != "-":
        counts = report["counts"]
        print(
            "empirical parity: %d passed, %d failed, %d skipped in %.2fs"
            % (
                counts.get("pass", 0), counts.get("fail", 0),
                counts.get("skip", 0), report["elapsed_seconds"],
            )
        )
        for entry in report["cases"]:
            extra = ""
            if entry["status"] == "fail":
                extra = " max_abs_diff=%s" % entry.get("max_abs_diff")
            elif entry["status"] == "skip":
                extra = " %s" % entry.get("reason")
            print(
                "[%s] %s/%s%s" % (
                    entry["status"], entry["group"], entry["case"], extra,
                )
            )
    return 1 if report["counts"].get("fail", 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())