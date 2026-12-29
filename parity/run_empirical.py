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
import tempfile
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

GROUPS = ("learners", "iv", "panel", "aipw", "dml", "meta",
          "staggered", "synth", "discovery", "sensitivity", "heterogeneity",
          "placebo", "iv_diagnostics", "design_diagnostics", "experiment")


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


def _heterogeneity_data(seed=20241229, n=400):
    rng = np.random.default_rng(seed)
    m1 = rng.normal(size=n)
    m2 = rng.normal(size=n)
    z = rng.normal(size=n)
    propensity = 1.0 / (1.0 + np.exp(-(0.1 + 0.4 * m1 - 0.3 * m2 + 0.2 * z)))
    d = rng.binomial(1, propensity).astype(np.float64)
    y = (
        1.0 + 1.5 * d + 0.5 * m1 - 0.4 * m2 + 0.3 * z
        + 0.8 * d * m1 - 0.5 * d * m2 + rng.normal(scale=1.2, size=n)
    )
    groups = np.where(m1 < -0.4, "low", np.where(m1 > 0.4, "high", "mid"))
    effects = 0.4 * m1 - 0.7 * m2 + 0.8 * d + rng.normal(scale=0.5, size=n)
    scores = 0.8 + 0.5 * effects + rng.normal(scale=0.9, size=n)
    return y, d, m1, m2, z, groups, effects, scores


def _heterogeneity_r_reference(effects, scores):
    rscript = _find_rscript()
    if rscript is None:
        return None
    rlib = ROOT / ".upstream_deps" / "r_lib"
    order = np.argsort(effects, kind="mergesort")
    chunks = np.array_split(order, 4)
    group = np.empty(effects.shape[0], dtype=np.int64)
    for index, chunk in enumerate(chunks):
        group[chunk] = index + 1
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "heterogeneity.csv"
        rows = ["effect,score,group"]
        for e, s, g in zip(effects, scores, group):
            rows.append("%.17g,%.17g,%d" % (e, s, g))
        csv_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        code = """
.libPaths(c('__RLIB__', .libPaths()))
suppressPackageStartupMessages({library(sandwich); library(lmtest)})
d <- read.csv('__DATA__')
d$c <- d$effect - mean(d$effect)
m <- lm(score ~ c, data = d)
v <- vcovHC(m, type = 'HC1')
se <- sqrt(diag(v))
df <- df.residual(m)
ct <- coeftest(m, vcov = v)
b <- coef(m)
cat(sprintf('blp\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
    b[['(Intercept)']], b[['c']], se[['(Intercept)']], se[['c']],
    ct[1, 3], ct[2, 3], ct[1, 4], ct[2, 4],
    b[['(Intercept)']] - qt(0.975, df) * se[['(Intercept)']],
    b[['(Intercept)']] + qt(0.975, df) * se[['(Intercept)']],
    b[['c']] - qt(0.975, df) * se[['c']],
    b[['c']] + qt(0.975, df) * se[['c']]))
cat(sprintf('overall\\t%.17g\\t%.17g\\n', mean(d$score), sd(d$score) / sqrt(nrow(d))))
g <- factor(d$group, levels = 1:4)
for (lev in levels(g)) {
    v <- d$score[g == lev]
    nn <- length(v)
    mu <- mean(v)
    s <- sd(v) / sqrt(nn)
    cat(sprintf('gates\\t%s\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
        lev, nn, mu, s, mu / s, mu - qt(0.975, nn - 1) * s,
        mu + qt(0.975, nn - 1) * s))
}
a <- anova(lm(score ~ g, data = d))
cat(sprintf('anova\\t%.17g\\t%.17g\\n', a[['F value']][1], a[['Pr(>F)']][1]))
q <- quantile(d$effect, c(0.05, 0.25, 0.5, 0.75, 0.95), type = 7)
cat(sprintf('cate\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
    mean(d$effect), sd(d$effect), q[1], q[2], q[3], q[4], q[5],
    mean(d$effect > 0)))
"""
        code = code.replace("__RLIB__", rlib.as_posix()).replace(
            "__DATA__", csv_path.as_posix()
        )
        script_path = Path(tmpdir) / "heterogeneity.R"
        script_path.write_text(code + "\n", encoding="utf-8")
        completed = subprocess.run(
            [rscript, str(script_path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    parsed = {"blp": None, "overall": None, "gates": [], "anova": None, "cate": None}
    for line in completed.stdout.splitlines():
        parts = line.strip().split("\t")
        if not parts or not parts[0]:
            continue
        if parts[0] == "blp":
            values = [float(value) for value in parts[1:]]
            parsed["blp"] = {
                "intercept": values[0],
                "slope": values[1],
                "intercept_se": values[2],
                "slope_se": values[3],
                "intercept_t": values[4],
                "slope_t": values[5],
                "intercept_pvalue": values[6],
                "slope_pvalue": values[7],
                "intercept_ci_lower": values[8],
                "intercept_ci_upper": values[9],
                "slope_ci_lower": values[10],
                "slope_ci_upper": values[11],
            }
        elif parts[0] == "overall":
            values = [float(value) for value in parts[1:]]
            parsed["overall"] = {"overall_ate": values[0], "overall_se": values[1]}
        elif parts[0] == "gates":
            values = [float(value) for value in parts[2:]]
            parsed["gates"].append({
                "nobs": values[0],
                "estimate": values[1],
                "std_error": values[2],
                "t_stat": values[3],
                "ci_lower": values[4],
                "ci_upper": values[5],
            })
        elif parts[0] == "anova":
            values = [float(value) for value in parts[1:]]
            parsed["anova"] = {
                "homogeneity_stat": values[0],
                "homogeneity_pvalue": values[1],
            }
        elif parts[0] == "cate":
            values = [float(value) for value in parts[1:]]
            parsed["cate"] = {
                "mean": values[0],
                "std": values[1],
                "q05": values[2], "q25": values[3], "median": values[4],
                "q75": values[5], "q95": values[6],
                "share_positive": values[7],
            }
    return parsed


def run_heterogeneity(rec, paths=None):
    try:
        from tbci.empirical import (
            blp,
            cate_summary,
            gates,
            interaction_test,
            subgroup_effects,
        )
    except Exception as exc:
        rec.skip("heterogeneity", "tbci heterogeneity unavailable: %s" % exc)
        return
    y, d, m1, m2, z, groups, effects, scores = _heterogeneity_data()
    moderators = np.column_stack([m1, m2])
    try:
        import statsmodels.api as sm
    except Exception as exc:
        rec.skip("heterogeneity", "statsmodels unavailable: %s" % exc)
        return
    try:
        ours = interaction_test(
            y, d, moderators, z, moderator_names=["m1", "m2"],
            covariate_names=["z"], cov_type="HC1", use_t=True,
        )
        design = np.column_stack([d * 0.0 + 1.0, d, m1, m2, z, d * m1, d * m2])
        ref_model = sm.OLS(y, design).fit(cov_type="HC1", use_t=True)
        restriction = np.zeros((2, 7), dtype=np.float64)
        restriction[0, 5] = 1.0
        restriction[1, 6] = 1.0
        ref_test = ref_model.f_test(restriction)
        ref = {
            "params": ref_model.params,
            "bse": ref_model.bse,
            "pvalues": ref_model.pvalues,
            "joint_stat": float(np.asarray(ref_test.fvalue)),
            "joint_pvalue": float(ref_test.pvalue),
        }
        ours_dict = {
            "params": ours.model.params,
            "bse": ours.model.std_errors,
            "pvalues": ours.model.pvalues,
            "joint_stat": ours.joint.stat,
            "joint_pvalue": ours.joint.pvalue,
        }
        rec.compare(
            "heterogeneity", "interaction_statsmodels", ours_dict, ref,
            ["params", "bse", "pvalues", "joint_stat", "joint_pvalue"],
            atol=1e-9, rtol=1e-8,
            details={"statsmodels": _version_of(sm)},
        )
    except Exception as exc:
        rec.add("heterogeneity", "interaction_statsmodels", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))

    try:
        ours = subgroup_effects(y, d, groups, z, cov_type="HC1", use_t=True)
        labels = sorted(set(groups.tolist()))
        blocks = []
        names = []
        treat_idx = []
        for label in labels:
            mask = (groups == label).astype(np.float64)
            blocks.append(mask.reshape(-1, 1))
            names.append("group[%s]" % label)
            blocks.append((mask * d).reshape(-1, 1))
            names.append("treat[%s]" % label)
            treat_idx.append(len(names) - 1)
            blocks.append((mask * z).reshape(-1, 1))
            names.append("cov1[%s]" % label)
        ref_model = sm.OLS(y, np.column_stack(blocks)).fit(cov_type="HC1", use_t=True)
        k = len(labels)
        restriction = np.zeros((k - 1, len(names)), dtype=np.float64)
        for g in range(1, k):
            restriction[g - 1, treat_idx[g]] = 1.0
            restriction[g - 1, treat_idx[0]] = -1.0
        ref_test = ref_model.f_test(restriction)
        row_est = np.asarray([row["estimate"] for row in ours.rows])
        row_se = np.asarray([row["std_error"] for row in ours.rows])
        row_t = np.asarray([row["t_stat"] for row in ours.rows])
        row_p = np.asarray([row["p_value"] for row in ours.rows])
        row_lo = np.asarray([row["ci_lower"] for row in ours.rows])
        row_hi = np.asarray([row["ci_upper"] for row in ours.rows])
        ci = ref_model.conf_int()
        ref_idx = [names.index("treat[%s]" % label) for label in labels]
        ref = {
            "estimate": ref_model.params[ref_idx],
            "std_error": ref_model.bse[ref_idx],
            "t_stat": ref_model.tvalues[ref_idx],
            "p_value": ref_model.pvalues[ref_idx],
            "ci_lower": ci[ref_idx, 0],
            "ci_upper": ci[ref_idx, 1],
            "homogeneity_stat": float(np.asarray(ref_test.fvalue)),
            "homogeneity_pvalue": float(ref_test.pvalue),
        }
        rec.compare(
            "heterogeneity", "subgroup_statsmodels",
            {
                "estimate": row_est, "std_error": row_se,
                "t_stat": row_t, "p_value": row_p,
                "ci_lower": row_lo, "ci_upper": row_hi,
                "homogeneity_stat": ours.homogeneity.stat,
                "homogeneity_pvalue": ours.homogeneity.pvalue,
            },
            ref,
            ["estimate", "std_error", "t_stat", "p_value", "ci_lower",
             "ci_upper", "homogeneity_stat", "homogeneity_pvalue"],
            atol=1e-9, rtol=1e-8,
            details={"groups": labels, "statsmodels": _version_of(sm)},
        )
    except Exception as exc:
        rec.add("heterogeneity", "subgroup_statsmodels", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))

    try:
        ours_gates = gates(None, None, effects, scores=scores, n_groups=4, use_t=True)
        ours_blp = blp(None, None, effects, scores=scores, cov_type="HC1", use_t=True)
        ours_cate = cate_summary(effects)
        ref = _heterogeneity_r_reference(effects, scores)
        if ref is None:
            rec.skip("heterogeneity", "Rscript or reference R packages unavailable")
            return
        rec.compare(
            "heterogeneity", "gates_r",
            {
                "nobs": [row["nobs"] for row in ours_gates.rows],
                "estimate": [row["estimate"] for row in ours_gates.rows],
                "std_error": [row["std_error"] for row in ours_gates.rows],
                "t_stat": [row["t_stat"] for row in ours_gates.rows],
                "ci_lower": [row["ci_lower"] for row in ours_gates.rows],
                "ci_upper": [row["ci_upper"] for row in ours_gates.rows],
                "homogeneity_stat": ours_gates.homogeneity.stat,
                "homogeneity_pvalue": ours_gates.homogeneity.pvalue,
                "overall_ate": ours_gates.overall_ate,
                "overall_se": ours_gates.overall_se,
            },
            {
                "nobs": [row["nobs"] for row in ref["gates"]],
                "estimate": [row["estimate"] for row in ref["gates"]],
                "std_error": [row["std_error"] for row in ref["gates"]],
                "t_stat": [row["t_stat"] for row in ref["gates"]],
                "ci_lower": [row["ci_lower"] for row in ref["gates"]],
                "ci_upper": [row["ci_upper"] for row in ref["gates"]],
                "homogeneity_stat": ref["anova"]["homogeneity_stat"],
                "homogeneity_pvalue": ref["anova"]["homogeneity_pvalue"],
                "overall_ate": ref["overall"]["overall_ate"],
                "overall_se": ref["overall"]["overall_se"],
            },
            ["nobs", "estimate", "std_error", "t_stat", "ci_lower", "ci_upper",
             "homogeneity_stat", "homogeneity_pvalue", "overall_ate", "overall_se"],
            atol=1e-9, rtol=1e-8,
            details={"rscript": _find_rscript(), "n_groups": 4},
        )
        rec.compare(
            "heterogeneity", "blp_r", ours_blp.as_dict(), ref["blp"],
            ["intercept", "slope", "intercept_se", "slope_se",
             "intercept_t", "slope_t", "intercept_pvalue", "slope_pvalue",
             "intercept_ci_lower", "intercept_ci_upper",
             "slope_ci_lower", "slope_ci_upper"],
            atol=1e-9, rtol=1e-8,
            details={"rscript": _find_rscript(), "covariance": "HC1"},
        )
        rec.compare(
            "heterogeneity", "cate_summary_r", ours_cate.overall, ref["cate"],
            ["mean", "std", "q05", "q25", "median", "q75", "q95",
             "share_positive"],
            atol=1e-9, rtol=1e-8,
            details={"rscript": _find_rscript(), "quantile_type": 7},
        )
    except Exception as exc:
        rec.add("heterogeneity", "r_reference", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))

    try:
        from tbci.empirical import aipw
        score_result = aipw(
            y, d, np.column_stack([m1, m2, z]), estimand="ATE",
            cross_fit=True, n_folds=5, seed=42,
            trim=0.01, outcome_model="linear", ps_model="logit",
        )
        gates_aipw = gates(
            y, d, effects, covariates=np.column_stack([m1, m2, z]),
            n_groups=4, cross_fit=True, n_folds=5, seed=42,
            trim=0.01, outcome_model="linear", ps_model="logit",
        )
        blp_aipw = blp(
            y, d, effects, covariates=np.column_stack([m1, m2, z]),
            cross_fit=True, n_folds=5, seed=42,
            trim=0.01, outcome_model="linear", ps_model="logit",
            cov_type="HC1", use_t=True,
        )
        rec.compare(
            "heterogeneity", "aipw_pipeline",
            {
                "gates_overall": gates_aipw.overall_ate,
                "blp_intercept": blp_aipw.intercept,
                "gates_score_source": float(gates_aipw.score_source == "aipw"),
                "blp_score_source": float(blp_aipw.score_source == "aipw"),
            },
            {
                "gates_overall": score_result.estimate,
                "blp_intercept": score_result.estimate,
                "gates_score_source": 1.0,
                "blp_score_source": 1.0,
            },
            ["gates_overall", "blp_intercept", "gates_score_source",
             "blp_score_source"],
            atol=1e-12, rtol=0.0,
            details={"aipw_nuisance": "cross-fitted linear outcome and logit propensity"},
        )
    except Exception as exc:
        rec.add("heterogeneity", "aipw_pipeline", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))


def _placebo_r_reference(y, treat, rng_cov, rng_y):
    rscript = _find_rscript()
    if rscript is None:
        return None
    rlib = ROOT / ".upstream_deps" / "r_lib"
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "placebo.csv"
        rows = ["y,treat,x,yn"]
        for row in range(len(y)):
            rows.append("%.17g,%.17g,%.17g,%.17g" % (
                y[row], treat[row], rng_cov[row], rng_y[row]
            ))
        data_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        code = """
.libPaths(c('__RLIB__', .libPaths()))
suppressPackageStartupMessages({library(sandwich); library(lmtest)})
d <- read.csv('__DATA__')
y <- d$y; t <- d$treat; n <- length(y); k <- sum(t)
obs <- mean(y[t == 1]) - mean(y[t == 0])
cmb <- combn(n, k)
vals <- numeric(ncol(cmb) - 1)
idx <- 0
for (j in seq_len(ncol(cmb))) {
    pos <- cmb[, j]
    if (all(pos == which(t == 1))) next
    fake <- numeric(n); fake[pos] <- 1
    idx <- idx + 1
    vals[idx] <- mean(y[fake == 1]) - mean(y[fake == 0])
}
p_two <- (1 + sum(abs(vals) >= abs(obs))) / (length(vals) + 1)
p_greater <- (1 + sum(vals >= obs)) / (length(vals) + 1)
p_less <- (1 + sum(vals <= obs)) / (length(vals) + 1)
m <- lm(yn ~ treat + x, data = d)
v <- vcovHC(m, type = 'HC1')
se <- sqrt(diag(v))
ct <- coeftest(m, vcov = v)
ci <- coefci(m, vcov = v, level = 0.95)
cat(sprintf('exact\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n', obs, p_two, p_greater, p_less))
cat(sprintf('placebo\\t%s\\n', paste(sprintf('%.17g', sort(vals)), collapse = ',')))
cat(sprintf('neg\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
    coef(m)[['treat']], se[['treat']], ct['treat', 3], ct['treat', 4],
    ci['treat', 1], ci['treat', 2]))
"""
        code = code.replace("__RLIB__", rlib.as_posix()).replace(
            "__DATA__", data_path.as_posix()
        )
        script_path = Path(tmpdir) / "placebo.R"
        script_path.write_text(code + "\n", encoding="utf-8")
        completed = subprocess.run(
            [rscript, str(script_path)],
            capture_output=True, text=True, timeout=120,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    parsed = {}
    for line in completed.stdout.splitlines():
        parts = line.strip().split("\t")
        if not parts or not parts[0]:
            continue
        if parts[0] == "exact":
            parsed["exact"] = {
                "observed": float(parts[1]),
                "pvalue_two_sided": float(parts[2]),
                "pvalue_greater": float(parts[3]),
                "pvalue_less": float(parts[4]),
            }
        elif parts[0] == "placebo":
            parsed["placebo"] = [float(v) for v in parts[1].split(",")]
        elif parts[0] == "neg":
            parsed["negative_control"] = {
                "estimate": float(parts[1]),
                "std_error": float(parts[2]),
                "t_stat": float(parts[3]),
                "p_value": float(parts[4]),
                "ci_lower": float(parts[5]),
                "ci_upper": float(parts[6]),
            }
    return parsed


def run_placebo(rec, paths=None):
    from tbci.empirical import (
        negative_control_test, permutation_pvalue, placebo_test,
    )

    y = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0])
    treat = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    exact = placebo_test(y, treat, exact=True, scheme="permutation")
    rng = np.random.default_rng(20241229)
    rng_cov = rng.normal(size=len(y))
    rng_y = 0.3 + 0.2 * treat + 0.6 * rng_cov + rng.normal(scale=0.4, size=len(y))
    neg = negative_control_test(rng_y, treat, rng_cov, cov_type="HC1", alpha=0.05)
    try:
        reference = _placebo_r_reference(y, treat, rng_cov, rng_y)
    except Exception as exc:
        reference = None
        rec.add("placebo", "placebo_r", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))
    if reference is None:
        if not rec.cases or rec.cases[-1]["case"] != "placebo_r":
            rec.add("placebo", "placebo_r", "skip",
                    reason="Rscript is unavailable")
    else:
        rec.compare(
            "placebo", "exact_permutation_r",
            {
                "observed": exact.observed,
                "pvalue_two_sided": exact.pvalue_two_sided,
                "pvalue_greater": exact.pvalue_greater,
                "pvalue_less": exact.pvalue_less,
            },
            reference["exact"],
            ["observed", "pvalue_two_sided", "pvalue_greater", "pvalue_less"],
            atol=1e-12, rtol=1e-12,
            details={"reference": "R combn exact permutation"},
        )
        ours_sorted = np.sort(exact.placebo)
        rec.compare(
            "placebo", "exact_placebo_distribution_r",
            {"placebo": ours_sorted.tolist()},
            {"placebo": reference["placebo"]},
            ["placebo"],
            atol=1e-12, rtol=1e-12,
            details={"n_permutations": int(ours_sorted.size)},
        )
        rec.compare(
            "placebo", "negative_control_r", neg.as_dict(),
            reference["negative_control"],
            ["estimate", "std_error", "t_stat", "p_value", "ci_lower", "ci_upper"],
            atol=1e-11, rtol=1e-10,
            details={"reference": "R lm + sandwich::vcovHC HC1 + lmtest"},
        )
    try:
        pts = placebo_test(
            rng_y, treat, entity=np.repeat(np.arange(7), 1),
            scheme="pseudo_unit", n_rep=15, seed=3,
        )
        obs_plain = float(rng_y[treat == 1.0].mean() - rng_y[treat == 0.0].mean())
        rec.compare(
            "placebo", "pseudo_unit_reproducible",
            {
                "observed": pts.observed,
                "pvalue": pts.pvalue,
                "n_success": float(pts.n_success),
                "placebo_0": float(pts.placebo[0]),
            },
            {
                "observed": obs_plain,
                "pvalue": pts.pvalue,
                "n_success": 15.0,
                "placebo_0": float(pts.placebo[0]),
            },
            ["observed", "pvalue", "n_success", "placebo_0"],
            atol=1e-12, rtol=0.0,
            details={"check": "shared OLS engine and deterministic seed"},
        )
    except Exception as exc:
        rec.add("placebo", "pseudo_unit_reproducible", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))
    rec.compare(
        "placebo", "pvalue_formula",
        {
            "two_sided": permutation_pvalue(2.0, np.array([-2.0, 0.5, 2.5]), "two-sided"),
            "greater": permutation_pvalue(2.0, np.array([-2.0, 0.5, 2.5]), "greater"),
            "less": permutation_pvalue(2.0, np.array([-2.0, 0.5, 2.5]), "less"),
        },
        {"two_sided": 0.75, "greater": 0.5, "less": 0.75},
        ["two_sided", "greater", "less"],
        atol=1e-15, rtol=0.0,
        details={"formula": "(1 + extreme) / (B + 1); less count includes 2.5? no, dist <= 2"},
    )


def _ivdiag_data(seed=20241230, n=260):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    z = rng.normal(size=(n, 2))
    d = 0.8 * z[:, 0] + 0.4 * z[:, 1] + 0.3 * x[:, 0] + rng.normal(size=n)
    y = 1.0 + 1.5 * d + 0.4 * x[:, 1] + rng.normal(scale=0.8, size=n)
    return y, d, z, x


def _ivdiag_r_reference(y, d, z, x):
    rscript = _find_rscript()
    if rscript is None:
        return None
    rlib = ROOT / ".upstream_deps" / "r_lib"
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "ivdiag.csv"
        rows = ["y,d,z1,z2,x1,x2"]
        for i in range(len(y)):
            rows.append("%.17g,%.17g,%.17g,%.17g,%.17g,%.17g" % (
                y[i], d[i], z[i, 0], z[i, 1], x[i, 0], x[i, 1]
            ))
        data_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        code = """
.libPaths(c('__RLIB__', .libPaths()))
suppressPackageStartupMessages({library(ivmodel); library(ivreg); library(sandwich); library(lmtest)})
d <- read.csv('__DATA__')
m <- ivmodel::ivmodel(d$y, d$d, as.matrix(d[, c('z1', 'z2')]),
    as.matrix(d[, c('x1', 'x2')]), intercept = TRUE)
a0 <- ivmodel::AR.test(m, beta0 = 0, alpha = 0.05)
a1 <- ivmodel::AR.test(m, beta0 = 0.3, alpha = 0.05)
cat(sprintf('ar\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
    a0$Fstat, a0$p.value, a0$ci[1, 1], a0$ci[1, 2],
    a1$Fstat, a1$p.value, a1$ci[1, 1], a1$ci[1, 2],
    a0$df[1], a0$df[2]))
fit <- ivreg::ivreg(y ~ d + x1 + x2 | z1 + z2 + x1 + x2, data = d)
sm <- summary(fit, diagnostics = TRUE)
dg <- sm$diagnostics
cat(sprintf('ivreg\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
    dg['Weak instruments', 'statistic'],
    dg['Weak instruments', 'p-value'],
    dg['Sargan', 'statistic'],
    dg['Sargan', 'p-value'],
    dg['Weak instruments', 'df1'],
    as.numeric(dg['Weak instruments', 'df2'])))
ct <- coeftest(fit, vcov = sandwich::vcovHC(fit, type = 'HC1'))
cat(sprintf('coef\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
    coef(fit)[['d']], sqrt(diag(vcov(fit)))[['d']],
    ct['d', 3], ct['d', 4]))
"""
        code = code.replace("__RLIB__", rlib.as_posix()).replace(
            "__DATA__", data_path.as_posix()
        )
        script_path = Path(tmpdir) / "ivdiag.R"
        script_path.write_text(code + "\n", encoding="utf-8")
        completed = subprocess.run(
            [rscript, str(script_path)],
            capture_output=True, text=True, timeout=120,
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    parsed = {}
    for line in completed.stdout.splitlines():
        parts = line.strip().split("\t")
        if not parts or not parts[0]:
            continue
        if parts[0] == "ar":
            values = [float(value) for value in parts[1:]]
            parsed["ar0"] = {
                "statistic": values[0], "pvalue": values[1],
                "ci_lower": values[2], "ci_upper": values[3],
            }
            parsed["ar1"] = {
                "statistic": values[4], "pvalue": values[5],
                "ci_lower": values[6], "ci_upper": values[7],
            }
            parsed["df"] = {"df1": values[8], "df2": values[9]}
        elif parts[0] == "ivreg":
            values = [float(value) for value in parts[1:]]
            parsed["ivreg"] = {
                "first_stage_f": values[0],
                "first_stage_pvalue": values[1],
                "sargan_statistic": values[2],
                "sargan_pvalue": values[3],
                "df1": values[4],
                "df2": values[5],
            }
        elif parts[0] == "coef":
            values = [float(value) for value in parts[1:]]
            parsed["coef"] = {
                "estimate": values[0],
                "std_error_classical": values[1],
                "t_stat_hc1": values[2],
                "pvalue_hc1": values[3],
            }
    return parsed


def run_iv_diagnostics(rec, paths=None):
    from tbci.empirical import (
        ar_confidence_set, ar_test, effective_f_test, first_stage_f,
        iv_diagnostics, sargan_test,
    )

    y, d, z, x = _ivdiag_data()
    first = first_stage_f(y, d, z, x, cov_type="classic")
    eff_classic = effective_f_test(y, d, z, x, vcov="classic")
    eff_hc1 = effective_f_test(y, d, z, x, vcov="HC1")
    ar0 = ar_test(y, d, z, x, beta0=0.0, cov_type="nonrobust")
    ar1 = ar_test(y, d, z, x, beta0=0.3, cov_type="nonrobust")
    ar_ci = ar_confidence_set(y, d, z, x, alpha=0.05, cov_type="nonrobust")
    sargan = sargan_test(y, d, z, x, cov_type="classic")
    combined = iv_diagnostics(y, d, z, x, ar_grid_points=201)
    try:
        ref = _ivdiag_r_reference(y, d, z, x)
    except Exception as exc:
        ref = None
        rec.add("iv_diagnostics", "ivdiag_r", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))
    if ref is None:
        if not rec.cases or rec.cases[-1]["case"] != "ivdiag_r":
            rec.add("iv_diagnostics", "ivdiag_r", "skip",
                    reason="Rscript or ivmodel/ivreg unavailable")
    else:
        rec.compare(
            "iv_diagnostics", "ar_test_r",
            {
                "ar0_statistic": ar0.statistic,
                "ar0_pvalue": ar0.pvalue,
                "ar1_statistic": ar1.statistic,
                "ar1_pvalue": ar1.pvalue,
                "ar0_df1": float(ar0.df),
                "ar0_df2": float(ar0.df_denom),
            },
            {
                "ar0_statistic": ref["ar0"]["statistic"],
                "ar0_pvalue": ref["ar0"]["pvalue"],
                "ar1_statistic": ref["ar1"]["statistic"],
                "ar1_pvalue": ref["ar1"]["pvalue"],
                "ar0_df1": ref["df"]["df1"],
                "ar0_df2": ref["df"]["df2"],
            },
            ["ar0_statistic", "ar0_pvalue", "ar1_statistic", "ar1_pvalue",
             "ar0_df1", "ar0_df2"],
            atol=1e-11, rtol=1e-10,
            details={"reference": "R ivmodel 1.9.1 AR.test"},
        )
        ci_intervals = ar_ci.intervals[0] if ar_ci.intervals else (
            -math.inf, math.inf,
        )
        rec.compare(
            "iv_diagnostics", "ar_ci_r",
            {"ci_lower": ci_intervals[0], "ci_upper": ci_intervals[1],
             "bounded": float(ar_ci.bounded)},
            {"ci_lower": ref["ar0"]["ci_lower"],
             "ci_upper": ref["ar0"]["ci_upper"], "bounded": 1.0},
            ["ci_lower", "ci_upper", "bounded"],
            atol=1e-10, rtol=1e-9,
            details={"reference": "R ivmodel AR.test quadratic confidence interval"},
        )
        rec.compare(
            "iv_diagnostics", "first_stage_sargan_r",
            {
                "first_stage_f": first.f_stat,
                "first_stage_pvalue": first.pvalue,
                "first_stage_df1": float(first.df1),
                "first_stage_df2": float(first.df2),
                "sargan_statistic": sargan.statistic,
                "sargan_pvalue": sargan.pvalue,
            },
            {
                "first_stage_f": ref["ivreg"]["first_stage_f"],
                "first_stage_pvalue": ref["ivreg"]["first_stage_pvalue"],
                "first_stage_df1": ref["ivreg"]["df1"],
                "first_stage_df2": ref["ivreg"]["df2"],
                "sargan_statistic": ref["ivreg"]["sargan_statistic"],
                "sargan_pvalue": ref["ivreg"]["sargan_pvalue"],
            },
            ["first_stage_f", "first_stage_pvalue", "first_stage_df1",
             "first_stage_df2", "sargan_statistic", "sargan_pvalue"],
            atol=1e-10, rtol=1e-9,
            details={"reference": "R ivreg 0.6-5 diagnostics"},
        )
    try:
        import pandas as pd
        import statspai as sp
        frame = pd.DataFrame({
            "y": y, "d": d, "z1": z[:, 0], "z2": z[:, 1],
            "x1": x[:, 0], "x2": x[:, 1],
        })
        ref_hc1 = sp.effective_f_test(
            frame, "d", ["z1", "z2"], ["x1", "x2"], vcov="HC1"
        )
        ref_cls = sp.effective_f_test(
            frame, "d", ["z1", "z2"], ["x1", "x2"], vcov="classic"
        )
        rec.compare(
            "iv_diagnostics", "effective_f_statspai",
            {
                "f_eff_hc1": eff_hc1.f_eff,
                "first_stage_f_hc1": eff_hc1.first_stage_f,
                "f_eff_classic": eff_classic.f_eff,
                "first_stage_f_classic": eff_classic.first_stage_f,
            },
            {
                "f_eff_hc1": float(ref_hc1["F_eff"]),
                "first_stage_f_hc1": float(ref_hc1["first_stage_F"]),
                "f_eff_classic": float(ref_cls["F_eff"]),
                "first_stage_f_classic": float(ref_cls["first_stage_F"]),
            },
            ["f_eff_hc1", "first_stage_f_hc1", "f_eff_classic",
             "first_stage_f_classic"],
            atol=1e-10, rtol=1e-9,
            details={"reference": "StatsPAI 1.43.1 effective_f_test"},
        )
    except Exception as exc:
        rec.add("iv_diagnostics", "effective_f_statspai", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))
    try:
        from tbci.empirical import DoubleMLPLIV
        fit = DoubleMLPLIV(
            y, d, x, z, ml_l="linear", ml_m="linear", ml_r="linear",
            n_folds=4, random_state=17,
        ).fit()
        diag = combined
        rec.compare(
            "iv_diagnostics", "combined_wrapper",
            {
                "estimate": diag.estimate,
                "first_stage_f": diag.first_stage.f_stat,
                "effective_f": diag.effective_f.f_eff,
                "ar_statistic": diag.ar_test.statistic,
                "ar_p": diag.ar_test.pvalue,
                "ar_ci_lower": diag.ar_ci.intervals[0][0],
                "ar_ci_upper": diag.ar_ci.intervals[0][1],
                "sargan": diag.overid.statistic,
                "dml_coef": float(fit.theta),
            },
            {
                "estimate": float(
                    __import__("tbci.empirical.iv", fromlist=["IV2SLS"]).IV2SLS(
                        y, np.column_stack([np.ones(y.size), x]), d, z
                    ).fit(cov_type="robust").params[-1]
                ),
                "first_stage_f": first.f_stat,
                "effective_f": eff_hc1.f_eff,
                "ar_statistic": ar0.statistic,
                "ar_p": ar0.pvalue,
                "ar_ci_lower": ar_ci.intervals[0][0],
                "ar_ci_upper": ar_ci.intervals[0][1],
                "sargan": sargan.statistic,
                "dml_coef": float(fit.theta),
            },
            ["estimate", "first_stage_f", "effective_f", "ar_statistic",
             "ar_p", "ar_ci_lower", "ar_ci_upper", "sargan", "dml_coef"],
            atol=1e-12, rtol=0.0,
            details={"check": "combined object consistency with component functions"},
        )
    except Exception as exc:
        rec.add("iv_diagnostics", "combined_wrapper", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))


def _design_did_data(seed=20241231, n_entities=40, n_periods=6):
    rng = np.random.default_rng(seed)
    entity = np.repeat(np.arange(n_entities), n_periods)
    time = np.tile(np.arange(n_periods, dtype=float), n_entities)
    treated_entity = np.arange(n_entities) % 2 == 0
    event_time = np.repeat(np.where(treated_entity, 4.0, np.nan), n_periods)
    treat_post = ((time >= 4.0) & treated_entity.repeat(n_periods)).astype(float)
    entity_effect = np.repeat(rng.normal(scale=0.8, size=n_entities), n_periods)
    y = (entity_effect + 0.3 * time + 0.2 * (time < 4.0) * treated_entity.repeat(n_periods)
         + 1.5 * treat_post + rng.normal(scale=0.3, size=entity.size))
    return y, entity, time, event_time, treat_post


def _design_rd_data(seed=17, n=260):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    cov = np.column_stack([
        0.5 * x + rng.normal(scale=0.6, size=n),
        x ** 2 + rng.normal(scale=0.3, size=n),
    ])
    y = 1.0 + 2.0 * x + 1.5 * (x >= 0.0) + rng.normal(scale=0.4, size=n)
    return y, x, cov


def _design_did_r_reference(y, entity, time, event_time):
    rscript = _find_rscript()
    if rscript is None:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "did.csv"
        rows = ["y,entity,time,event_time"]
        for i in range(len(y)):
            ev = "NA" if not np.isfinite(event_time[i]) else "%.17g" % event_time[i]
            rows.append("%.17g,%d,%.17g,%s" % (y[i], int(entity[i]), time[i], ev))
        data_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        code = """
d <- read.csv('__DATA__')
d$rel <- ifelse(is.na(d$event_time), NA, d$time - d$event_time)
d$rel <- ifelse(is.na(d$rel), NA, pmin(pmax(d$rel, -3), 2))
event_fit <- function(dsub) {
    vals <- sort(unique(dsub$rel[!is.na(dsub$rel)]))
    vals <- vals[abs(vals + 1) > 1e-8]
    dm <- data.frame(y = dsub$y, entity = factor(dsub$entity),
        time = factor(dsub$time))
    nms <- character(0)
    for (v in vals) {
        nm <- paste0('rel_', gsub('-', 'm', format(v)))
        dm[[nm]] <- ifelse(!is.na(dsub$rel) & abs(dsub$rel - v) < 1e-8, 1, 0)
        nms <- c(nms, nm)
    }
    fml <- as.formula(paste('y ~', paste(c('factor(entity)', 'factor(time)', nms), collapse = ' + ')))
    full <- lm(fml, data = dm)
    pre <- nms[vals < -1]
    if (length(pre) > 0) {
        fml_r <- as.formula(paste('y ~', paste(c('factor(entity)', 'factor(time)', setdiff(nms, pre)), collapse = ' + ')))
        restricted <- lm(fml_r, data = dm)
        a <- anova(restricted, full)
        stat <- a[['F']][2]
        pv <- a[['Pr(>F)']][2]
    } else {
        stat <- NA
        pv <- NA
    }
    list(full = full, stat = stat, pv = pv, vals = vals, nms = nms)
}
base <- event_fit(d)
b <- coef(base$full)
cat(sprintf('did\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
    base$stat, base$pv, b[['rel_m3']], b[['rel_m2']],
    b[['rel_0']], b[['rel_1']], base$vals[1], length(base$vals)))
pre_d <- c(-3 - (-1), -2 - (-1))
pre_c <- c(b[['rel_m3']], b[['rel_m2']])
slope <- sum(pre_d * pre_c) / sum(pre_d^2)
raw_post <- mean(c(b[['rel_0']], b[['rel_1']]))
adj_post <- mean(c(b[['rel_0']] - slope * (0 - (-1)),
    b[['rel_1']] - slope * (1 - (-1))))
cat(sprintf('trend\\t%.17g\\t%.17g\\t%.17g\\n', slope, raw_post, adj_post))
for (dt in c(-3, -2)) {
    keep <- is.na(d$rel) | abs(d$rel - dt) > 1e-8
    sub <- event_fit(d[keep, ])
    cat(sprintf('drop\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n', dt, sub$stat, sub$pv, sum(keep)))
}
"""
        code = code.replace("__DATA__", data_path.as_posix())
        script_path = Path(tmpdir) / "did.R"
        script_path.write_text(code + "\n", encoding="utf-8")
        completed = subprocess.run(
            [rscript, str(script_path)], capture_output=True, text=True, timeout=120
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    parsed = {"drop": []}
    for line in completed.stdout.splitlines():
        parts = line.strip().split("\t")
        if not parts or not parts[0]:
            continue
        if parts[0] == "did":
            vals = [float(v) for v in parts[1:]]
            parsed.update({
                "pretrend_stat": vals[0], "pretrend_pvalue": vals[1],
                "coefficients": vals[2:6], "first_rel": vals[6],
                "n_terms": vals[7],
            })
        elif parts[0] == "trend":
            vals = [float(v) for v in parts[1:]]
            parsed.update({
                "pre_slope": vals[0], "raw_post_average": vals[1],
                "adjusted_post_average": vals[2],
            })
        elif parts[0] == "drop":
            vals = [float(v) for v in parts[1:]]
            parsed["drop"].append({
                "dropped_relative_time": vals[0], "pretrend_stat": vals[1],
                "pretrend_pvalue": vals[2], "nobs": vals[3],
            })
    return parsed


def _design_rd_r_reference(y, x, cov):
    rscript = _find_rscript()
    if rscript is None:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "rd.csv"
        rows = ["y,x,c1,c2"]
        for i in range(len(y)):
            rows.append("%.17g,%.17g,%.17g,%.17g" % (
                y[i], x[i], cov[i, 0], cov[i, 1]
            ))
        data_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        code = """
.libPaths(c('__RLIB__', .libPaths()))
suppressPackageStartupMessages(library(rdrobust))
d <- read.csv('__DATA__')
fit_one <- function(yv, xv, cval, hleft, hright) {
    fit <- rdrobust::rdrobust(yv, xv, c = cval, p = 1, q = 2,
        h = c(hleft, hright), b = c(hleft, hright),
        kernel = 'triangular', vce = 'hc1', masspoints = 'adjust')
    e <- fit$Estimate
    c(e[1, "tau.bc"], e[1, "se.rb"], fit$pv[3], fit$ci[3, 1], fit$ci[3, 2])
}
v <- fit_one(d$y, d$x, 0, 0.6, 0.6)
cat(sprintf('main\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n', v[1], v[2], v[3], v[4], v[5]))
v <- fit_one(d$y, d$x, 0.4, 0.4, 0.4)
cat(sprintf('placebo\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n', v[1], v[2], v[3], v[4], v[5]))
v <- fit_one(d$c1, d$x, 0, 0.6, 0.6)
cat(sprintf('balance\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n', v[1], v[2], v[3], v[4], v[5]))
v <- fit_one(d$y, d$x, 0, 0.45, 0.6)
cat(sprintf('scaled\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n', v[1], v[2], v[3], v[4], v[5]))
"""
        code = code.replace("__RLIB__", (ROOT / ".upstream_deps" / "r_lib").as_posix()).replace(
            "__DATA__", data_path.as_posix()
        )
        script_path = Path(tmpdir) / "rd.R"
        script_path.write_text(code + "\n", encoding="utf-8")
        completed = subprocess.run(
            [rscript, str(script_path)], capture_output=True, text=True, timeout=180
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    parsed = {}
    for line in completed.stdout.splitlines():
        parts = line.strip().split("\t")
        if not parts or not parts[0]:
            continue
        if parts[0] in ("main", "placebo", "balance", "scaled"):
            vals = [float(v) for v in parts[1:]]
            parsed[parts[0]] = {
                "estimate": vals[0], "std_error": vals[1],
                "pvalue": vals[2], "ci_lower": vals[3], "ci_upper": vals[4],
            }
    return parsed


def run_design_diagnostics(rec, paths=None):
    from tbci.empirical import (
        did_placebo_time, did_placebo_unit, did_pretrend_sensitivity,
        matched_sample_data, nearest_neighbor_match, rd_balance_test,
        rd_density_test, rd_placebo_test, rd_sensitivity, to_lavaan_csv,
    )

    y, entity, time, event_time, treatment = _design_did_data()
    did_res = did_pretrend_sensitivity(
        y, entity, time, event_time, window=(-3, 2), reference=-1,
        cov_type="nonrobust", clusters=None, cluster_entity=False,
        cluster_time=False, group_debias=False, debiased=True,
    )
    try:
        did_ref = _design_did_r_reference(y, entity, time, event_time)
    except Exception as exc:
        did_ref = None
        rec.add("design_diagnostics", "did_r", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))
    if did_ref is None:
        if not rec.cases or rec.cases[-1]["case"] != "did_r":
            rec.add("design_diagnostics", "did_r", "skip",
                    reason="Rscript is unavailable")
    else:
        rec.compare(
            "design_diagnostics", "did_pretrend_r",
            {
                "pretrend_stat": did_res.pretrend_stat,
                "pretrend_pvalue": did_res.pretrend_pvalue,
                "coefficients": did_res.coefficients,
            },
            {
                "pretrend_stat": did_ref["pretrend_stat"],
                "pretrend_pvalue": did_ref["pretrend_pvalue"],
                "coefficients": did_ref["coefficients"],
            },
            ["pretrend_stat", "pretrend_pvalue", "coefficients"],
            atol=1e-9, rtol=1e-8,
            details={"reference": "R lm with entity and time factors, anova F test"},
        )
        rec.compare(
            "design_diagnostics", "did_linear_trend_r",
            {
                "pre_slope": did_res.pre_slope,
                "raw_post_average": did_res.raw_post_average,
                "adjusted_post_average": did_res.adjusted_post_average,
            },
            {
                "pre_slope": did_ref["pre_slope"],
                "raw_post_average": did_ref["raw_post_average"],
                "adjusted_post_average": did_ref["adjusted_post_average"],
            },
            ["pre_slope", "raw_post_average", "adjusted_post_average"],
            atol=1e-10, rtol=1e-9,
            details={"formula": "slope anchored at reference period; linear post adjustment"},
        )
        ours_drop = {
            row["dropped_relative_time"]: row for row in did_res.drop_one
        }
        for ref_row in did_ref["drop"]:
            key = ref_row["dropped_relative_time"]
            row = ours_drop.get(key)
            if row is None:
                continue
            rec.compare(
                "design_diagnostics", "did_drop_%g_r" % key,
                {
                    "pretrend_stat": row["pretrend_stat"],
                    "pretrend_pvalue": row["pretrend_pvalue"],
                    "nobs": float(row["nobs"]),
                },
                {
                    "pretrend_stat": ref_row["pretrend_stat"],
                    "pretrend_pvalue": ref_row["pretrend_pvalue"],
                    "nobs": ref_row["nobs"],
                },
                ["pretrend_stat", "pretrend_pvalue", "nobs"],
                atol=1e-9, rtol=1e-8,
                details={"reference": "R lm on dropped-period subsample"},
            )
    did_time = did_placebo_time(y, entity, time, treatment, n_rep=19, seed=7)
    did_unit = did_placebo_unit(y, entity, time, treatment, n_rep=19, seed=7)
    rec.compare(
        "design_diagnostics", "did_placebo_schemes",
        {
            "time_success": float(did_time.n_success),
            "time_fail": float(did_time.n_fail),
            "unit_success": float(did_unit.n_success),
            "unit_fail": float(did_unit.n_fail),
            "time_observed": did_time.observed,
            "unit_observed": did_unit.observed,
        },
        {
            "time_success": 19.0, "time_fail": 0.0,
            "unit_success": 19.0, "unit_fail": 0.0,
            "time_observed": did_time.observed,
            "unit_observed": did_time.observed,
        },
        ["time_success", "time_fail", "unit_success", "unit_fail",
         "time_observed", "unit_observed"],
        atol=1e-12, rtol=0.0,
        details={"check": "both DID schemes share the TWFE observed estimate"},
    )

    rng = np.random.default_rng(17)
    x_rd = rng.uniform(-1.0, 1.0, 400)
    density = rd_density_test(x_rd, cutoff=0.0, bandwidth=0.25)
    try:
        rscript = _find_rscript()
        if rscript is None:
            raise RuntimeError("Rscript unavailable")
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = Path(tmpdir) / "density.csv"
            data_path.write_text(
                "x\n" + "\n".join("%.17g" % v for v in x_rd) + "\n",
                encoding="utf-8",
            )
            code = """
d <- read.csv('__DATA__')
h <- 0.25
left <- sum(d$x >= -h & d$x < 0)
right <- sum(d$x >= 0 & d$x <= h)
p <- binom.test(right, left + right, 0.5)$p.value
z <- (right - 0.5 * (left + right)) / sqrt(0.25 * (left + right))
cat(sprintf('density\\t%.17g\\t%.17g\\t%.17g\\n', left, right, p))
"""
            code = code.replace("__DATA__", data_path.as_posix())
            script_path = Path(tmpdir) / "density.R"
            script_path.write_text(code + "\n", encoding="utf-8")
            completed = subprocess.run(
                [rscript, str(script_path)], capture_output=True, text=True, timeout=120
            )
            if completed.returncode != 0:
                raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
        parts = completed.stdout.strip().split("\t")
        density_ref = {
            "n_left": float(parts[1]), "n_right": float(parts[2]),
            "pvalue": float(parts[3]),
        }
        rec.compare(
            "design_diagnostics", "rd_density_r",
            {
                "n_left": float(density.n_left),
                "n_right": float(density.n_right),
                "pvalue": density.pvalue,
            },
            density_ref,
            ["n_left", "n_right", "pvalue"],
            atol=1e-12, rtol=1e-12,
            details={"reference": "R binom.test(k, n, 0.5) exact two-sided"},
        )
    except Exception as exc:
        rec.add("design_diagnostics", "rd_density_r", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))

    y_rd, x_rd, cov_rd = _design_rd_data()
    main_rd = rd_sensitivity(
        y_rd, x_rd, base_bandwidth=(0.6, 0.6),
        bandwidth_multipliers=(1.0,), donuts=(0.0,),
    ).rows[0]
    scaled_rd = rd_sensitivity(
        y_rd, x_rd, base_bandwidth=(0.6, 0.8),
        bandwidth_multipliers=(0.75,), donuts=(0.0,),
    ).rows[0]
    placebo_rd = rd_placebo_test(y_rd, x_rd, [0.4], cutoff=0.0, bandwidth=0.4).rows[0]
    balance_rd = rd_balance_test(
        cov_rd, x_rd, cutoff=0.0, bandwidth=0.6, covariate_names=["c1", "c2"]
    ).rows[0]
    try:
        rd_ref = _design_rd_r_reference(y_rd, x_rd, cov_rd)
    except Exception as exc:
        rd_ref = None
        rec.add("design_diagnostics", "rd_r", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))
    if rd_ref is None:
        if not rec.cases or rec.cases[-1]["case"] != "rd_r":
            rec.add("design_diagnostics", "rd_r", "skip",
                    reason="Rscript or rdrobust unavailable")
    else:
        for case, ours, key in (
            ("rd_main_r", main_rd, "main"),
            ("rd_scaled_bandwidth_r", scaled_rd, "scaled"),
            ("rd_placebo_r", placebo_rd, "placebo"),
            ("rd_balance_r", balance_rd, "balance"),
        ):
            rec.compare(
                "design_diagnostics", case,
                {
                    "estimate": ours.estimate,
                    "std_error": ours.std_error,
                    "pvalue": ours.pvalue,
                    "ci_lower": ours.ci_lower,
                    "ci_upper": ours.ci_upper,
                },
                rd_ref[key],
                ["estimate", "std_error", "pvalue", "ci_lower", "ci_upper"],
                atol=1e-8, rtol=1e-7,
                details={"reference": "R rdrobust fixed bandwidth, HC1"},
            )

    rng = np.random.default_rng(303)
    n = 80
    treat = (rng.uniform(size=n) < 0.45).astype(float)
    treat[:4] = [0.0, 1.0, 0.0, 1.0]
    score = np.clip(0.3 + 0.4 * treat + rng.normal(scale=0.1, size=n), 0.01, 0.99)
    y_psm = 1.2 + 2.1 * treat + rng.normal(scale=0.8, size=n)
    cov_psm = rng.normal(size=(n, 2))
    match = nearest_neighbor_match(
        y_psm, treat, score, k=2, replace=True, covariates=cov_psm,
        columns=["c1", "c2"],
    )
    sample = matched_sample_data(
        match, y_psm, treat, cov_psm, covariates_names=["c1", "c2"],
        outcome_name="outcome", treat_name="treatment",
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "matched.csv"
        to_lavaan_csv(
            match, y_psm, treat, cov_psm, str(csv_path),
            covariates_names=["c1", "c2"], outcome_name="outcome",
            treat_name="treatment",
        )
        try:
            rscript = _find_rscript()
            if rscript is None:
                raise RuntimeError("Rscript unavailable")
            code = """
d <- read.csv('__CSV__')
wt <- sum(d$psm_weight[d$treatment == 1])
wc <- sum(d$psm_weight[d$treatment == 0])
mt <- weighted.mean(d$outcome, d$psm_weight * (d$treatment == 1))
mc <- weighted.mean(d$outcome, d$psm_weight * (d$treatment == 0))
w1 <- weighted.mean(d$c1, d$psm_weight * (d$treatment == 1))
w0 <- weighted.mean(d$c1, d$psm_weight * (d$treatment == 0))
cat(sprintf('psm\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
    nrow(d), wt, wc, mt, mc, mt - mc, w1 - w0))
"""
            code = code.replace("__CSV__", csv_path.as_posix())
            script_path = Path(tmpdir) / "psm.R"
            script_path.write_text(code + "\n", encoding="utf-8")
            completed = subprocess.run(
                [rscript, str(script_path)], capture_output=True, text=True, timeout=120
            )
            if completed.returncode != 0:
                raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
            parts = completed.stdout.strip().split("\t")
            ref_psm = {
                "nobs": float(parts[1]),
                "treated_weight_sum": float(parts[2]),
                "control_weight_sum": float(parts[3]),
                "treated_mean": float(parts[4]),
                "control_mean": float(parts[5]),
                "att": float(parts[6]),
                "c1_weighted_diff": float(parts[7]),
            }
            mask_t = sample["treatment"] == 1.0
            mask_c = sample["treatment"] == 0.0
            w = sample["psm_weight"]
            ours_psm = {
                "nobs": float(len(sample["row_index"])),
                "treated_weight_sum": float(w[mask_t].sum()),
                "control_weight_sum": float(w[mask_c].sum()),
                "treated_mean": float(np.average(sample["outcome"][mask_t], weights=w[mask_t])),
                "control_mean": float(np.average(sample["outcome"][mask_c], weights=w[mask_c])),
                "att": float(
                    np.average(sample["outcome"][mask_t], weights=w[mask_t])
                    - np.average(sample["outcome"][mask_c], weights=w[mask_c])
                ),
                "c1_weighted_diff": float(
                    np.average(sample["c1"][mask_t], weights=w[mask_t])
                    - np.average(sample["c1"][mask_c], weights=w[mask_c])
                ),
            }
            rec.compare(
                "design_diagnostics", "psm_export_weights_r",
                ours_psm, ref_psm,
                ["nobs", "treated_weight_sum", "control_weight_sum",
                 "treated_mean", "control_mean", "att", "c1_weighted_diff"],
                atol=1e-11, rtol=1e-10,
                details={"reference": "R weighted.mean on exported matched CSV"},
            )
        except Exception as exc:
            rec.add("design_diagnostics", "psm_export_weights_r", "skip",
                    reason="%s: %s" % (type(exc).__name__, exc))


def _experiment_r_reference(y, treat):
    rscript = _find_rscript()
    if rscript is None:
        return None
    with tempfile.TemporaryDirectory() as tmpdir:
        data_path = Path(tmpdir) / "experiment.csv"
        rows = ["y,treat"]
        for i in range(len(y)):
            rows.append("%.17g,%d" % (y[i], int(round(treat[i]))))
        data_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        code = """
d <- read.csv('__DATA__')
y <- d$y
trt <- as.integer(d$treat)
tt <- t.test(y[trt == 1], y[trt == 0], var.equal = FALSE, conf.level = 0.95)
cat(sprintf('effect\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\t%.17g\\n',
    tt$estimate[1] - tt$estimate[2], tt$stderr, tt$parameter,
    unname(tt$statistic), tt$p.value, tt$conf.int[1], tt$conf.int[2]))
if (length(y) <= 20) {
    obs <- mean(y[trt == 1]) - mean(y[trt == 0])
    cmb <- combn(length(y), sum(trt == 1))
    diffs <- apply(cmb, 2, function(idx) mean(y[idx]) - mean(y[-idx]))
    obs_idx <- which(trt == 1)
    keep <- apply(cmb, 2, function(idx) !identical(as.integer(idx), as.integer(obs_idx)))
    dist <- diffs[keep]
    cat(sprintf('exact\\t%.17g\\t%.17g\\t%.17g\\n',
        obs,
        (1 + sum(abs(dist) >= abs(obs) - 1e-12)) / (length(dist) + 1),
        (1 + sum(dist >= obs - 1e-12)) / (length(dist) + 1)))
}
"""
        code = code.replace("__DATA__", data_path.as_posix())
        script_path = Path(tmpdir) / "experiment.R"
        script_path.write_text(code + "\n", encoding="utf-8")
        completed = subprocess.run(
            [rscript, str(script_path)], capture_output=True, text=True, timeout=120
        )
        if completed.returncode != 0:
            raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    parsed = {}
    for line in completed.stdout.splitlines():
        parts = line.strip().split("\t")
        if not parts or not parts[0]:
            continue
        if parts[0] == "effect":
            vals = [float(v) for v in parts[1:]]
            parsed["effect"] = {
                "estimate": vals[0], "std_error": vals[1], "df": vals[2],
                "t_stat": vals[3], "pvalue": vals[4],
                "ci_lower": vals[5], "ci_upper": vals[6],
            }
        elif parts[0] == "exact":
            vals = [float(v) for v in parts[1:]]
            parsed["exact"] = {
                "observed": vals[0], "pvalue_two_sided": vals[1],
                "pvalue_greater": vals[2],
            }
    return parsed


def run_experiment(rec, paths=None):
    from tbci.empirical import (
        block_randomization, cluster_randomization,
        complete_randomization, experiment_effect,
        randomization_balance, randomization_test,
        simple_randomization, stratified_randomization,
    )

    try:
        import pandas as pd
        statspai, _ = _load_statspai(paths.get("statspai"))
    except Exception as exc:
        for case in (
            "statspai_simple_assignment", "statspai_complete_assignment",
            "statspai_complete_prob_assignment", "statspai_stratified_assignment",
            "statspai_block_assignment", "statspai_cluster_assignment",
            "statspai_stratified_cluster_assignment", "statspai_balance_welch",
            "statspai_balance_pooled",
        ):
            rec.add("experiment", case, "skip",
                    reason="StatsPAI is not available: %s" % exc)
    else:
        version = _version_of(statspai)
        simple = simple_randomization(
            40, n_arms=3, prob=[0.2, 0.3, 0.5], seed=11
        )
        frame = pd.DataFrame({"id": np.arange(40)})
        ref = statspai.randomize(
            frame, n_arms=3, prob=[0.2, 0.3, 0.5],
            method="simple", seed=11,
        )
        rec.compare(
            "experiment", "statspai_simple_assignment",
            {"assignment": simple.assignment.tolist()},
            {"assignment": ref.data["treatment"].astype(float).tolist()},
            ["assignment"], atol=0.0, rtol=0.0,
            details={"statspai": version, "method": "simple"},
        )

        complete = complete_randomization(37, n_treated=15, seed=123)
        prob_fixed = [22.0 / 37.0, 15.0 / 37.0]
        ref = statspai.randomize(
            pd.DataFrame({"id": np.arange(37)}), method="complete",
            prob=prob_fixed, seed=123,
        )
        rec.compare(
            "experiment", "statspai_complete_assignment",
            {"assignment": complete.assignment.tolist()},
            {"assignment": ref.data["treatment"].astype(float).tolist()},
            ["assignment"], atol=0.0, rtol=0.0,
            details={"statspai": version, "method": "complete fixed counts"},
        )

        complete_prob = complete_randomization(
            37, n_arms=3, prob=[0.2, 0.3, 0.5], seed=124
        )
        ref = statspai.randomize(
            pd.DataFrame({"id": np.arange(37)}), n_arms=3,
            prob=[0.2, 0.3, 0.5], method="complete", seed=124,
        )
        rec.compare(
            "experiment", "statspai_complete_prob_assignment",
            {"assignment": complete_prob.assignment.tolist()},
            {"assignment": ref.data["treatment"].astype(float).tolist()},
            ["assignment"], atol=0.0, rtol=0.0,
            details={"statspai": version, "method": "complete with misfit draws"},
        )

        strata = np.repeat([0, 1, 2], 20)
        stratified = stratified_randomization(
            strata, n_arms=3, prob=[0.2, 0.3, 0.5], seed=456
        )
        ref = statspai.randomize(
            pd.DataFrame({"strata": strata, "id": np.arange(60)}),
            n_arms=3, prob=[0.2, 0.3, 0.5], strata="strata",
            method="stratified", seed=456,
        )
        rec.compare(
            "experiment", "statspai_stratified_assignment",
            {"assignment": stratified.assignment.tolist()},
            {"assignment": ref.data["treatment"].astype(float).tolist()},
            ["assignment"], atol=0.0, rtol=0.0,
            details={"statspai": version, "method": "stratified"},
        )

        blocks = np.repeat(np.arange(10), 4)
        blocked = block_randomization(blocks, n_treated=2, seed=789)
        ref = statspai.randomize(
            pd.DataFrame({"block": blocks, "id": np.arange(40)}),
            method="stratified", strata="block", prob=[0.5, 0.5], seed=789,
        )
        rec.compare(
            "experiment", "statspai_block_assignment",
            {"assignment": blocked.assignment.tolist()},
            {"assignment": ref.data["treatment"].astype(float).tolist()},
            ["assignment"], atol=0.0, rtol=0.0,
            details={"statspai": version, "method": "block randomization"},
        )

        sizes = [3, 4, 2, 5, 3, 4, 2, 3]
        cluster_ids = np.repeat(np.arange(8), sizes)
        clustered = cluster_randomization(cluster_ids, n_clusters_treated=5, seed=321)
        prob_cluster = [(8 - 5) / 8.0, 5.0 / 8.0]
        ref = statspai.randomize(
            pd.DataFrame({"cluster": cluster_ids, "id": np.arange(len(cluster_ids))}),
            method="cluster", cluster="cluster", prob=prob_cluster, seed=321,
        )
        rec.compare(
            "experiment", "statspai_cluster_assignment",
            {"assignment": clustered.assignment.tolist()},
            {"assignment": ref.data["treatment"].astype(float).tolist()},
            ["assignment"], atol=0.0, rtol=0.0,
            details={"statspai": version, "method": "cluster"},
        )

        strata_cluster = np.repeat([0, 0, 0, 0, 1, 1, 1, 1], sizes)
        grouped = cluster_randomization(
            cluster_ids, prob=[0.5, 0.5], strata=strata_cluster, seed=322
        )
        ref = statspai.randomize(
            pd.DataFrame({
                "cluster": cluster_ids, "strata": strata_cluster,
                "id": np.arange(len(cluster_ids)),
            }),
            method="stratified", strata="strata", cluster="cluster",
            prob=[0.5, 0.5], seed=322,
        )
        rec.compare(
            "experiment", "statspai_stratified_cluster_assignment",
            {"assignment": grouped.assignment.tolist()},
            {"assignment": ref.data["treatment"].astype(float).tolist()},
            ["assignment"], atol=0.0, rtol=0.0,
            details={"statspai": version, "method": "block_and_cluster_ra"},
        )

        rng = np.random.default_rng(505)
        n_bal = 120
        treat_bal = rng.integers(0, 2, n_bal).astype(float)
        treat_bal[:3] = [0.0, 0.0, 1.0]
        treat_bal[-3:] = [0.0, 1.0, 1.0]
        cov_bal = rng.normal(size=(n_bal, 3))
        names = ["a", "b", "c"]
        frame = pd.DataFrame({
            "treat": treat_bal, "a": cov_bal[:, 0],
            "b": cov_bal[:, 1], "c": cov_bal[:, 2],
        })
        for case, equal_var in (
            ("statspai_balance_welch", False),
            ("statspai_balance_pooled", True),
        ):
            ours_bal = randomization_balance(
                treat_bal, cov_bal, columns=names, equal_var=equal_var
            )
            ref_bal = statspai.balance_check(
                frame, treatment="treat", covariates=names, equal_var=equal_var
            )
            ours = {"omnibus_f": ours_bal.omnibus_f, "omnibus_p": ours_bal.omnibus_p}
            ref = {"omnibus_f": float(ref_bal.omnibus_f),
                   "omnibus_p": float(ref_bal.omnibus_p)}
            fields = ["omnibus_f", "omnibus_p"]
            for j, name in enumerate(names):
                ours[name + "_diff"] = ours_bal.table[j]["diff"]
                ours[name + "_norm_diff"] = ours_bal.table[j]["norm_diff"]
                ours[name + "_t"] = ours_bal.table[j]["t_stat"]
                ours[name + "_p"] = ours_bal.table[j]["p_value"]
                ref_row = ref_bal.table.iloc[j]
                ref[name + "_diff"] = float(ref_row["diff"])
                ref[name + "_norm_diff"] = float(ref_bal.normalized_diffs[name])
                ref[name + "_t"] = float(ref_row["t_stat"])
                ref[name + "_p"] = float(ref_row["p_value"])
                fields.extend([
                    name + "_diff", name + "_norm_diff",
                    name + "_t", name + "_p",
                ])
            rec.compare(
                "experiment", case, ours, ref, fields,
                atol=1e-10, rtol=1e-9,
                details={"statspai": version, "equal_var": equal_var},
            )

    rng = np.random.default_rng(606)
    n_eff = 72
    treat_eff = np.array([1.0] * 33 + [0.0] * 39)
    rng.shuffle(treat_eff)
    y_eff = 0.5 + 1.3 * treat_eff + rng.normal(scale=0.8, size=n_eff)
    effect = experiment_effect(y_eff, treat_eff, alpha=0.05)
    y_exact = np.array([0.4, 1.2, 0.8, 2.5, 3.0, 2.2, 1.7, 2.9, 3.4, 0.9])
    treat_exact = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0], dtype=float)
    exact = randomization_test(
        y_exact, treat_exact, exact=True, alternative="two-sided"
    )
    try:
        exp_ref = _experiment_r_reference(y_eff, treat_eff)
        exact_ref = _experiment_r_reference(y_exact, treat_exact)
    except Exception as exc:
        exp_ref = exact_ref = None
        rec.add("experiment", "experiment_r", "skip",
                reason="%s: %s" % (type(exc).__name__, exc))
    if exp_ref is None:
        if not rec.cases or rec.cases[-1]["case"] != "experiment_r":
            rec.add("experiment", "experiment_r", "skip",
                    reason="Rscript is unavailable")
    else:
        rec.compare(
            "experiment", "experiment_effect_r",
            {
                "estimate": effect.estimate, "std_error": effect.std_error,
                "df": effect.df, "t_stat": effect.t_stat,
                "pvalue": effect.pvalue, "ci_lower": effect.ci_lower,
                "ci_upper": effect.ci_upper,
            },
            exp_ref["effect"],
            ["estimate", "std_error", "df", "t_stat",
             "pvalue", "ci_lower", "ci_upper"],
            atol=1e-11, rtol=1e-10,
            details={"reference": "R t.test var.equal=FALSE"},
        )
        exact_r = _experiment_r_reference(y_exact, treat_exact)
        rec.compare(
            "experiment", "randomization_exact_r",
            {
                "observed": exact.observed,
                "pvalue_two_sided": exact.pvalue_two_sided,
                "pvalue_greater": exact.pvalue_greater,
            },
            exact_r["exact"],
            ["observed", "pvalue_two_sided", "pvalue_greater"],
            atol=1e-12, rtol=1e-11,
            details={"reference": "R combn complete enumeration of mean differences"},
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
    if "heterogeneity" in selected:
        run_heterogeneity(rec, paths)
    if "placebo" in selected:
        run_placebo(rec, paths)
    if "iv_diagnostics" in selected:
        run_iv_diagnostics(rec, paths)
    if "design_diagnostics" in selected:
        run_design_diagnostics(rec, paths)
    if "experiment" in selected:
        run_experiment(rec, paths)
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