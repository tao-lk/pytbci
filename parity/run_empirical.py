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
import datetime
import inspect
import json
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

GROUPS = ("learners", "iv", "panel", "aipw", "dml", "meta")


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