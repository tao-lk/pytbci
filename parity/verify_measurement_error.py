"""Verify measurement-error implementations against external references and time them.

Run from any directory:
    python parity/verify_measurement_error.py

References:
- R mecor for regression calibration and attenuation correction
- R ivreg plus sandwich for measurement-error instrumental variables
- R psych for repeated-measure reliability
- R mice for Rubin pooling
- StatsPAI for prediction-powered mean and OLS debiasing
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from tbci.empirical import (  # noqa: E402
    OLS,
    attenuation_correct,
    measurement_error_iv,
    measurement_error_sensitivity,
    multiple_imputation,
    pool_rubin,
    regression_calibration,
    reliability_ratio,
    validation_debias_mean,
    validation_debias_ols,
)

STATSPAI_DEFAULT = Path(r"E:\stata实证分析\python实证分析算法包StatsPAI-main\src")


def _load_named_csv(path):
    return np.genfromtxt(path, delimiter=",", names=True, dtype=np.float64)


def _load_ppi(path, n_labeled=90):
    xs, ys, fs = [], [], []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
            fs.append(float(row["yhat"]))
    x = np.asarray(xs)
    y = np.asarray(ys)
    f = np.asarray(fs)
    return x[:n_labeled], y[:n_labeled], f[:n_labeled], x[n_labeled:], f[n_labeled:]


def _check(rows, label, actual, expected, atol, rtol):
    actual_arr = np.asarray(actual, dtype=np.float64).reshape(-1)
    expected_arr = np.asarray(expected, dtype=np.float64).reshape(-1)
    if actual_arr.shape != expected_arr.shape:
        raise ValueError("shape mismatch for %s: %r vs %r" % (
            label, actual_arr.shape, expected_arr.shape
        ))
    diff = float(np.max(np.abs(actual_arr - expected_arr))) if actual_arr.size else 0.0
    scale = float(np.max(np.abs(expected_arr))) if expected_arr.size else 0.0
    allowed = atol + rtol * scale
    passed = bool(np.all(np.abs(actual_arr - expected_arr) <= allowed))
    rows.append({
        "check": label,
        "max_abs_diff": diff,
        "atol": atol,
        "rtol": rtol,
        "allowed": allowed,
        "passed": passed,
    })
    return passed


def _median_ms(func, reps):
    for _ in range(min(3, reps)):
        func()
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        func()
        samples.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(samples))


def _import_statspai():
    candidates = [os.environ.get("STATSPAI_SRC"), str(STATSPAI_DEFAULT)]
    for candidate in candidates:
        if candidate and Path(candidate).exists() and candidate not in sys.path:
            sys.path.insert(0, candidate)
    try:
        import statspai
        return statspai
    except Exception:
        return None


def run_parity_checks():
    fixture = _load_named_csv(ROOT / "parity" / "data" / "measurement_error_fixture.csv")
    ref = json.loads(
        (ROOT / "parity" / "measurement_error_reference.json").read_text(encoding="utf-8")
    )
    ppi_ref = json.loads(
        (ROOT / "parity" / "measurement_error_statspai_reference.json").read_text(
            encoding="utf-8"
        )
    )
    checks = []
    y = fixture["y"]
    w = fixture["w"]
    w2 = fixture["w2"]
    x = np.column_stack([fixture["x1"], fixture["x2"]])
    t = fixture["t"]
    valid = np.isfinite(t)
    n = y.shape[0]
    p = x.shape[1]
    k = p + 2

    rc_int = regression_calibration(y, w, x, true_exposure=t)
    rc_ext = regression_calibration(
        y, w, x,
        validation_proxy=w[valid],
        validation_true=t[valid],
        validation_covariates=x[valid],
    )
    ref_int = ref["regression_calibration"]["internal"]
    ref_ext = ref["regression_calibration"]["external"]
    _check(checks, "回归校准内部验证系数 mecor", rc_int.params,
           list(ref_int["coef"].values()), 1e-10, 1e-10)
    _check(checks, "回归校准内部验证标准误 mecor", rc_int.std_errors,
           list(ref_int["se"].values()), 3e-5, 1e-4)
    _check(checks, "回归校准未校正系数 lm", rc_int.uncorrected["params"],
           list(ref_int["uncorrected_coef"].values()), 1e-10, 1e-10)
    _check(checks, "回归校准未校正标准误 lm", rc_int.uncorrected["std_errors"],
           list(ref_int["uncorrected_se"].values()), 1e-10, 1e-10)
    _check(checks, "回归校准外部验证系数 mecor", rc_ext.params,
           list(ref_ext["coef"].values()), 1e-10, 1e-10)
    _check(checks, "回归校准外部验证标准误 mecor", rc_ext.std_errors,
           list(ref_ext["se"].values()), 3e-5, 1e-4)
    _check(checks, "回归校准斜率 mecor", rc_ext.calibration["params"],
           list(ref_ext["calibration_coef"].values()), 1e-12, 1e-12)

    rc_simple = regression_calibration(y, w, true_exposure=t)
    ref_simple = ref["regression_calibration"]["simple"]
    _check(checks, "无协变量回归校准系数 mecor", rc_simple.params,
           list(ref_simple["corrected_coef"].values()), 1e-10, 1e-10)
    _check(checks, "无协变量回归校准标准误 mecor", rc_simple.std_errors,
           list(ref_simple["corrected_se"].values()), 3e-5, 1e-4)
    _check(checks, "校准回归系数 lm", rc_simple.calibration["params"],
           list(ref_simple["calibration_coef"].values()), 1e-12, 1e-12)
    _check(checks, "校准回归标准误 lm", rc_simple.calibration["std_errors"],
           list(ref_simple["calibration_se"].values()), 1e-12, 1e-12)

    lam = float(rc_simple.calibration["params"][1])
    naive_b = float(rc_simple.uncorrected["params"][1])
    naive_se = float(rc_simple.uncorrected["std_errors"][1])
    cal_se = float(rc_simple.calibration["std_errors"][1])
    att = attenuation_correct(
        np.array([naive_b]), lam, se=np.array([naive_se]),
        reliability_se=np.array([cal_se]), names=["x"]
    )
    _check(checks, "经典衰减校正系数 mecor", att.params,
           [ref_simple["corrected_coef"]["t"]], 1e-10, 1e-10)
    _check(checks, "经典衰减校正标准误 mecor", att.std_errors,
           [ref_simple["corrected_se"]["t"]], 3e-5, 1e-4)

    iv_robust = measurement_error_iv(y, w, w2, x, cov_type="robust")
    ref_iv = ref["measurement_error_iv"]
    order = [0, 1 + p] + list(range(1, 1 + p))
    _check(checks, "测量误差IV系数 ivreg", iv_robust.params[order],
           list(ref_iv["coef"].values()), 1e-10, 1e-10)
    _check(checks, "测量误差IV稳健标准误 ivreg HC0", iv_robust.std_errors[order],
           list(ref_iv["se_hc0"].values()), 1e-10, 1e-10)

    reps = np.column_stack([fixture["rep1"], fixture["rep2"], fixture["rep3"],
                            fixture["rep4"]])
    rel = reliability_ratio(reps)
    icc_ref = ref["reliability"]["icc"]
    _check(checks, "重复测量信度单次 ICC1 psych",
           [rel.reliability_single],
           [icc_ref["Single_raters_absolute"]["ICC"]], 1e-12, 1e-12)
    _check(checks, "重复测量信度均值 ICC1k psych",
           [rel.reliability_average],
           [icc_ref["Average_raters_absolute"]["ICC"]], 1e-12, 1e-12)

    q = np.array([1.0, 1.1, 0.95, 1.05, 0.98])
    u = np.array([0.04, 0.045, 0.038, 0.042, 0.041])
    pooled_finite = pool_rubin(q, variances=u, complete_df=98, names=["q"])
    pooled_unlimited = pool_rubin(q, variances=u, names=["q"])
    for label, pooled, ref_key in (
        ("Rubin合并有限自由度", pooled_finite, "finite_df"),
        ("Rubin合并无限自由度", pooled_unlimited, "unlimited_df"),
    ):
        ref_pool = ref["rubin"][ref_key]
        _check(checks, label + "均值 qbar mice", pooled.params, [ref_pool["qbar"]], 1e-12, 1e-12)
        _check(checks, label + "组内方差 ubar mice", pooled.within_var,
               [ref_pool["ubar"]], 1e-12, 1e-12)
        _check(checks, label + "组间方差 b mice", pooled.between_var,
               [ref_pool["b"]], 1e-12, 1e-12)
        _check(checks, label + "总方差 t mice", pooled.total_var,
               [ref_pool["t"]], 1e-12, 1e-12)
        _check(checks, label + "自由度 df mice", pooled.df, [ref_pool["df"]], 1e-10, 1e-10)
        _check(checks, label + "相对方差增量 r mice", pooled.relative_increase,
               [ref_pool["r"]], 1e-12, 1e-12)
        _check(checks, label + "缺失信息比例 fmi mice", pooled.fraction_missing,
               [ref_pool["fmi"]], 1e-12, 1e-12)

    x_lab, y_lab, f_lab, x_unl, f_unl = _load_ppi(
        ROOT / "parity" / "data" / "measurement_error_ppi_fixture.csv", 90
    )
    for tune in (True, False):
        key = "tuned" if tune else "fixed"
        mean_res = validation_debias_mean(
            y_lab, f_lab, f_unl, tune=tune
        )
        _check(checks, "验证集均值纠偏 %s StatsPAI" % key,
               mean_res.params, [ppi_ref["ppi_mean"][key]["estimate"]], 1e-12, 1e-12)
        _check(checks, "验证集均值纠偏标准误 %s StatsPAI" % key,
               mean_res.std_errors, [ppi_ref["ppi_mean"][key]["se"]], 1e-12, 1e-12)
        _check(checks, "验证集均值纠偏置信区间 %s StatsPAI" % key,
               mean_res.conf_int(0.95), [ppi_ref["ppi_mean"][key]["ci"]], 1e-12, 1e-12)
        ols_res = validation_debias_ols(
            x_lab, y_lab, f_lab, x_unl, f_unl, tune=tune, add_intercept=True
        )
        _check(checks, "验证集OLS纠偏系数 %s StatsPAI" % key,
               ols_res.params, ppi_ref["ppi_ols"][key]["estimate"], 1e-12, 1e-12)
        _check(checks, "验证集OLS纠偏标准误 %s StatsPAI" % key,
               ols_res.std_errors, ppi_ref["ppi_ols"][key]["se"], 1e-12, 1e-12)
        _check(checks, "验证集OLS纠偏权重 %s StatsPAI" % key,
               ols_res.diagnostics["lambda"], ppi_ref["ppi_ols"][key]["lambda"], 1e-12, 1e-12)

    failed = [row for row in checks if not row["passed"]]
    if failed:
        for row in failed:
            print("FAIL", row)
        raise SystemExit("measurement error parity checks failed")
    return checks


def run_simulation_check(reps=60):
    rng = np.random.default_rng(20261231)
    n = 260
    n_val = 80
    p = 2
    beta = 1.8
    res = {
        "naive": [],
        "regression_calibration": [],
        "multiple_imputation": [],
        "measurement_error_iv": [],
    }
    ses = {key: [] for key in res}
    coverage = {key: 0 for key in res}
    for rep in range(reps):
        x = rng.normal(size=(n, p))
        t_true = rng.normal(loc=0.5, scale=1.0, size=n)
        w = t_true + rng.normal(scale=0.65, size=n)
        w2 = t_true + rng.normal(scale=0.55, size=n)
        y = 1.2 + beta * t_true - 0.7 * x[:, 0] + 0.45 * x[:, 1] + rng.normal(scale=0.9, size=n)
        t_obs = t_true.copy()
        t_obs[n_val:] = np.nan

        naive = OLS(y, np.column_stack([np.ones(n), w, x]),
                    add_constant=False, missing="raise").fit(
            cov_type="nonrobust", use_t=True
        )
        naive_ci = naive.conf_int(0.95)[1]
        res["naive"].append(naive.params[1])
        ses["naive"].append(naive.std_errors[1])
        if naive_ci[0] <= beta <= naive_ci[1]:
            coverage["naive"] += 1

        rc = regression_calibration(y, w, x, true_exposure=t_obs)
        rc_ci = rc.conf_int(0.95)[1]
        res["regression_calibration"].append(rc.params[1])
        ses["regression_calibration"].append(rc.std_errors[1])
        if rc_ci[0] <= beta <= rc_ci[1]:
            coverage["regression_calibration"] += 1

        mi = multiple_imputation(
            y, w, true_exposure=t_obs, covariates=x, m=20, random_state=rep
        )
        mi_ci = mi.conf_int(0.95)[1]
        res["multiple_imputation"].append(mi.params[1])
        ses["multiple_imputation"].append(mi.std_errors[1])
        if mi_ci[0] <= beta <= mi_ci[1]:
            coverage["multiple_imputation"] += 1

        iv = measurement_error_iv(y, w, w2, x, cov_type="robust")
        idx = iv.names.index("x")
        iv_ci = iv.conf_int(0.95)[idx]
        res["measurement_error_iv"].append(iv.params[idx])
        ses["measurement_error_iv"].append(iv.std_errors[idx])
        if iv_ci[0] <= beta <= iv_ci[1]:
            coverage["measurement_error_iv"] += 1

    rows = []
    for key in ("naive", "regression_calibration", "multiple_imputation",
                "measurement_error_iv"):
        vals = np.asarray(res[key], dtype=np.float64)
        rows.append({
            "method": key,
            "true_beta": beta,
            "mean_estimate": float(np.mean(vals)),
            "mean_se": float(np.mean(ses[key])),
            "bias": float(np.mean(vals) - beta),
            "rmse": float(np.sqrt(np.mean((vals - beta) ** 2))),
            "coverage_95": float(coverage[key] / float(reps)),
            "replications": int(reps),
        })
    return rows


def run_timings():
    fixture = _load_named_csv(ROOT / "parity" / "data" / "measurement_error_fixture.csv")
    y = fixture["y"]
    w = fixture["w"]
    w2 = fixture["w2"]
    x = np.column_stack([fixture["x1"], fixture["x2"]])
    t = fixture["t"]
    valid = np.isfinite(t)
    reps = np.column_stack([fixture["rep1"], fixture["rep2"], fixture["rep3"],
                            fixture["rep4"]])
    rc_int = regression_calibration(y, w, x, true_exposure=t)
    simple = regression_calibration(y, w, true_exposure=t)
    lam = float(simple.calibration["params"][1])
    naive_b = float(simple.uncorrected["params"][1])
    naive_se = float(simple.uncorrected["std_errors"][1])
    cal_se = float(simple.calibration["std_errors"][1])
    q = np.array([1.0, 1.1, 0.95, 1.05, 0.98])
    u = np.array([0.04, 0.045, 0.038, 0.042, 0.041])
    x_lab, y_lab, f_lab, x_unl, f_unl = _load_ppi(
        ROOT / "parity" / "data" / "measurement_error_ppi_fixture.csv", 90
    )
    r_timings = {}
    timing_path = ROOT / "parity" / "measurement_error_r_timings.json"
    if timing_path.exists():
        r_timings = json.loads(timing_path.read_text(encoding="utf-8"))
    statspai = _import_statspai()

    rows = []
    rows.append({
        "entry": "reliability_ratio",
        "reference": "R psych ICC",
        "tbci_ms": _median_ms(lambda: reliability_ratio(reps), 100),
        "reference_ms": r_timings.get("reliability_psych_icc_ms"),
    })
    rows.append({
        "entry": "regression_calibration internal",
        "reference": "R mecor standard",
        "tbci_ms": _median_ms(lambda: regression_calibration(y, w, x, true_exposure=t), 50),
        "reference_ms": r_timings.get("regression_calibration_internal_mecor_ms"),
    })
    rows.append({
        "entry": "regression_calibration external",
        "reference": "R mecor MeasErrorExt",
        "tbci_ms": _median_ms(
            lambda: regression_calibration(
                y, w, x,
                validation_proxy=w[valid],
                validation_true=t[valid],
                validation_covariates=x[valid],
            ), 50
        ),
        "reference_ms": r_timings.get("regression_calibration_external_mecor_ms"),
    })
    rows.append({
        "entry": "attenuation_correct",
        "reference": "R mecor simple regression",
        "tbci_ms": _median_ms(
            lambda: attenuation_correct(
                np.array([naive_b]), lam, se=np.array([naive_se]),
                reliability_se=np.array([cal_se]), names=["x"]
            ), 200
        ),
        "reference_ms": r_timings.get("attenuation_simple_mecor_ms"),
    })
    rows.append({
        "entry": "measurement_error_iv",
        "reference": "R ivreg HC0",
        "tbci_ms": _median_ms(lambda: measurement_error_iv(y, w, w2, x), 50),
        "reference_ms": r_timings.get("measurement_error_iv_ivreg_ms"),
    })
    rows.append({
        "entry": "pool_rubin",
        "reference": "R mice pool.scalar",
        "tbci_ms": _median_ms(
            lambda: pool_rubin(q, variances=u, complete_df=98, names=["q"]), 500
        ),
        "reference_ms": r_timings.get("pool_rubin_mice_ms"),
    })
    rows.append({
        "entry": "multiple_imputation m=20",
        "reference": "R mice pool.scalar 池化部分",
        "tbci_ms": _median_ms(
            lambda: multiple_imputation(
                y, w, true_exposure=t, covariates=x, m=20, random_state=7
            ), 10
        ),
        "reference_ms": r_timings.get("pool_rubin_mice_ms"),
    })
    rows.append({
        "entry": "validation_debias_mean",
        "reference": "StatsPAI ppi_mean",
        "tbci_ms": _median_ms(
            lambda: validation_debias_mean(y_lab, f_lab, f_unl, tune=True), 200
        ),
        "reference_ms": None,
    })
    rows.append({
        "entry": "validation_debias_ols",
        "reference": "StatsPAI ppi_ols",
        "tbci_ms": _median_ms(
            lambda: validation_debias_ols(
                x_lab, y_lab, f_lab, x_unl, f_unl, tune=True, add_intercept=True
            ), 200
        ),
        "reference_ms": None,
    })
    if statspai is not None:
        rows[-2]["reference_ms"] = _median_ms(
            lambda: statspai.ppi_mean(
                y=y_lab, yhat=f_lab, yhat_unlabeled=f_unl, tune=True
            ), 100
        )
        rows[-1]["reference_ms"] = _median_ms(
            lambda: statspai.ppi_ols(
                X=x_lab.reshape(-1, 1), y=y_lab, yhat=f_lab,
                X_unlabeled=x_unl.reshape(-1, 1), yhat_unlabeled=f_unl,
                tune=True, add_intercept=True,
            ), 100
        )
    for row in rows:
        ref_ms = row["reference_ms"]
        if ref_ms is not None and ref_ms > 0:
            row["reference_over_tbci"] = float(ref_ms / row["tbci_ms"])
        else:
            row["reference_over_tbci"] = None
    return rows


def main():
    checks = run_parity_checks()
    simulation = run_simulation_check(reps=60)
    timings = run_timings()
    report = {
        "parity_checks": checks,
        "simulation_checks": simulation,
        "timings": timings,
        "tolerances": {
            "coefficients": "1e-10 absolute and relative against R and StatsPAI",
            "mecor_standard_errors": "3e-5 absolute and 1e-4 relative; mecor uses numerical simple finite-difference Jacobian while tbci uses analytic delta method",
            "rubin": "1e-10 absolute for degrees of freedom and 1e-12 for variance components",
        },
    }
    report_path = ROOT / "parity" / "measurement_error_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Measurement-error parity checks: %d passed" % len(checks))
    print("Simulation truth recovery and 95% interval coverage:")
    for row in simulation:
        print(
            "  %-24s bias=%+.4f rmse=%.4f coverage=%.2f"
            % (row["method"], row["bias"], row["rmse"], row["coverage_95"])
        )
    print("Speed comparison:")
    for row in timings:
        ref_ms = row["reference_ms"]
        ratio = row["reference_over_tbci"]
        ref_text = "n/a" if ref_ms is None else "%.4f ms" % ref_ms
        ratio_text = "n/a" if ratio is None else "%.1fx" % ratio
        print(
            "  %-34s tbci=%.4f ms ref=%s ratio=%s"
            % (row["entry"], row["tbci_ms"], ref_text, ratio_text)
        )
    print("Wrote", report_path)


if __name__ == "__main__":
    main()