"""Generate prediction-powered inference reference values from StatsPAI.

Run from any directory:
    python parity/measurement_error_statspai_reference.py

StatsPAI is located through ``STATSPAI_SRC`` or the default local source path.
The generated JSON stores ppi_mean and ppi_ols estimates and standard errors
for tuned and untuned weights on the deterministic PPI fixture.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATSPAI_DEFAULT = Path(r"E:\stata实证分析\python实证分析算法包StatsPAI-main\src")


def _import_statspai():
    candidates = [os.environ.get("STATSPAI_SRC"), str(STATSPAI_DEFAULT)]
    for candidate in candidates:
        if candidate and Path(candidate).exists() and candidate not in sys.path:
            sys.path.insert(0, candidate)
    import statspai
    return statspai


def _load_ppi(n_labeled=90):
    path = ROOT / "parity" / "data" / "measurement_error_ppi_fixture.csv"
    x = np.empty(0)
    y = np.empty(0)
    yhat = np.empty(0)
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        xs, ys, fs = [], [], []
        for row in reader:
            xs.append(float(row["x"]))
            ys.append(float(row["y"]))
            fs.append(float(row["yhat"]))
    x = np.asarray(xs)
    y = np.asarray(ys)
    yhat = np.asarray(fs)
    return x[:n_labeled], y[:n_labeled], yhat[:n_labeled], x[n_labeled:], yhat[n_labeled:]


def main():
    statspai = _import_statspai()
    x_lab, y_lab, f_lab, x_unl, f_unl = _load_ppi(90)
    ref = {
        "metadata": {
            "statspai_version": str(getattr(statspai, "__version__", "unknown")),
            "fixture": "parity/data/measurement_error_ppi_fixture.csv",
            "n_labeled": 90,
            "n_unlabeled": 700,
        },
        "ppi_mean": {},
        "ppi_ols": {},
    }
    for tune in (True, False):
        key = "tuned" if tune else "fixed"
        mean_res = statspai.ppi_mean(
            y=y_lab, yhat=f_lab, yhat_unlabeled=f_unl, tune=tune
        )
        ref["ppi_mean"][key] = {
            "estimate": float(mean_res.estimate),
            "se": float(mean_res.se),
            "ci": [float(mean_res.ci[0]), float(mean_res.ci[1])],
            "lambda": float(mean_res.model_info["lambda"]),
        }
        ols_res = statspai.ppi_ols(
            X=x_lab.reshape(-1, 1),
            y=y_lab,
            yhat=f_lab,
            X_unlabeled=x_unl.reshape(-1, 1),
            yhat_unlabeled=f_unl,
            tune=tune,
            add_intercept=True,
        )
        detail = ols_res.detail
        ref["ppi_ols"][key] = {
            "terms": [str(v) for v in detail["term"].tolist()],
            "estimate": [float(v) for v in detail["estimate"].tolist()],
            "se": [float(v) for v in detail["se"].tolist()],
            "lambda": [float(v) for v in detail["lambda"].tolist()],
        }
    out = ROOT / "parity" / "measurement_error_statspai_reference.json"
    out.write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote", out)


if __name__ == "__main__":
    main()