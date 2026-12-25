"""Shared artifact and reporting helpers for the example checks."""

from __future__ import annotations

import json
from pathlib import Path

from _demo_data import ROOT


def artifact_label(path):
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def save_png(panel, path):
    import matplotlib.pyplot as plt

    fig = panel.to_png(str(path))
    plt.close(fig)
    return str(path)


def save_html(panel, path):
    import matplotlib.pyplot as plt

    fig = panel.to_html(str(path))
    close = getattr(fig, "close", None)
    if close is not None:
        close()
    plt.close("all")
    return str(path)


def holdout_split(docs):
    n = len(docs)
    holdout = max(4, n // 5)
    if n - holdout < 8:
        holdout = max(1, n // 4)
    return docs[:-holdout], docs[-holdout:]


def summarize(checks):
    return {
        "total": len(checks),
        "passed": sum(1 for check in checks if check["status"] == "pass"),
        "failed": sum(1 for check in checks if check["status"] == "fail"),
    }


def print_failures(group, checks):
    for check in checks:
        if check["status"] == "fail":
            print("FAIL [%s] %s: %s" % (group, check["name"], check.get("error")))


def write_json(path, payload):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("wrote report to %s" % out_path)