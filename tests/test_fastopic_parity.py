"""FASTopic parity artifact and live comparison tests."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import tbci  # noqa: E402

PARITY_JSON = ROOT / "parity" / "fastopic_parity.json"
PARITY_SCRIPT = ROOT / "parity" / "fastopic_parity.py"
OFFICIAL_ROOT = Path(r"F:\后续纳入研究\FASTopic-master")


def test_fastopic_parity_artifact_covers_absorption_epochs():
    data = json.loads(PARITY_JSON.read_text(encoding="utf-8"))
    assert data["all_within_tolerance"] is True
    tol = float(data["tolerance"])
    assert tol <= 2e-3
    epochs = [row["epochs"] for row in data["rows"]]
    assert {1, 3, 8, 25, 60}.issubset(set(epochs))
    for row in data["rows"]:
        for key in (
            "beta_max_abs_diff",
            "theta_max_abs_diff",
            "topic_embeddings_max_abs_diff",
            "word_embeddings_max_abs_diff",
        ):
            assert row[key] <= tol, (row["epochs"], key, row[key])
        assert row["row_sum_beta_error"] <= 1e-9
        assert row["row_sum_theta_error"] <= 1e-9


@pytest.mark.skipif(not OFFICIAL_ROOT.exists(), reason="official FASTopic checkout absent")
def test_fastopic_parity_script_runs_live(tmp_path):
    out = tmp_path / "parity.json"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(PARITY_SCRIPT), "--epochs", "1,3", "--out", str(out)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["all_within_tolerance"] is True
    assert [row["epochs"] for row in data["rows"]] == [1, 3]
    assert data["tbci_version"] == tbci.__version__