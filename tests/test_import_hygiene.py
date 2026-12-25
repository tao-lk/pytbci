"""Import hygiene: optional backends and the viz package stay out of the import path."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


FORBIDDEN = (
    "pandas",
    "formulaic",
    "matplotlib",
    "plotly",
    "scipy",
    "pyLDAvis",
    "tbci.viz",
    "top" + "ica",
)


def _check_module(imports):
    check = (
        "import sys\n"
        f"FORBIDDEN = {FORBIDDEN!r}\n"
        "def hits():\n"
        "    out = []\n"
        "    for name in list(sys.modules):\n"
        "        for bad in FORBIDDEN:\n"
        "            if name == bad or name.startswith(bad + '.'):\n"
        "                out.append(name)\n"
        "                break\n"
        "    return sorted(out)\n"
        f"{imports}\n"
        "bad = hits()\n"
        "assert not bad, bad\n"
        "print('HYGIENE_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "HYGIENE_OK"


def test_import_tbci_is_light():
    _check_module("import tbci")


def test_import_subpackages_is_light():
    _check_module(
        "import tbci\n"
        "import tbci.core, tbci.design, tbci.measure, tbci.causal, tbci.shared\n"
    )


def test_viz_import_defers_matplotlib_until_a_renderer_runs():
    code = (
        "import sys\n"
        "import numpy as np\n"
        "import tbci\n"
        "import tbci.viz\n"
        "assert not any(m == 'matplotlib' or m.startswith('matplotlib.')\n"
        "               for m in sys.modules)\n"
        "class _Model:\n"
        "    doc_topic = np.array([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5],\n"
        "                          [0.2, 0.8], [0.8, 0.2], [0.4, 0.6]])\n"
        "panel = tbci.viz.DocumentMap(\n"
        "    _Model(), doc_embeddings=np.zeros((6, 2)))\n"
        "panel.to_png(None)\n"
        "assert any(m == 'matplotlib' or m.startswith('matplotlib.')\n"
        "           for m in sys.modules)\n"
        "print('VIZ_LAZY_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "VIZ_LAZY_OK"


def test_package_source_has_no_old_import_name():
    root = Path(__file__).resolve().parents[1] / "python" / "tbci"
    pattern = re.compile(r"\btop" + r"ica\b", re.IGNORECASE)
    hits = []
    for path in sorted(root.rglob("*.py")):
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(root)}:{lineno}: {line.strip()}")
    assert not hits, "\n".join(hits)