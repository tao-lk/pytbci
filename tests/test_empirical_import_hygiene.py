"""Import hygiene for the optional empirical subpackage."""

from __future__ import annotations

import subprocess
import sys


FORBIDDEN = (
    "pandas", "formulaic", "matplotlib", "plotly", "scipy",
    "statsmodels", "linearmodels", "sklearn", "pyLDAvis", "tbci.viz",
)


def test_import_empirical_is_numpy_only():
    code = (
        "import sys\n"
        f"FORBIDDEN = {FORBIDDEN!r}\n"
        "import tbci.empirical as emp\n"
        "bad = []\n"
        "for name in list(sys.modules):\n"
        "    for prefix in FORBIDDEN:\n"
        "        if name == prefix or name.startswith(prefix + '.'):\n"
        "            bad.append(name)\n"
        "            break\n"
        "assert not bad, sorted(bad)\n"
        "assert 'OLS' in emp.__all__ and 'IV2SLS' in emp.__all__\nassert 'DoubleMLPLR' in emp.__all__ and 'DRLearner' in emp.__all__\n"
        "print('EMPIRICAL_HYGIENE_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == "EMPIRICAL_HYGIENE_OK"