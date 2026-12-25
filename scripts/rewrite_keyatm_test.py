from pathlib import Path

p = Path(r"F:\pytbci\tests\test_keyatm_gold.py")
s = p.read_text(encoding="utf-8")
s = s.replace("import harness  # noqa: E402\nimport keyatm_gold  # noqa: E402\n",
              "import run_all  # noqa: E402\n"
              "import numpy as np\n\n\n"
              "def _corr(a, b):\n"
              "    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()\n"
              "    if a.std() == 0 or b.std() == 0:\n"
              "        return float('nan')\n"
              "    return float(np.corrcoef(a, b)[0, 1])\n")
s = s.replace("harness.", "run_all.")
s = s.replace('keyatm_gold.run(verbose=False)', 'run_all.run_case("keyatm")')
s = s.replace("keyatm_gold._corr", "_corr")
s = s.replace("keyatm_gold.base_live._best_alignment_cosine",
              "run_all._best_alignment_cosine")
s = s.replace("topica", "tbci")
p.write_text(s, encoding="utf-8")
print("keyatm ok")