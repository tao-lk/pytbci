from pathlib import Path
import re

T = Path(r"F:\pytbci\tests")
mapping = {
    "stm": "stm_gold", "ctm": "ctm_gold", "lda": "lda_gold", "dmr": "dmr_gold",
    "gdmr": "gdmr_gold", "sage": "sage_gold", "dtm": "dtm_gold",
    "detm": "detm_gold", "supervisedlda": "supervisedlda_gold",
    "sts": "sts_gold", "sts_cran": "sts_cran_gold",
}
for name, mod in mapping.items():
    p = T / ("test_" + name + "_gold.py")
    s = p.read_text(encoding="utf-8")
    s = re.sub(r"^import " + mod + r"(\s*#.*)?\n", "", s, flags=re.M)
    s = s.replace("import harness", "import run_all").replace("harness.", "run_all.")
    s = re.sub(re.escape(mod) + r"\.run\(verbose=False\)",
               'run_all.run_case("' + name + '")', s)
    s = s.replace(mod + ".NAME", '"' + name + '"')
    s = s.replace(mod + "._flatten_kg(gold_kg)",
                  "gold_kg.reshape(-1, gold_kg.shape[2])")
    s = s.replace("topica", "tbci")
    p.write_text(s, encoding="utf-8")
print("gold ok")