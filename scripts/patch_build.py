p = r"F:\pytbci\scripts\build_mod.py"
s = open(p, encoding="utf-8").read()
s = s.replace("""use crate::cvb0_ext::Cvb0ToModel;
use crate::detm;
use crate::dmr;""", """use crate::cvb0_ext::Cvb0ToModel;
use crate::dmr;""")
s = s.replace("""use crate::sage;
use crate::slda;""", """use crate::prodlda;
use crate::sage;
use crate::slda;""")
s = s.replace('''SEED_FREE = [
    "tokenize", "tokenize_many", "window_cooccurrence",''', '''SEED_FREE = [
    "dmr_legacy_alpha", "nan", "default_gaussian_prior", "default_variational",
    "default_false", "default_concentration_max", "default_slda_inference",
    "default_pseudo_doc_prior", "default_num_threads",
    "tokenize", "tokenize_many", "window_cooccurrence",''')
s = s.replace('''    body = "\\n\\n".join(texts[id2k[id(it)]] for it in kept)
    out = HEADER + body + "\\n" + FOOTER''', '''    body = "\\n\\n".join(texts[id2k[id(it)]] for it in kept)
    body = body.replace("topica_core::", "crate::")
    helpers = ""
    for hp in (r"F:\\pytbci\\scripts\\_coh_mod.rs", r"F:\\pytbci\\scripts\\_hdp_mod.rs"):
        helpers += open(hp, encoding="utf-8").read() + "\\n"
    out = HEADER + helpers + body + "\\n" + FOOTER''')
open(p, "w", encoding="utf-8").write(s)
