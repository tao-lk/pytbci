"""Generic rewrite of tbci tests from the source import surface to the tbci contract."""
import os
import re
from pathlib import Path

TESTS = Path(r"F:\pytbci\tests")

ROOT_OK = {
    "Corpus", "tokenize", "DEFAULT_TOKEN_REGEX", "__version__",
    "STM", "KeyATM", "STS", "DMR", "GDMR", "SAGE", "DTM", "DETM",
    "TopicsOverTime", "LDA", "CTM", "Scholar", "SupervisedLDA",
    "from_dataframe", "align", "one_hot",
}
MODULE_ALIASES = {
    "content": "tbci.shared.content",
    "datasets": "tbci.shared.datasets",
    "stm": "tbci.core.stm",
    "keyatm": "tbci.core.keyatm",
    "gdmr": "tbci.design.gdmr",
}
ATTR_MODULE = {
    "coherence": "tbci.shared.coherence",
    "coherence_ci": "tbci.shared.coherence",
    "semantic_coherence": "tbci.shared.coherence",
    "embedding_coherence": "tbci.shared.coherence",
    "topic_diversity": "tbci.shared.coherence",
    "topic_semantic_diversity": "tbci.shared.coherence",
    "inverted_rbo": "tbci.shared.coherence",
    "exclusivity": "tbci.shared.coherence",
    "word_intrusion": "tbci.shared.coherence",
    "document_intrusion": "tbci.shared.coherence",
    "topic_table": "tbci.shared.inspect",
    "topics_for_term": "tbci.shared.inspect",
    "prepare_pyldavis": "tbci.shared.inspect",
    "label_topics": "tbci.shared.inspect",
    "frex": "tbci.shared.inspect",
    "find_thoughts": "tbci.shared.inspect",
    "relevance": "tbci.shared.inspect",
    "mmr": "tbci.shared.inspect",
    "topics_over_time": "tbci.shared.inspect",
    "topic_stability": "tbci.shared.inspect",
    "align_topics": "tbci.shared.inspect",
    "check_residuals": "tbci.shared.inspect",
    "estimate_effect": "tbci.shared.effects",
    "standard_errors": "tbci.shared.effects",
    "posterior_theta_samples": "tbci.shared.effects",
    "dirichlet_theta_samples": "tbci.shared.effects",
    "composition_theta": "tbci.shared.effects",
    "predicted_prevalence": "tbci.shared.effects",
    "prevalence_ci": "tbci.shared.effects",
    "by_strata": "tbci.shared.effects",
    "top_topics": "tbci.shared.effects",
    "model_family": "tbci.shared.effects",
    "average_marginal_effects": "tbci.shared.effects",
    "ame": "tbci.shared.effects",
    "permutation_test": "tbci.shared.effects",
    "EffectList": "tbci.shared.effects",
    "PredictedPrevalence": "tbci.shared.effects",
    "TopicEffect": "tbci.shared.effects",
    "_pooled_coefficients": "tbci.shared.effects",
    "sts_theta_samples": "tbci.shared.effects",
    "sts_sentiment_samples": "tbci.shared.effects",
    "sts_joint_samples": "tbci.shared.effects",
    "design_matrix": "tbci.shared.design",
    "design_matrix_predict": "tbci.shared.design",
    "spline": "tbci.shared.design",
    "bs": "tbci.shared.design",
    "s": "tbci.shared.design",
    "interaction": "tbci.shared.design",
    "align_corpus": "tbci.shared.design",
    "one_hot": "tbci",
    "align": "tbci",
    "from_dataframe": "tbci",
    "stopwords": "tbci.shared.stopwords",
    "ENGLISH_STOPWORDS": "tbci.shared.stopwords",
    "SENTIMENT_STOPWORDS": "tbci.shared.stopwords",
    "stopword_languages": "tbci.shared.stopwords",
    "prep_documents": "tbci.shared.frames",
    "time_prevalence_ci": "tbci.core.keyatm",
    "visualize_keywords": "tbci.core.keyatm",
    "refine_keywords": "tbci.core.keyatm",
    "design": "tbci.shared.design",
    "_topica": "tbci._tbci",
    "effects": "tbci.shared.effects",
    "formulas": "tbci.shared.formulas",
    "results": "tbci.shared.results",
    "viz": "tbci.viz",
}


def rewrite_from_import(line):
    m = re.match(r"^(\s*)from topica import (.+?)(\s*#.*)?$", line)
    if not m:
        return None
    indent, names_raw, comment = m.group(1), m.group(2), m.group(3) or ""
    names = [n.strip() for n in names_raw.split(",") if n.strip()]
    root, others = [], []
    for n in names:
        if n in ROOT_OK:
            root.append(n)
        elif n in MODULE_ALIASES:
            others.append(("module", n, MODULE_ALIASES[n]))
        elif n in ATTR_MODULE:
            others.append(("sym", n, ATTR_MODULE[n]))
        else:
            raise SystemExit(f"unmapped import name {n!r} in {line!r}")
    out = []
    if root:
        out.append(f"{indent}from tbci import {', '.join(root)}{comment}")
    for kind, n, mod in others:
        if kind == "module":
            out.append(f"{indent}from {mod.rsplit('.', 1)[0]} import {n}{comment}")
        else:
            out.append(f"{indent}from {mod} import {n}{comment}")
    return "\n".join(out)


def rewrite_file(path):
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    out = []
    for line in lines:
        if re.match(r"^\s*from topica ", line):
            out.append(rewrite_from_import(line))
            continue
        if re.match(r"^\s*from topica\.(.+?) import ", line):
            m = re.match(r"^(\s*)from topica\.(.+?) import (.+)$", line)
            indent, mod, names = m.group(1), m.group(2), m.group(3)
            base = {
                "stm": "tbci.core.stm",
                "gdmr": "tbci.design.gdmr",
                "coherence": "tbci.shared.coherence",
                "analysis": "tbci.shared.inspect",
                "formulas": "tbci.shared.formulas",
                "_results": "tbci.shared.results",
                "effects": "tbci.shared.effects",
                "inspect": "tbci.shared.inspect",
                "content": "tbci.shared.content",
                "datasets": "tbci.shared.datasets",
                "results": "tbci.shared.results",
            }.get(mod)
            if base is None:
                raise SystemExit(f"unmapped module in {line!r}")
            if mod == "stm":
                # split names between core.stm and shared.helpers
                name_list = [n.strip() for n in names.split(",") if n.strip()]
                eff = [n for n in name_list if n in {"estimate_effect", "predicted_prevalence",
                                                     "posterior_theta_samples", "_pooled_coefficients",
                                                     "standard_errors", "by_strata"}]
                des = [n for n in name_list if n in {"spline", "bs", "s", "interaction", "align_corpus",
                                                     "design_matrix", "design_matrix_predict"}]
                core = [n for n in name_list if n not in eff and n not in des]
                parts = []
                if core:
                    parts.append(f"{indent}from tbci.core.stm import {', '.join(core)}")
                if eff:
                    parts.append(f"{indent}from tbci.shared.effects import {', '.join(eff)}")
                if des:
                    parts.append(f"{indent}from tbci.shared.design import {', '.join(des)}")
                out.append("\n".join(parts))
                continue
            out.append(f"{indent}from {base} import {names}")
            continue
        # import topica._topica as ext
        line = re.sub(r"\bimport topica\._topica as (\w+)", r"import tbci._tbci as \1", line)
        line = re.sub(r"\bimport topica\.viz as (\w+)", r"import tbci.viz as \1", line)
        # topica.<nested module>.
        line = line.replace("topica._topica.", "tbci._tbci.")
        line = line.replace("topica.design.", "tbci.shared.design.")
        line = line.replace("topica.stm.", "tbci.core.stm.")
        line = line.replace("topica.content.", "tbci.shared.content.")
        line = line.replace("topica.datasets.", "tbci.shared.datasets.")
        line = line.replace("topica.viz", "tbci.viz")
        # topica.<attr> -> module path
        def repl(m):
            attr = m.group(1)
            if attr in ROOT_OK or attr == "data":
                return "tbci." + attr
            if attr in ATTR_MODULE:
                return ATTR_MODULE[attr] + "." + attr
            return "tbci." + attr
        line = re.sub(r"\btopica\.([A-Za-z_][A-Za-z0-9_]*)", repl, line)
        line = line.replace("import topica\n", "import tbci\n")
        line = re.sub(r"\bimport topica\b", "import tbci", line)
        line = line.replace("topica", "tbci")
        out.append(line)
    path.write_text("\n".join(out) + ("\n" if src.endswith("\n") else ""), encoding="utf-8", newline="\n")


SKIP = {
    "test_effective_determinism.py", "test_effects_promotion.py", "test_content.py",
    "test_datasets.py", "test_results_to_frame.py", "test_stm.py", "test_sts.py",
    "test_keep_eta_cov_sts.py", "test_topics_over_time.py",
    "test_stm_gold.py", "test_ctm_gold.py", "test_lda_gold.py", "test_dmr_gold.py",
    "test_gdmr_gold.py", "test_sage_gold.py", "test_dtm_gold.py", "test_detm_gold.py",
    "test_keyatm_gold.py", "test_sts_gold.py", "test_sts_cran_gold.py",
    "test_supervisedlda_gold.py",
}
for p in sorted(TESTS.glob("test_*.py")):
    if p.name in SKIP:
        continue
    rewrite_file(p)
print("rewritten", len(list(TESTS.glob("test_*.py"))))