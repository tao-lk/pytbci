import ast
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
import dutil
from dutil import SRC, DST, text, write

def read_src(rel):
    return open(os.path.join(SRC, rel), encoding="utf-8").read()

def drop_top(code, names):
    tree = ast.parse(code)
    lines = code.splitlines()
    keep = [True] * len(lines)
    for node in tree.body:
        nm = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nm = node.name
        if nm in names:
            start = node.lineno
            if getattr(node, "decorator_list", None):
                start = min(d.lineno for d in node.decorator_list)
            for i in range(start - 1, node.end_lineno):
                keep[i] = False
    return "\n".join(ln for ln, k in zip(lines, keep) if k)

# ---------------------------------------------------------------- inspect
base = read_src("inspect.py")
base = drop_top(base, {"group_prevalence_ci", "topic_crosstab"})
base = base.replace("from ._topica import", "from ._tbci import")
base = base.replace("from . import LDA", "from ..measure.blind import LDA")

mig_stm = text("stm.py", ["TopicEffect", "EffectList", "_coerce_design"])
mig_stm = mig_stm.replace("topica.design", "tbci.design")
mig_eval = text("evaluate.py", [
    "ResidualCheck", "_gammq", "_chisq_sf", "check_residuals",
    "AlignmentResult", "_align_topics_by_documents", "align_topics",
    "topic_stability",
])
mig_ana = text("analysis.py", [
    "_LABELS", "_doc_topic", "_has_labels", "set_topic_labels", "topic_labels",
    "representative_docs", "_top_words", "topics_over_time",
])
mig_ana = mig_ana.replace("_diagnostics.find_thoughts", "find_thoughts")
inspect_src = base.rstrip() + "\n\n\n" + mig_stm + "\n\n\n" + mig_eval + "\n\n\n" + mig_ana + "\n"
inspect_src = inspect_src.replace("from ._topica import", "from ._tbci import")
write("shared/inspect.py", inspect_src)

# ---------------------------------------------------------------- coherence
coh = read_src("coherence.py")
cov_lines = coh.splitlines()
cut = None
tree = ast.parse(coh)
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name == "_resolve_llm_call":
        cut = node.lineno
        break
assert cut is not None
coh = "\n".join(cov_lines[: cut - 1]).rstrip() + "\n"
coh = coh.replace("from ._topica import", "from ._tbci import")
coh = coh.replace("from .analysis import _top_words", "from .inspect import _top_words")
assert "from .labeling" not in coh
write("shared/coherence.py", coh)

# ---------------------------------------------------------------- content
cont = read_src("content.py").replace("import topica", "import tbci as topica")
write("shared/content.py", cont)

# ---------------------------------------------------------------- stopwords
sw = read_src("stopwords.py").replace("topica", "tbci")
write("shared/stopwords.py", sw)

# ---------------------------------------------------------------- formulas
form = read_src("formulas.py")
form = form.replace("from .stm import", "from .design import")
write("shared/formulas.py", form)

# ---------------------------------------------------------------- frames
fr = read_src("frames.py")
fr = drop_top(fr, {"plot_removed"})
fr = fr.replace("from . import Corpus", "from ._tbci import Corpus, tokenize_many")
fr = fr.replace("from ._topica import tokenize_many\n", "")
fr = fr.replace("from ._topica import", "from ._tbci import")
shim = '''

class _ProgressStub:
    def __init__(self, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return None


def _progress(**kwargs):
    return _ProgressStub(**kwargs)

'''
fr = fr.replace("from .progress import progress as _progress\n", "")
fr = fr.replace("from .stopwords import stopwords as _resolve_stopwords",
                "from .stopwords import stopwords as _resolve_stopwords")
# insert shim before first def
idx = fr.index("\ndef ")
fr = fr[:idx] + shim + fr[idx:]
fr = fr.replace("from .stopwords import stopwords as _resolve_stopwords", "from .stopwords import stopwords as _resolve_stopwords")
write("shared/frames.py", fr)

# ---------------------------------------------------------------- datasets
ds = read_src("datasets/__init__.py")
strip_txt = text("threads.py", ["strip_quotes", "strip_copied_runs"])
ds = ds.replace("import topica", "import tbci as topica")
ds = ds.replace("\nfrom .. import ENGLISH_STOPWORDS, tokenize\n",
                "\nfrom ..stopwords import ENGLISH_STOPWORDS\nfrom .._tbci import tokenize\n")
ds = ds.replace("\nfrom ..threads import strip_copied_runs, strip_quotes\n", "\n")
ds = ds.rstrip() + "\n\n\n" + strip_txt + "\n"
write("shared/datasets/__init__.py", ds)

# ---------------------------------------------------------------- core
# stm.py: class STM(_STM) + transform/beta/topic_correlation_ci
stm_core = text("stm.py", [
    "transform", "beta_from_reference", "_theta_correlation",
    "topic_correlation_ci", "TopicCorrelationCI", "STM",
])
stm_header = '''"""STM, the structural topic model."""
from __future__ import annotations

import numpy as np

from .._tbci import STM as _STM
from ..shared.design import (
    align_corpus, bs, interaction, s, spline,
)
from ..shared.effects import (
    EffectList, TopicEffect, average_marginal_effects, ame,
    composition_theta, dirichlet_theta_samples, estimate_effect, model_family,
    posterior_theta_samples, predicted_prevalence, PredictedPrevalence,
    prevalence_ci, standard_errors,
)

__all__ = ["STM", "TopicCorrelationCI", "transform", "beta_from_reference",
           "topic_correlation_ci"]

'''
stm_core = stm_core.replace("from ._topica import STM as _STM  # noqa: E402", "")
stm_core = stm_core.replace("from ._topica import", "from .._tbci import")
stm_core = stm_core.replace("from .formulas import", "from ..shared.formulas import")
stm_core = stm_core.replace("from .effects import", "from ..shared.effects import")
stm_core = stm_core.replace("from .design import", "from ..shared.design import")
write("core/stm.py", stm_header + "\n" + stm_core)

# keyatm.py: helpers + visualize_keywords/time_prevalence_ci/refine_keywords
key = text("keyatm.py", [
    "_docs_and_vocab", "_corpus_counts", "visualize_keywords",
    "time_prevalence_ci", "refine_keywords",
])
key_header = '''"""KeyATM, keyword-assisted topic models."""
from __future__ import annotations

import numpy as np

from .._tbci import KeyATM
from ..shared.effects import model_family

__all__ = ["KeyATM", "visualize_keywords", "time_prevalence_ci", "refine_keywords"]

'''
key = key.replace("from ._topica import", "from .._tbci import")
write("core/keyatm.py", key_header + "\n" + key)

# sts.py
write("core/sts.py", '''"""STS, the sentiment-discourse extension of STM."""
from __future__ import annotations

from .._tbci import STS
from ..shared.effects import (
    composition_theta, posterior_theta_samples,
    sts_joint_samples, sts_sentiment_samples, sts_theta_samples,
)

__all__ = ["STS", "sts_theta_samples", "sts_sentiment_samples",
           "sts_joint_samples", "composition_theta", "posterior_theta_samples"]
''')

# ---------------------------------------------------------------- design
write("design/dmr.py", '''"""DMR, the Dirichlet-multinomial regression topic model."""
from __future__ import annotations

from .._tbci import DMR
from ..shared.design import one_hot

__all__ = ["DMR", "one_hot"]
''')

gdmr = read_src("gdmr.py")
gdmr = gdmr.replace("from ._topica import DMR, Corpus", "from .._tbci import DMR, Corpus")
gdmr = gdmr.replace("wrapper around the compiled ``topica.DMR``", "wrapper around the compiled ``tbci.DMR``")
write("design/gdmr.py", gdmr)

write("design/sage.py", '''"""SAGE, the seed-and-expand topic model."""
from __future__ import annotations

from .._tbci import SAGE

__all__ = ["SAGE"]
''')

write("design/temporal.py", '''"""Temporal topic models: DTM, DETM, and TopicsOverTime."""
from __future__ import annotations

from .._tbci import DETM, DTM, TopicsOverTime

__all__ = ["DTM", "DETM", "TopicsOverTime"]
''')

# ---------------------------------------------------------------- measure
write("measure/blind.py", '''"""Blind (unsupervised) models: LDA and CTM."""
from __future__ import annotations

from .._tbci import CTM, LDA
from ..shared.effects import estimate_effect

__all__ = ["LDA", "CTM", "estimate_effect"]
''')

write("measure/representation.py", '''"""Representation and supervised models: Scholar and SupervisedLDA."""
from __future__ import annotations

from .._tbci import Scholar, SupervisedLDA
from ..shared.effects import estimate_effect

__all__ = ["Scholar", "SupervisedLDA", "estimate_effect"]
''')

bad = dutil.compile_all()
print("compile bad:", bad[:5])