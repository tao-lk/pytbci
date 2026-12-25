import sys
sys.path.insert(0, r"F:\pytbci\scripts")
from dutil import text, write, SRC
import os, re

# ---------------- shared/results.py ----------------
header = '''"""Result containers shared across the tbci diagnostic helper families."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

'''
results = header + text("_results.py", ["FrameDict", "KeywordDiagnostics", "TimePrevalenceCI"]) + "\n\n\n" + text("keyatm.py", ["StrataPrevalence"]) + "\n"
write(r"shared\results.py", results)

# ---------------- shared/design.py ----------------
design_header = '''"""Design-matrix helpers: categorical encoding and spline bases."""

from __future__ import annotations

import numpy as np

'''
design_src = open(os.path.join(SRC, "design.py"), encoding="utf-8").read()
# take one_hot plus private helpers if present; design.py only defines one_hot
design_body = text("design.py", ["one_hot"])
design_tail = '''

def _coerce_column(values):
    """Coerce a 1-D covariate column to a numpy array."""
    return np.asarray(values)


def _is_numeric(values):
    try:
        np.asarray(values, dtype=np.float64)
        return True
    except (TypeError, ValueError):
        return False


def _categories(values):
    return sorted(set(values), key=lambda v: str(v))


def _encode(values, levels):
    return np.array([[1.0 if v == lv else 0.0 for lv in levels] for v in values], dtype=np.float64)


def _ordered_levels(values):
    return _categories(values)
'''
design_body2 = text("stm.py", ["spline", "_bspline_order_bases", "_bspline_derivs", "_shove_boundary_knots", "_bs_knots", "bs", "s", "interaction", "align_corpus"])
design = design_header + design_body + design_tail + "\n\n" + design_body2 + '''

from .formulas import design_matrix, design_matrix_predict

__all__ = ["one_hot", "spline", "bs", "s", "interaction", "align_corpus", "design_matrix", "design_matrix_predict"]
'''
write(r"shared\design.py", design)

# ---------------- shared/effects.py ----------------
eff_header = '''"""Prevalence analysis and uncertainty propagation over document-topic proportions."""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass

import numpy as np

from .inspect import TopicEffect, EffectList, _coerce_design

__all__ = [
    "estimate_effect", "EffectList", "TopicEffect", "average_marginal_effects", "ame",
    "MarginalEffect", "AverageMarginalEffects", "predicted_prevalence", "PredictedPrevalence",
    "PredictedPrevalenceList", "posterior_theta_samples", "dirichlet_theta_samples",
    "composition_theta", "standard_errors", "TopicPrevalence", "TopWordUncertainty",
    "model_family", "prevalence_ci", "permutation_test", "PermutationResult", "by_strata",
    "top_topics", "sts_theta_samples", "sts_sentiment_samples", "sts_joint_samples",
]

'''
parts = []
parts.append(text("effects.py", ["dirichlet_theta_samples"]))
parts.append(text("stm.py", ["_ols", "_link_inv", "_sandwich", "_glm_irls", "_fit_one", "_parse_random_intercept", "_golden_min", "_reml_random_intercept", "_pooled_random", "_pooled_coefficients", "estimate_effect", "MarginalEffect", "AverageMarginalEffects", "average_marginal_effects"]))
parts.append(text("stm.py", ["PredictedPrevalence", "_build_reference_rows", "PredictedPrevalenceList", "predicted_prevalence"]))

fam_block = '''def _is_model(obj):
    """A fitted tbci model (as opposed to a raw array)."""
    return hasattr(obj, "doc_topic") and not isinstance(obj, np.ndarray)


_FAMILY_OVERRIDES = {"DETM": "none", "DTM": "none", "Scholar": "none",
                     "TopicsOverTime": "none", "GDMR": "dirichlet"}


def model_family(model):
    """Which method-of-composition theta sampler suits ``model``."""
    override = _FAMILY_OVERRIDES.get(type(model).__name__)
    if override is not None:
        return override
    cls = type(model)
    if hasattr(cls, "eta_mean") and hasattr(cls, "eta_cov"):
        return "logistic_normal"
    if hasattr(cls, "alpha") and hasattr(cls, "doc_topic"):
        return "dirichlet"
    return "none"


def _hungarian(cost):
    """Minimum-cost assignment by the Hungarian algorithm."""
    cost = np.asarray(cost, dtype=float)
    n, m = cost.shape
    transpose = False
    if n > m:
        cost = cost.T
        n, m = m, n
        transpose = True
    u = np.zeros(n + 1)
    v = np.zeros(m + 1)
    p = np.zeros(m + 1, dtype=int)
    way = np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    ans = np.empty(n, dtype=int)
    for j in range(1, m + 1):
        if p[j] > 0:
            ans[p[j] - 1] = j - 1
    if transpose:
        out = np.empty(m, dtype=int)
        out[ans] = np.arange(n)
        return out
    return ans


'''
parts.append(fam_block)
parts.append(text("effects.py", ["_doc_lengths_for", "_resample_draws", "composition_theta", "prevalence_ci", "TopicPrevalence", "TopWordUncertainty", "_resolve_design", "_top_word_strings", "_match_to_reference", "_bootstrap_refits", "standard_errors", "_z_for", "_topic_names", "_prevalence_composition", "_aligned_theta", "_prevalence_bootstrap", "_reliability", "_top_words_bootstrap", "_effect_bootstrap", "PermutationResult", "_binary_covariate_effect", "_covariate_kwarg_for", "permutation_test"]))
parts.append(text("stm.py", ["_normal_ppf"]))
parts.append(text("keyatm.py", ["_theta_and_names", "top_topics", "by_strata"]))

effects = eff_header + "\n\n\n".join(parts) + "\n"
# remove internal relative imports that point at moved modules
lines_out = []
for ln in effects.splitlines():
    st = ln.strip()
    if st in ("from .stm import TopicEffect", "from .stm import _normal_ppf",
              "from .effects import composition_theta", "from .effects import composition_theta, model_family",
              "from .effects import model_family", "from .effects import prevalence_ci",
              "from . import LDA", "from .validation import _hungarian", "from .validation import LDA"):
        continue
    lines_out.append(ln)
effects = "\n".join(lines_out) + "\n"
effects = effects.replace("from .formulas import", "from .formulas import")
effects = effects.replace("from . import LDA\n", "")
effects = effects.replace("from . import LDA", "from . import LDA")
# _match_to_reference trailing import of _hungarian removed
effects = re.sub(r"\n\s*from \.validation import _hungarian\n", "\n", effects)
effects = effects.replace("from .validation import _hungarian\n", "")
# _bootstrap_refits lazy import
effects = effects.replace("from .validation import LDA", "from ..measure.blind import LDA")
# composition_theta error text
effects = effects.replace("Use method='bootstrap' for standard errors on this model.", "Pass external_draws to tbci.causal.products.extract, or use standard_errors with method='bootstrap'.")
write(r"shared\effects.py", effects)

bad = __import__("dutil").compile_all()
print("compile bad:", bad)