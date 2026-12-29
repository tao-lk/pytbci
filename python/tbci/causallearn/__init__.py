"""Causal discovery algorithms adapted from causal-learn and LiNGAM.

The package is imported lazily so that ``import tbci.causallearn`` does not
pull in optional scientific dependencies. Heavy algorithms are loaded on first
access to their attribute.
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    "pc": ("tbci.causallearn.search.ConstraintBased.PC", "pc"),
    "pc_alg": ("tbci.causallearn.search.ConstraintBased.PC", "pc_alg"),
    "fci": ("tbci.causallearn.search.ConstraintBased.FCI", "fci"),
    "cdnod": ("tbci.causallearn.search.ConstraintBased.CDNOD", "cdnod"),
    "ges": ("tbci.causallearn.search.ScoreBased.GES", "ges"),
    "boss": ("tbci.causallearn.search.PermutationBased.BOSS", "boss"),
    "grasp": ("tbci.causallearn.search.PermutationBased.GRaSP", "grasp"),
    "bic_exact_search": ("tbci.causallearn.search.ScoreBased.ExactSearch", "bic_exact_search"),
    "DirectLiNGAM": ("tbci.causallearn.search.FCMBased.lingam", "DirectLiNGAM"),
    "ICALiNGAM": ("tbci.causallearn.search.FCMBased.lingam", "ICALiNGAM"),
    "RCD": ("tbci.causallearn.search.FCMBased.lingam", "RCD"),
    "CIT": ("tbci.causallearn.utils.cit", "CIT"),
    "CALM": ("tbci.causallearn.search.ScoreBased.CALM", "calm"),
    "ANM": ("tbci.causallearn.search.FCMBased.ANM.ANM", "ANM"),
    "PNL": ("tbci.causallearn.search.FCMBased.PNL.PNL", "PNL"),
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    module_name, attribute = target
    value = getattr(importlib.import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_EXPORTS))