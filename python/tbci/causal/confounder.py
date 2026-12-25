"""Confounder role: blind topics, cross-fit folds, and adjusted designs."""

from __future__ import annotations

import numpy as np

from ..shared.design import one_hot
from ..shared.formulas import design_matrix
from .products import extract

__all__ = ["blind_topics", "cross_fit_folds", "adjusted_design"]

_BLIND_MODELS = ("LDA", "CTM", "Scholar", "SupervisedLDA")


def blind_topics(model, *, corpus=None, nsims=25, seed=0):
    """Extract topics from a treatment-blind model only."""
    cls = type(model).__name__
    if cls not in _BLIND_MODELS:
        declared = getattr(model, "treatment_blind", None)
        if declared is True:
            return extract(model, corpus=corpus, nsims=nsims, seed=seed)
        if declared is None and getattr(model, "model_family", None) == "external":
            raise ValueError(
                "external topic model must declare treatment_blind=True to be "
                "used as a confounder control; the adapter cannot infer whether "
                "treatment or outcome entered the external fit"
            )
        raise ValueError(
            f"confounder control only allows treatment-blind topics from "
            f"{', '.join(_BLIND_MODELS)}; got {cls}, which puts the treatment or "
            "outcome into the model"
        )
    return extract(model, corpus=corpus, nsims=nsims, seed=seed)


def cross_fit_folds(n_docs, *, k=5, seed=0):
    """Assign each document a fold in ``0..k-1`` with every fold non-empty."""
    n_docs = int(n_docs)
    k = int(k)
    if k < 1:
        raise ValueError("k must be at least 1")
    if k > n_docs:
        raise ValueError(f"k={k} cannot exceed n_docs={n_docs}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_docs)
    folds = np.empty(n_docs, dtype=np.int64)
    folds[order] = np.arange(n_docs, dtype=np.int64) % k
    return folds


def _column_names(frame):
    cols = getattr(frame, "columns", None)
    if cols is None:
        return None
    return [str(c) for c in cols]


def adjusted_design(covariates, *, formula=None, data=None):
    """Build an adjusted design matrix with an intercept column.

    Returns ``(X, names)`` where ``X`` has shape ``(n, p + 1)`` and
    ``names[0] == "intercept"``.
    """
    if formula is not None:
        if data is None:
            raise ValueError("adjusted_design(formula=...) needs data=")
        X, names = design_matrix(formula, data)
        X = np.asarray(X, dtype=np.float64)
        return np.column_stack([np.ones(X.shape[0]), X]), ["intercept"] + list(names)

    if covariates is None:
        raise ValueError("adjusted_design needs covariates or formula + data")

    if hasattr(covariates, "columns") and hasattr(covariates, "select_dtypes"):
        blocks = []
        names = []
        n = len(covariates)
        for col in covariates.columns:
            series = covariates[col]
            if np.issubdtype(np.asarray(series).dtype, np.number):
                blocks.append(np.asarray(series, dtype=np.float64)[:, None])
                names.append(str(col))
            else:
                mat, cols = one_hot(list(series), drop_first=True, prefix=str(col))
                blocks.append(np.asarray(mat, dtype=np.float64))
                names.extend(cols)
        if not blocks:
            raise ValueError("covariates frame has no columns")
        X = np.hstack(blocks)
        return np.column_stack([np.ones(n), X]), ["intercept"] + names

    if isinstance(covariates, dict):
        cols = list(covariates)
        blocks = []
        names = []
        n = None
        for col in cols:
            values = list(covariates[col])
            n = len(values) if n is None else n
            arr = np.asarray(values)
            if np.issubdtype(arr.dtype, np.number):
                blocks.append(np.asarray(values, dtype=np.float64)[:, None])
                names.append(str(col))
            else:
                mat, cn = one_hot(values, drop_first=True, prefix=str(col))
                blocks.append(np.asarray(mat, dtype=np.float64))
                names.extend(cn)
        if n is None:
            raise ValueError("covariates dict is empty")
        X = np.hstack(blocks)
        return np.column_stack([np.ones(n), X]), ["intercept"] + names

    arr = np.asarray(covariates, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    n, p = arr.shape
    names = getattr(covariates, "columns", None)
    if names is not None:
        names = [str(c) for c in names]
    else:
        names = [f"x{i}" for i in range(p)]
    return np.column_stack([np.ones(n), arr]), ["intercept"] + list(names)