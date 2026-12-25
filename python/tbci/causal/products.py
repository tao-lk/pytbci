"""Causal measurement products shared by the five-role causal layer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..shared.effects import (
    composition_theta,
    model_family,
    posterior_theta_samples,
)
from ..shared.results import FrameDict

__all__ = [
    "TopicMeasurement",
    "TopicOutcome",
    "MediatorResult",
    "ExposureResult",
    "extract",
    "uncertainty_level",
    "require_draws",
]

_UNCERTAINTY_LEVELS = ("posterior", "external_bootstrap", "none")


@dataclass
class TopicMeasurement:
    """Extracted topic-proportion measurement with an honest uncertainty label."""

    model: str
    family: str
    uncertainty: str
    theta: np.ndarray
    theta_draws: np.ndarray | None
    doc_lengths: np.ndarray | None
    topic_names: list
    vocabulary: list | None
    source: dict
    notes: tuple


@dataclass
class TopicOutcome:
    """Topic prevalence and covariate effects for an outcome model."""

    measurement: TopicMeasurement
    prevalence: FrameDict
    effects: object

    def to_frame(self):
        if self.effects is None:
            return self.prevalence.to_frame()
        frame = self.effects.to_frame()
        if self.measurement.uncertainty == "none":
            drop = [c for c in ("ci_low", "ci_high") if c in frame.columns]
            if drop:
                frame = frame.drop(columns=drop)
        return frame


@dataclass
class MediatorResult:
    """Content-covariate reading of a topic as a candidate mediator."""

    measurement: TopicMeasurement
    content_words: object
    word_contrast: object
    note: str


@dataclass
class ExposureResult:
    """Topic exposure with an adjusted design matrix; no regression is fit."""

    measurement: TopicMeasurement
    outcome: object
    design: np.ndarray | None
    design_names: list | None


def _row_normalize(theta):
    arr = np.asarray(theta, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("doc_topic must be a 2-D array")
    totals = arr.sum(axis=1, keepdims=True)
    safe = np.where(totals > 0, totals, 1.0)
    out = arr / safe
    return out


def _check_external(external_draws, d, k):
    arr = np.asarray(external_draws, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            f"external_draws must have shape (S, D, K); got {arr.ndim}-D"
        )
    if arr.shape[0] < 1 or arr.shape[1] != d or arr.shape[2] != k:
        raise ValueError(
            f"external_draws must have shape (S, {d}, {k}); got {tuple(arr.shape)}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("external_draws must be finite")
    if np.any(arr < -1e-12):
        raise ValueError("external_draws must be non-negative")
    sums = arr.sum(axis=2)
    if not np.allclose(sums, 1.0, rtol=1e-6, atol=1e-6):
        raise ValueError("each row of external_draws must sum to 1")
    return arr


def _topic_names(model, k):
    names = list(getattr(model, "topic_names", []) or [])
    if len(names) < k:
        names = names + [f"topic_{i}" for i in range(len(names), k)]
    return names[:k]


def _doc_lengths(model):
    lengths = getattr(model, "doc_lengths", None)
    if lengths is None:
        return None
    return np.asarray(lengths, dtype=np.int64)


def _vocabulary(model):
    vocab = getattr(model, "vocabulary", None)
    if vocab is None:
        return None
    return [str(w) for w in vocab]


def uncertainty_level(model):
    """One of ``"posterior"``, ``"external_bootstrap"`` or ``"none"``."""
    fam = model_family(model)
    if fam == "external":
        draws = getattr(model, "theta_draws", None)
        return "external_bootstrap" if draws is not None else "none"
    if fam in ("logistic_normal", "dirichlet"):
        return "posterior"
    return "none"


def extract(model, *, corpus=None, nsims=25, seed=0, external_draws=None, source=None):
    """Extract a normalized theta measurement and its uncertainty label."""
    fam = model_family(model)
    theta = _row_normalize(model.doc_topic)
    d, k = theta.shape
    notes = []

    draws = None
    if fam == "logistic_normal":
        draws = posterior_theta_samples(model, nsims=nsims, seed=seed)
        uncertainty = "posterior"
    elif fam == "dirichlet":
        retained = getattr(model, "theta_draws", None)
        if retained is not None:
            arr = np.asarray(retained, dtype=np.float64)
            if arr.ndim == 3 and arr.shape[0] >= nsims:
                draws = arr[:nsims]
            elif arr.ndim == 3 and arr.shape[0] >= 1:
                rng = np.random.default_rng(seed)
                pick = rng.integers(0, arr.shape[0], size=nsims)
                draws = arr[pick]
            else:
                draws = composition_theta(model, corpus, nsims=nsims, seed=seed)
        else:
            draws = composition_theta(model, corpus, nsims=nsims, seed=seed)
        uncertainty = "posterior"
    elif fam == "external":
        retained = getattr(model, "theta_draws", None)
        if retained is not None:
            arr = np.asarray(retained, dtype=np.float64)
            if arr.ndim == 3 and arr.shape[0] >= nsims:
                draws = arr[:nsims]
            elif arr.ndim == 3 and arr.shape[0] >= 1:
                rng = np.random.default_rng(seed)
                pick = rng.integers(0, arr.shape[0], size=nsims)
                draws = arr[pick]
            else:
                draws = _check_external(retained, d, k)
            uncertainty = "external_bootstrap"
            notes.append("uncertainty supplied by external topic model")
        else:
            uncertainty = "none"
            notes.append("external model has no theta_draws")
    else:
        uncertainty = "none"
        notes.append("model has no posterior over topic proportions")

    if external_draws is not None:
        draws = _check_external(external_draws, d, k)
        uncertainty = "external_bootstrap"
        notes.append("uncertainty supplied externally via external_draws")

    if draws is not None and np.asarray(draws).shape != (nsims, d, k) and external_draws is None:
        draws = np.asarray(draws, dtype=np.float64)

    return TopicMeasurement(
        model=str(getattr(model, "display_name", type(model).__name__)),
        family=fam,
        uncertainty=uncertainty,
        theta=theta,
        theta_draws=draws,
        doc_lengths=_doc_lengths(model),
        topic_names=_topic_names(model, k),
        vocabulary=_vocabulary(model),
        source=dict(source or getattr(model, "source", {}) or {}),
        notes=tuple(notes),
    )


def require_draws(measurement, purpose=""):
    """Raise a directive error when a measurement carries no uncertainty draws."""
    if measurement.theta_draws is None:
        purpose_txt = f" for {purpose}" if purpose else ""
        raise ValueError(
            f"{measurement.model} has uncertainty={measurement.uncertainty!r} and no "
            f"theta draws{purpose_txt}; pass external_draws=(S, D, K) to extract(), "
            "for example bootstrap draws from an external resampling scheme"
        )
    return measurement.theta_draws