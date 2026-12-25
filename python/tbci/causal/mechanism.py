"""Mechanism role: sentiment, wording contrasts, strata, and trajectories."""

from __future__ import annotations

import numpy as np

from ..shared.content import content_divergence, content_trajectory, group_topic_word
from ..shared.effects import (
    by_strata,
    composition_theta,
    prevalence_ci,
    sts_sentiment_samples,
)
from ..shared.results import FrameDict
from .products import extract

__all__ = [
    "sentiment_profile",
    "wording_contrast",
    "stratified_effects",
    "content_trajectory",
    "content_divergence",
    "time_trajectory",
]


def _topic_names(model, k):
    names = list(getattr(model, "topic_names", []) or [])
    if len(names) < k:
        names = names + [f"topic_{i}" for i in range(len(names), k)]
    return names[:k]


def sentiment_profile(model, *, corpus=None, strata=None, nsims=25, seed=0):
    """Per-topic sentiment latent mean and credible interval for an STS model."""
    if type(model).__name__ != "STS":
        raise ValueError(
            f"sentiment_profile only accepts STS; got {type(model).__name__}"
        )
    draws = sts_sentiment_samples(model, nsims=nsims, seed=seed)
    s, d, k = draws.shape
    names = _topic_names(model, k)
    rows_topic, rows_mean, rows_lo, rows_hi, rows_stratum = [], [], [], [], []
    if strata is None:
        per_draw_mean = draws.mean(axis=1)
        means = draws.mean(axis=(0, 1))
        lo = np.quantile(per_draw_mean, 0.025, axis=0)
        hi = np.quantile(per_draw_mean, 0.975, axis=0)
        for j in range(k):
            rows_topic.append(names[j])
            rows_mean.append(float(means[j]))
            rows_lo.append(float(lo[j]))
            rows_hi.append(float(hi[j]))
    else:
        labels = np.asarray(strata)
        if labels.shape[0] != d:
            raise ValueError("strata must have one label per document")
        for level in sorted(np.unique(labels), key=lambda v: str(v)):
            mask = labels == level
            sub = draws[:, mask, :]
            per_draw_mean = sub.mean(axis=1)
            means = sub.mean(axis=(0, 1))
            lo = np.quantile(per_draw_mean, 0.025, axis=0)
            hi = np.quantile(per_draw_mean, 0.975, axis=0)
            lab = level.item() if hasattr(level, "item") else level
            for j in range(k):
                rows_topic.append(names[j])
                rows_mean.append(float(means[j]))
                rows_lo.append(float(lo[j]))
                rows_hi.append(float(hi[j]))
                rows_stratum.append(lab)
    frame = {
        "topic": rows_topic,
        "sentiment_mean": rows_mean,
        "ci_low": rows_lo,
        "ci_high": rows_hi,
    }
    if strata is not None:
        frame["stratum"] = rows_stratum
    return FrameDict(frame)


def wording_contrast(model, *, topic=None, n=10):
    """Top word weights by content group for a SAGE model."""
    if type(model).__name__ != "SAGE":
        raise ValueError(
            f"wording_contrast only accepts SAGE; got {type(model).__name__}"
        )
    beta, groups = group_topic_word(model)
    vocab = [str(w) for w in model.vocabulary]
    k = beta.shape[0]
    t = 0 if topic is None else int(topic)
    if not 0 <= t < k:
        raise ValueError(f"topic must be in 0..{k - 1}, got {topic}")
    total = beta[t].mean(axis=0)
    keep = np.argsort(total)[::-1][: int(n)]
    rows_topic, rows_word, rows_group, rows_weight = [], [], [], []
    for wi in keep:
        for gi, g in enumerate(groups):
            rows_topic.append(t)
            rows_word.append(vocab[wi])
            rows_group.append(g.item() if hasattr(g, "item") else g)
            rows_weight.append(float(beta[t, gi, wi]))
    return FrameDict(
        {
            "topic": rows_topic,
            "word": rows_word,
            "group": rows_group,
            "weight": rows_weight,
        }
    )


def stratified_effects(
    model,
    strata,
    *,
    X=None,
    formula=None,
    data=None,
    feature_names=None,
    nsims=25,
    seed=0,
    ci=0.95,
):
    """Stratum-specific topic prevalence; delegates to shared.effects.by_strata."""
    measurement = extract(model, nsims=nsims, seed=seed)
    if measurement.theta_draws is not None:
        return by_strata(
            model, strata, ci=ci, corpus=None, nsims=nsims, seed=seed
        )
    result = by_strata(measurement.theta, strata, ci=ci, topic_names=measurement.topic_names)
    for item in result:
        item.ci_low = np.full_like(item.ci_low, np.nan)
        item.ci_high = np.full_like(item.ci_high, np.nan)
    return result


def time_trajectory(
    model,
    timestamps,
    *,
    normalize=True,
    strata=None,
    nsims=None,
    seed=0,
    ci=0.95,
):
    """Topic prevalence over time for TopicsOverTime and dynamic KeyATM."""
    cls = type(model).__name__
    labels = np.asarray(timestamps)
    if labels.ndim != 1:
        raise ValueError("timestamps must be one-dimensional")
    periods = sorted(np.unique(labels), key=lambda v: str(v))

    if cls == "TopicsOverTime":
        theta = np.asarray(model.doc_topic, dtype=np.float64)
        if labels.shape[0] != theta.shape[0]:
            raise ValueError("timestamps must have one entry per document")
        if strata is not None:
            groups = np.asarray(strata)
            if groups.shape[0] != theta.shape[0]:
                raise ValueError("strata must have one entry per document")
            levels = sorted(np.unique(groups), key=lambda v: str(v))
        else:
            levels = [None]
        names = _topic_names(model, theta.shape[1])
        k = theta.shape[1]
        rows_t, rows_topic, rows_prev = [], [], []
        for level in levels:
            mask_level = np.ones(theta.shape[0], dtype=bool) if level is None else groups == level
            for p in periods:
                mask = mask_level & (labels == p)
                if not mask.any():
                    continue
                mean = theta[mask].mean(axis=0)
                for j in range(k):
                    rows_t.append(p.item() if hasattr(p, "item") else p)
                    rows_topic.append(names[j])
                    rows_prev.append(float(mean[j]))
        return FrameDict({"time": rows_t, "topic": rows_topic, "prevalence": rows_prev})

    time_labels = list(getattr(model, "time_labels", []) or [])
    if cls == "KeyATM" and time_labels:
        if strata is None:
            result = prevalence_ci(
                model, timestamps, ci=ci, normalize=normalize, labels=time_labels,
            )
            mean = np.asarray(result["mean"])
            lo = np.asarray(result["ci_low"])
            hi = np.asarray(result["ci_high"])
            periods_used = list(result["labels"])
            names = _topic_names(model, mean.shape[1])
            rows_t, rows_topic, rows_prev, rows_lo, rows_hi = [], [], [], [], []
            for ti, period in enumerate(periods_used):
                for j, name in enumerate(names):
                    rows_t.append(period)
                    rows_topic.append(name)
                    rows_prev.append(float(mean[ti, j]))
                    rows_lo.append(float(lo[ti, j]))
                    rows_hi.append(float(hi[ti, j]))
            return FrameDict(
                {
                    "time": rows_t,
                    "topic": rows_topic,
                    "prevalence": rows_prev,
                    "ci_low": rows_lo,
                    "ci_high": rows_hi,
                }
            )
        theta_draws = getattr(model, "theta_draws", None)
        if theta_draws is None:
            raise ValueError(
                "dynamic KeyATM with strata needs theta_draws; refit with keep_theta_draws=True"
            )
        draws = np.asarray(theta_draws, dtype=np.float64)
        if draws.ndim == 3 and draws.shape[2] == draws.shape[1] and draws.shape[1] != labels.shape[0]:
            draws = draws.transpose(1, 0, 2)
        d = labels.shape[0]
        if draws.shape[1] != d:
            raise ValueError(
                f"theta_draws has {draws.shape[1]} documents but timestamps has {d}"
            )
        groups = np.asarray(strata)
        if groups.shape[0] != d:
            raise ValueError("strata must have one entry per document")
        s_len, _, k = draws.shape
        names = _topic_names(model, k)
        lo_q = (1.0 - ci) / 2.0
        rows_t, rows_topic, rows_prev, rows_lo, rows_hi, rows_stratum = [], [], [], [], [], []
        for level in sorted(np.unique(groups), key=lambda v: str(v)):
            for p in periods:
                mask = (groups == level) & (labels == p)
                if not mask.any():
                    continue
                sub = draws[:, mask, :].mean(axis=1)
                if normalize:
                    sub = sub / sub.sum(axis=1, keepdims=True)
                mean = sub.mean(axis=0)
                low = np.quantile(sub, lo_q, axis=0)
                high = np.quantile(sub, 1.0 - lo_q, axis=0)
                lab = level.item() if hasattr(level, "item") else level
                for j in range(k):
                    rows_t.append(p.item() if hasattr(p, "item") else p)
                    rows_topic.append(names[j])
                    rows_prev.append(float(mean[j]))
                    rows_lo.append(float(low[j]))
                    rows_hi.append(float(high[j]))
                    rows_stratum.append(lab)
        return FrameDict(
            {
                "time": rows_t,
                "topic": rows_topic,
                "prevalence": rows_prev,
                "ci_low": rows_lo,
                "ci_high": rows_hi,
                "stratum": rows_stratum,
            }
        )

    raise ValueError(
        f"{cls} has no time structure; time_trajectory supports TopicsOverTime and "
        "dynamic KeyATM only"
    )