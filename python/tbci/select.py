"""Topic-count selection diagnostics and the K-scan result container.

This module restores the K-selection diagnostics that the first clean-room port
dropped. It uses only NumPy and the native models, keeps every fit reproducible,
and exposes the per-K rows to :class:`tbci.viz.SearchK`.
"""

from __future__ import annotations

import warnings

import numpy as np

__all__ = [
    "SEARCH_K_DIRECTIONS",
    "BestKExplanation",
    "SearchKResult",
    "search_k",
    "quality_frontier",
]

SEARCH_K_DIRECTIONS = {
    "coherence": "maximize",
    "exclusivity": "maximize",
    "heldout_loglik": "maximize",
    "perplexity": "minimize",
    "polarization": "maximize",
    "reconstruction_error": "minimize",
    "deveaud": "maximize",
    "cao_juan": "minimize",
}

_SEARCH_K_CRITERIA = ("deveaud", "cao_juan")
_DEFAULT_SEEDS = 1


def _argbest_k(rows, score):
    score = np.asarray(score, dtype=np.float64)
    best = np.nanmax(score)
    tied = [i for i, value in enumerate(score) if value == best]
    return int(min(rows[i]["k"] for i in tied))


def _resolve_workers(n_jobs, n_tasks, bytes_per_task=0, memory_limit=None):
    """Normalize ``n_jobs`` and bound workers by CPUs and available memory."""
    from .shared.runtime import resolve_workers

    return resolve_workers(
        n_jobs, n_tasks, bytes_per_task=bytes_per_task, memory_limit=memory_limit
    )


def _frontier_score(coherence, exclusivity):
    score = np.zeros(len(coherence))
    finite = np.ones(len(coherence), dtype=bool)
    for values in (np.asarray(coherence, np.float64), np.asarray(exclusivity, np.float64)):
        finite &= np.isfinite(values)
        sd = np.nanstd(values)
        if sd > 0:
            score += np.nan_to_num((values - np.nanmean(values)) / sd, nan=0.0)
    if finite.any():
        score[~finite] = -np.inf
    return score


def _mean_exclusivity(topic_word, n):
    from .shared.coherence import exclusivity

    return float(np.mean(exclusivity(topic_word, n=n)))


def _cao_juan(topic_word):
    phi = np.asarray(topic_word, dtype=np.float64)
    k = phi.shape[0]
    if k < 2:
        return float("nan")
    norm = np.linalg.norm(phi, axis=1)
    unit = phi / np.where(norm > 0, norm, 1.0)[:, None]
    sim = unit @ unit.T
    return float(sim[np.triu_indices(k, 1)].mean())


def _deveaud(topic_word):
    phi = np.asarray(topic_word, dtype=np.float64)
    phi = phi / np.clip(phi.sum(axis=1, keepdims=True), 1e-300, None)
    k = phi.shape[0]
    if k < 2:
        return float("nan")

    def _kl(p, q):
        mask = p > 0
        return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))

    total = 0.0
    pairs = 0
    for i in range(k):
        for j in range(i + 1, k):
            mix = 0.5 * (phi[i] + phi[j])
            total += 0.5 * _kl(phi[i], mix) + 0.5 * _kl(phi[j], mix)
            pairs += 1
    return total / pairs


def _extra_criterion(name, topic_word):
    return {"deveaud": _deveaud, "cao_juan": _cao_juan}[name](topic_word)


class BestKExplanation(int):
    """The selected K as an int, carrying the rule, score table, and warnings."""

    def __new__(cls, k, *, metric, rule, rule_desc, scores, notes):
        obj = super().__new__(cls, int(k))
        obj.metric = metric
        obj.rule = rule
        obj.rule_desc = rule_desc
        obj.scores = scores
        obj.notes = notes
        return obj

    def __repr__(self):
        head = "best_k = %d  (metric=%r, rule=%r)" % (int(self), self.metric, self.rule)
        why = "  chosen by: %s" % self.rule_desc
        rows = "\n".join(
            "    " + ", ".join("%s=%s" % (k, v) for k, v in row.items())
            for row in self.scores
        )
        note_txt = (
            "\n  notes:\n" + "\n".join("    - " + note for note in self.notes)
            if self.notes
            else ""
        )
        return "%s\n%s\n  scores:\n%s%s" % (head, why, rows, note_txt)

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self.scores)


class SearchKResult(list):
    """Per-K diagnostic rows with direction-aware selection helpers.

    Rows are plain dicts, so the object still behaves like the list returned by
    older code. ``best_k`` defaults to held-out perplexity when present, then to
    the coherence/exclusivity frontier, and only then to bare coherence.
    """

    def __repr__(self):
        if not self:
            return "SearchKResult([])"
        ks = [row.get("k") for row in self]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                chosen = self.best_k()
        except Exception:
            chosen = None
        metric = self[0].get("coherence_metric", "coherence")
        head = "SearchKResult: scanned K=%s" % ks
        if chosen is not None:
            head += "; best_k()=%s" % chosen
        lines = [head, "  %4s  %20s  %11s" % ("K", "coherence(" + str(metric) + ")", "exclusivity")]
        for row in self:
            mark = " *" if row.get("k") == chosen else "  "
            coh = row.get("coherence")
            exc = row.get("exclusivity")
            coh_s = "%.2f" % coh if isinstance(coh, (int, float)) else "-"
            exc_s = "%.2f" % exc if isinstance(exc, (int, float)) else "-"
            lines.append("%s%4s  %20s  %11s" % (mark, row.get("k"), coh_s, exc_s))
        lines.append("  (* = best_k(); .to_frame() for all columns, .best_k(explain=True) for the rule)")
        return "\n".join(lines)

    @property
    def directions(self):
        present = set().union(*[row.keys() for row in self]) if self else set()
        return {m: d for m, d in SEARCH_K_DIRECTIONS.items() if m in present}

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(list(self))

    def _frontier_k(self):
        for metric in ("coherence", "exclusivity"):
            if metric not in self[0]:
                raise ValueError(
                    "frontier selection needs %r in the results (present: %s)"
                    % (metric, sorted(self[0]))
                )
        if len(self) < 2:
            raise ValueError(
                "frontier selection needs at least two K values to z-score; "
                "scan a wider grid or pass a single metric"
            )
        mean = getattr(self, "_frontier_mean", None)
        if mean is not None:
            return _argbest_k(self, mean)
        score = _frontier_score(
            [row["coherence"] for row in self],
            [row["exclusivity"] for row in self],
        )
        return _argbest_k(self, score)

    def _warn_grid_boundary(self, pick):
        ks = [row["k"] for row in self]
        if len(ks) < 3:
            return
        k_min, k_max = min(ks), max(ks)
        if pick in (k_min, k_max):
            end = "smallest" if pick == k_min else "largest"
            warnings.warn(
                "best_k(metric='frontier') selected K=%s, the %s K in the grid "
                "(ks spans %s..%s): the knee is at the grid boundary, so the real "
                "best K may lie outside the scanned range. Widen ks= before trusting "
                "a boundary K." % (pick, end, k_min, k_max),
                UserWarning,
                stacklevel=3,
            )

    def _resolve_metric(self, metric):
        if metric is None:
            if "heldout_loglik" in self[0]:
                metric = "heldout_loglik"
            elif "perplexity" in self[0]:
                metric = "perplexity"
            elif len(self) >= 2 and "coherence" in self[0] and "exclusivity" in self[0]:
                metric = "frontier"
            else:
                metric = "coherence"
        if metric is not None and metric == self[0].get("coherence_metric"):
            metric = "coherence"
        return metric

    def best_k(self, metric=None, *, rule="best", frontier_metrics=None,
               weights=None, explain=False):
        if rule not in ("best", "1se", "elbow"):
            raise ValueError("rule must be 'best', '1se', or 'elbow', got %r" % (rule,))
        if not self:
            raise ValueError("search_k returned no rows")
        if explain:
            return self._explain_best_k(metric, rule, frontier_metrics, weights)
        metric = self._resolve_metric(metric)
        if metric != "frontier" and (frontier_metrics is not None or weights is not None):
            raise ValueError(
                "frontier_metrics and weights only apply to metric='frontier'; got metric=%r"
                % (metric,)
            )
        if metric == "frontier":
            if rule == "elbow":
                raise ValueError(
                    "rule='elbow' is not defined for the frontier; use it on a scalar metric"
                )
            if frontier_metrics is not None or weights is not None:
                pick = self._custom_frontier_k(frontier_metrics, weights, rule)
            else:
                pick = self._frontier_k_1se() if rule == "1se" else self._frontier_k()
            self._warn_grid_boundary(pick)
            return pick
        if metric not in SEARCH_K_DIRECTIONS:
            selectable = sorted(m for m in SEARCH_K_DIRECTIONS if m in self[0])
            raise ValueError(
                "unknown metric %r; choose 'frontier' or one of the selectable "
                "metrics in these results: %s" % (metric, selectable)
            )
        if metric not in self[0]:
            raise ValueError(
                "metric %r not in results (present: %s); pass held_out= to get "
                "a held-out metric" % (metric, sorted(self[0]))
            )
        if metric == "coherence" and len(self) >= 2:
            coh_metric = self[0].get("coherence_metric", "u_mass")
            if coh_metric == "u_mass":
                warnings.warn(
                    "best_k(metric='coherence'): mean UMass coherence is roughly "
                    "monotone-decreasing in K, so this tends to return the smallest "
                    "K in the grid. Prefer metric='frontier' or pass held_out=.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                warnings.warn(
                    "best_k(metric='coherence'): selecting on %r coherence alone "
                    "ignores exclusivity and parsimony. Prefer metric='frontier' or "
                    "pass held_out=." % (coh_metric,),
                    UserWarning,
                    stacklevel=2,
                )
        present = [row for row in self if np.isfinite(row[metric])]
        if not present:
            raise ValueError("metric %r has no finite value" % (metric,))
        maximize = SEARCH_K_DIRECTIONS[metric] == "maximize"
        if rule == "1se":
            return self._one_se_k(present, metric, maximize)
        if rule == "elbow":
            return self._elbow_k(present, metric, maximize)
        best = (max if maximize else min)(row[metric] for row in present)
        pick = int(min(row["k"] for row in present if row[metric] == best))
        if metric in ("heldout_loglik", "perplexity", "reconstruction_error") and len(present) >= 2:
            k_max = max(row["k"] for row in present)
            if pick == k_max:
                hints = []
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        elbow = self._elbow_k(present, metric, maximize)
                        if elbow != pick:
                            hints.append("rule='elbow' gives K=%s" % elbow)
                    except Exception:
                        pass
                    try:
                        frontier = self._frontier_k()
                        if frontier != pick:
                            hints.append("metric='frontier' gives K=%s" % frontier)
                    except Exception:
                        pass
                hint_txt = (" " + "; ".join(hints) + ".") if hints else ""
                warnings.warn(
                    "best_k(metric=%r) selected K=%s, the largest K scanned: this "
                    "metric tends to keep improving with K, so the optimum is at the "
                    "grid boundary and the real best K may lie beyond it.%s Widen ks=, "
                    "or use rule='elbow' or metric='frontier'."
                    % (metric, pick, hint_txt),
                    UserWarning,
                    stacklevel=2,
                )
        return pick

    def _explain_best_k(self, metric, rule, frontier_metrics, weights):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pick = self.best_k(
                metric, rule=rule, frontier_metrics=frontier_metrics, weights=weights
            )
        notes = [str(item.message) for item in caught]
        resolved = self._resolve_metric(metric)
        ks = [row["k"] for row in self]
        if resolved == "frontier" and frontier_metrics is None and weights is None:
            comp = _frontier_score(
                [row["coherence"] for row in self],
                [row["exclusivity"] for row in self],
            )
            scores = [{"k": k, "score": float(value)} for k, value in zip(ks, comp)]
            basis = "z(coherence) + z(exclusivity)"
            rule_desc = "frontier knee (max of %s)" % basis
        elif resolved == "frontier":
            metrics = list(frontier_metrics) if frontier_metrics is not None else [
                "coherence", "exclusivity"
            ]
            scores = [{"k": row["k"], **{m: row.get(m) for m in metrics}} for row in self]
            basis = " + ".join("z(%s)" % m for m in metrics)
            rule_desc = "custom frontier knee (max of %s)" % basis
        else:
            direction = SEARCH_K_DIRECTIONS.get(resolved, "maximize")
            scores = [{"k": row["k"], resolved: row.get(resolved)} for row in self]
            basis = "%s (%s)" % (resolved, direction)
            rule_desc = "rule=%r on %s" % (rule, basis)
        return BestKExplanation(
            pick, metric=resolved, rule=rule, rule_desc=rule_desc,
            scores=scores, notes=notes,
        )

    def _one_se_k(self, present, metric, maximize):
        se_key = metric + "_se"
        if se_key not in present[0]:
            raise ValueError(
                "rule='1se' needs per-K standard errors for %r; refit with "
                "search_k(num_seeds>1)" % (metric,)
            )
        best_row = (max if maximize else min)(present, key=lambda row: row[metric])
        se = best_row[se_key]
        if maximize:
            threshold = best_row[metric] - se
            within = [row for row in present if row[metric] >= threshold]
        else:
            threshold = best_row[metric] + se
            within = [row for row in present if row[metric] <= threshold]
        return int(min(row["k"] for row in within))

    def _elbow_k(self, present, metric, maximize):
        rows = sorted(present, key=lambda row: row["k"])
        if len(rows) < 3:
            raise ValueError("rule='elbow' needs at least three K values")
        x = np.array([row["k"] for row in rows], dtype=np.float64)
        y = np.array([row[metric] for row in rows], dtype=np.float64)
        if not maximize:
            y = -y
        xr, yr = np.ptp(x), np.ptp(y)
        if xr == 0 or yr == 0:
            return int(x[0])
        xn = (x - x.min()) / xr
        yn = (y - y.min()) / yr
        chord = yn[0] + (yn[-1] - yn[0]) * (xn - xn[0]) / (xn[-1] - xn[0])
        gap = yn - chord
        if np.max(gap) <= 1e-12:
            warnings.warn(
                "rule='elbow': the %r curve does not bend toward diminishing "
                "returns, so the elbow is not well defined; returning the smallest K."
                % (metric,),
                UserWarning,
                stacklevel=3,
            )
            return int(x.min())
        return int(x[int(np.argmax(gap))])

    def _custom_frontier_k(self, frontier_metrics, weights, rule):
        if rule != "best":
            raise ValueError("a custom frontier supports rule='best' only, got %r" % (rule,))
        metrics = list(frontier_metrics) if frontier_metrics is not None else [
            "coherence", "exclusivity"
        ]
        if len(metrics) < 1:
            raise ValueError("frontier_metrics must name at least one metric")
        for metric in metrics:
            if metric not in SEARCH_K_DIRECTIONS:
                raise ValueError("unknown frontier metric %r" % (metric,))
            if metric not in self[0]:
                raise ValueError(
                    "frontier metric %r not in results (present: %s)"
                    % (metric, sorted(self[0]))
                )
        if weights is None:
            weights = [1.0] * len(metrics)
        if len(weights) != len(metrics):
            raise ValueError("weights must match frontier_metrics in length")
        if any((not np.isfinite(w)) or w < 0 for w in weights):
            raise ValueError("weights must be finite and non-negative")
        if len(self) < 2:
            raise ValueError("frontier selection needs at least two K values")
        score = np.zeros(len(self))
        finite = np.ones(len(self), dtype=bool)
        for weight, metric in zip(weights, metrics):
            values = np.array([row[metric] for row in self], dtype=np.float64)
            if SEARCH_K_DIRECTIONS[metric] == "minimize":
                values = -values
            finite &= np.isfinite(values)
            sd = np.nanstd(values)
            if sd > 0:
                score += float(weight) * np.nan_to_num(
                    (values - np.nanmean(values)) / sd, nan=0.0
                )
        if finite.any():
            score[~finite] = -np.inf
        return _argbest_k(self, score)

    def _frontier_k_1se(self):
        mean = getattr(self, "_frontier_mean", None)
        sem = getattr(self, "_frontier_se", None)
        if mean is None or sem is None:
            raise ValueError(
                "rule='1se' on the frontier needs per-seed scores; refit with "
                "search_k(num_seeds>1)"
            )
        finite = np.isfinite(mean)
        if not finite.any():
            return int(min(row["k"] for row in self))
        best_i = int(np.nanargmax(np.where(finite, mean, np.nan)))
        threshold = mean[best_i] - sem[best_i]
        within = [i for i in range(len(self)) if finite[i] and mean[i] >= threshold]
        return int(min(self[i]["k"] for i in within))


def _aggregate_over_seeds(ks, seeds, tasks, fitted):
    by_k = {k: [] for k in ks}
    for (k, _seed), row in zip(tasks, fitted):
        by_k[k].append(row)
    n = len(seeds)
    keep_scalar = {"k", "coherence_metric"}
    no_se = {"dispersion_pvalue"}
    rows = []
    coh_by_k = []
    exc_by_k = []
    max_spread = 0.0
    for k in ks:
        seed_rows = by_k[k]
        agg = {"k": k}
        if "coherence_metric" in seed_rows[0]:
            agg["coherence_metric"] = seed_rows[0]["coherence_metric"]
        for key in seed_rows[0]:
            if key in keep_scalar:
                continue
            values = np.array([row[key] for row in seed_rows], dtype=np.float64)
            agg[key] = float(np.mean(values))
            if key not in no_se:
                agg[key + "_se"] = float(np.std(values, ddof=1) / np.sqrt(n))
            if np.all(np.isfinite(values)):
                max_spread = max(max_spread, float(np.ptp(values)))
        rows.append(agg)
        coh_by_k.append([row["coherence"] for row in seed_rows])
        exc_by_k.append([row["exclusivity"] for row in seed_rows])
    if n > 1 and max_spread <= 1e-12:
        warnings.warn(
            "search_k(num_seeds=%d): every seed produced an identical fit at each "
            "K, so all *_se columns are 0 and best_k(rule='1se') says nothing about "
            "robustness. Deterministic initializations ignore the seed; use a "
            "stochastic model or bootstrap resampling instead." % n,
            UserWarning,
            stacklevel=3,
        )
    result = SearchKResult(rows)
    coh = np.asarray(coh_by_k, np.float64)
    exc = np.asarray(exc_by_k, np.float64)
    if n > 1:
        fs = np.vstack([_frontier_score(coh[:, s], exc[:, s]) for s in range(n)])
        with np.errstate(invalid="ignore"):
            result._frontier_mean = fs.mean(axis=0)
            result._frontier_se = fs.std(axis=0, ddof=1) / np.sqrt(n)
    return result


def _ref_corpus(docs):
    from .shared.coherence import _ref_corpus as normalize

    return normalize(docs)


def _heldout_perplexity(model, held_out, seed):
    if hasattr(model, "evaluate"):
        result = model.evaluate(held_out, seed=seed)
        return float(result["perplexity"])
    if not hasattr(model, "transform") or not hasattr(model, "vocabulary"):
        raise ValueError(
            "%s exposes neither evaluate() nor transform(), so held_out= cannot be scored"
            % type(model).__name__
        )
    docs = _ref_corpus(held_out)
    vocab = {word: i for i, word in enumerate(model.vocabulary)}
    est = []
    ev = []
    for doc in docs:
        in_vocab = [word for word in doc if word in vocab]
        if len(in_vocab) >= 2:
            est.append(in_vocab[0::2])
            ev.append(in_vocab[1::2])
    if not est:
        raise ValueError("held_out has no document with at least two in-vocabulary tokens")
    theta = np.asarray(model.transform(est), dtype=np.float64)
    phi = np.asarray(model.topic_word, dtype=np.float64)
    if phi.ndim == 3:
        phi = phi.mean(axis=1)
    logp = 0.0
    n = 0
    for row, tokens in zip(theta, ev):
        ids = [vocab[word] for word in tokens if word in vocab]
        if not ids:
            continue
        prob = np.clip(row @ phi[:, ids], 1e-12, None)
        logp += float(np.log(prob).sum())
        n += len(ids)
    if n == 0:
        raise ValueError("held_out has no evaluable in-vocabulary token")
    return float(np.exp(-logp / n))


def search_k(
    docs,
    ks,
    *,
    model="lda",
    fit=None,
    prevalence=None,
    prevalence_names=None,
    content=None,
    held_out=None,
    iters=500,
    num_samples=3,
    sample_interval=10,
    seed=13,
    coherence_n=10,
    coherence_type="u_mass",
    n_jobs=1,
    num_seeds=_DEFAULT_SEEDS,
    criteria=(),
    progress=None,
    memory_limit=None,
):
    """Fit a model at each K and return diagnostic rows with a safe ``best_k``.

    Built-ins are ``model="lda"`` and ``model="stm"``. Any other model can be
    scanned through ``fit=lambda k, seed: fitted_model``. The built-in signature
    matches the local model constructors, so no external backend is required.
    """
    del prevalence_names
    use_fit = fit is not None
    if use_fit and not callable(fit):
        raise ValueError("fit= must be a callable (k, seed) -> fitted model, got %r" % (fit,))
    if not use_fit and model not in ("lda", "stm"):
        raise ValueError(
            "search_k built-ins are 'lda' and 'stm' (got %r). For any other model "
            "pass fit=(k, seed) -> fitted model, closing over docs and covariates."
            % (model,)
        )
    if int(num_seeds) < 1:
        raise ValueError("num_seeds must be >= 1, got %r" % (num_seeds,))
    if use_fit and (prevalence is not None or content is not None):
        raise ValueError(
            "prevalence=/content= are for the built-in model='stm'; with fit= the "
            "callable owns the fit, so pass covariates inside it."
        )
    if content is not None and model != "stm":
        raise ValueError("content covariates are only supported when model='stm'")
    if model == "stm" and not use_fit and prevalence is None and content is None:
        raise ValueError("model='stm' requires prevalence= and/or content=")
    criteria = tuple(criteria)
    bad = [name for name in criteria if name not in _SEARCH_K_CRITERIA]
    if bad:
        raise ValueError("unknown criteria %s; choose from %s" % (bad, list(_SEARCH_K_CRITERIA)))
    valid_coh = ("u_mass", "c_uci", "c_npmi", "c_v")
    coherence_type = coherence_type.lower()
    stratified = coherence_type.startswith("stratified_")
    base_ct = coherence_type[len("stratified_"):] if stratified else coherence_type
    if base_ct not in valid_coh:
        raise ValueError(
            "coherence_type must be one of %s or a 'stratified_' variant, got %r"
            % (valid_coh, coherence_type)
        )
    if stratified and (model != "stm" or content is None):
        raise ValueError("stratified coherence needs model='stm' with a content covariate")

    ks_in = [int(k) for k in ks]
    ks = list(dict.fromkeys(ks_in))
    if len(ks) != len(ks_in):
        warnings.warn(
            "search_k: duplicate values in `ks` were dropped so each K is fit once.",
            UserWarning,
            stacklevel=2,
        )
    if not ks or any(k < 1 for k in ks):
        raise ValueError("ks must contain positive topic counts")

    ref_docs = _ref_corpus(docs)
    if model == "stm" and not use_fit and prevalence is None:
        prevalence = np.ones((len(ref_docs), 1), dtype=np.float64)

    def _make_fitted(k, fit_seed):
        if use_fit:
            fitted_model = fit(k, fit_seed)
            if not hasattr(fitted_model, "topic_word"):
                raise TypeError(
                    "fit=(k, seed) must return a fitted model exposing topic_word; got %s"
                    % type(fitted_model).__name__
                )
            return fitted_model
        from . import LDA, STM

        if model == "stm":
            fitted_model = STM(num_topics=k, seed=fit_seed)
            fitted_model.fit(docs, prevalence, content=content, iters=iters, progress=False)
        else:
            fitted_model = LDA(num_topics=k, seed=fit_seed)
            fitted_model.fit(
                docs, iters=iters, num_samples=num_samples, sample_interval=sample_interval,
                progress=False,
            )
        return fitted_model

    def _fit_row(k, fit_seed):
        fitted_model = _make_fitted(k, fit_seed)
        coh_label = coherence_type
        if stratified:
            from .shared.content import (
                group_exclusivity,
                stratified_coherence,
                topic_polarization,
            )

            coh_val = float(np.mean(stratified_coherence(
                fitted_model, docs, content, coherence_type=base_ct, n=coherence_n
            )))
            excl_val = float(np.mean(group_exclusivity(fitted_model, n=coherence_n)))
        else:
            if coherence_type == "u_mass" and model == "stm" and not use_fit:
                from .shared.coherence import semantic_coherence

                coh_val = float(np.mean(semantic_coherence(fitted_model, ref_docs, n=coherence_n)))
                coh_label = "semcoh"
            elif coherence_type == "u_mass" and hasattr(fitted_model, "coherence"):
                coh_val = float(np.mean(fitted_model.coherence(coherence_n)))
            else:
                from .shared.coherence import coherence

                topics = [list(words) for words in fitted_model.top_words(coherence_n)]
                coh_val = float(np.mean(
                    coherence(topics, ref_docs, coherence_type=base_ct, topn=coherence_n)
                ))
            excl_val = _mean_exclusivity(fitted_model.topic_word, coherence_n)
        row = {
            "k": k,
            "coherence": coh_val,
            "coherence_metric": coh_label,
            "exclusivity": excl_val,
        }
        if stratified:
            row["polarization"] = float(np.mean(topic_polarization(fitted_model)))
        if hasattr(fitted_model, "transform"):
            try:
                from .shared.inspect import check_residuals

                residual = check_residuals(fitted_model, ref_docs)
                row["dispersion"] = float(residual.dispersion)
                row["dispersion_pvalue"] = float(residual.pvalue)
            except Exception as exc:
                warnings.warn(
                    "search_k: dispersion skipped (%s: %s)" % (type(exc).__name__, exc),
                    UserWarning,
                    stacklevel=3,
                )
        if hasattr(fitted_model, "reconstruction_error"):
            row["reconstruction_error"] = float(fitted_model.reconstruction_error)
        if criteria:
            phi = np.asarray(fitted_model.topic_word, dtype=np.float64)
            if phi.ndim == 3:
                phi = phi.mean(axis=1)
            if float(phi.min()) >= 0.0:
                for criterion in criteria:
                    row[criterion] = _extra_criterion(criterion, phi)
        if held_out is not None:
            row["perplexity"] = _heldout_perplexity(fitted_model, held_out, fit_seed)
        return row

    seeds = [seed + offset for offset in range(int(num_seeds))]
    tasks = [(k, fit_seed) for k in ks for fit_seed in seeds]
    n_ref_docs = len(ref_docs)
    n_ref_tokens = sum(len(d) for d in ref_docs)
    bytes_per_task = max(
        1,
        n_ref_tokens * 24 + n_ref_docs * max(ks) * 32,
    )
    workers = _resolve_workers(
        n_jobs, len(tasks), bytes_per_task=bytes_per_task, memory_limit=memory_limit
    )
    from .shared.progress import resolve_progress, report
    reporter = resolve_progress(progress, "search_k")
    total = len(tasks)
    report(reporter, 0, total)
    if workers == 1:
        fitted = []
        for index, (k, fit_seed) in enumerate(tasks, 1):
            fitted.append(_fit_row(k, fit_seed))
            report(reporter, index, total)
    else:
        import contextlib
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from .shared.runtime import blas_threads, blas_threads_per_worker

        fitted = [None] * total
        pool_guard = (
            blas_threads(blas_threads_per_worker(workers))
            if workers > 1 else contextlib.nullcontext()
        )
        with pool_guard:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = {
                    pool.submit(_fit_row, k, fit_seed): index
                    for index, (k, fit_seed) in enumerate(tasks)
                }
                done = 0
                for future in as_completed(pending):
                    fitted[pending[future]] = future.result()
                    done += 1
                    report(reporter, done, total)
    if len(seeds) == 1:
        return SearchKResult(fitted)
    return _aggregate_over_seeds(ks, seeds, tasks, fitted)


def quality_frontier(model, *, n=10, texts=None, coherence_type="u_mass", plot=False):
    """Per-topic coherence, exclusivity, and mean prevalence."""
    from .shared.coherence import coherence, exclusivity

    phi = np.asarray(model.topic_word, dtype=np.float64)
    if phi.ndim == 3:
        phi = phi.mean(axis=1)
    theta = np.asarray(model.doc_topic, dtype=np.float64)
    if texts is not None and coherence_type != "u_mass":
        coh = np.asarray(coherence(model, texts, coherence_type=coherence_type, topn=n))
    else:
        if texts is None and coherence_type != "u_mass":
            warnings.warn(
                "quality_frontier: coherence_type=%r needs texts; falling back to "
                "u_mass, which is on a different scale." % (coherence_type,),
                stacklevel=2,
            )
        coh = np.asarray(model.coherence(n))
    data = {
        "topic": np.arange(phi.shape[0]),
        "coherence": coh,
        "exclusivity": np.asarray(exclusivity(phi, n=n), dtype=np.float64),
        "prevalence": theta.mean(axis=0),
    }
    if not plot:
        return data
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError("plot=True requires matplotlib; install pytbci[viz]") from exc
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(data["coherence"], data["exclusivity"],
               s=40 + 360 * data["prevalence"] / max(data["prevalence"].max(), 1e-9))
    for topic in data["topic"]:
        ax.annotate(str(topic), (data["coherence"][topic], data["exclusivity"][topic]))
    ax.set_xlabel("coherence (%s)" % ("u_mass" if texts is None else coherence_type))
    ax.set_ylabel("exclusivity")
    return data, fig