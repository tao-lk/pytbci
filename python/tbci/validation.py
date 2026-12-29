"""Reproducible document-level cross-validation for topic and response models.

The fold builder is the single leakage guard: train and test indices are disjoint
and nonempty, tied timestamps stay on one side of a temporal split, and grouped
folds never split a group. ``cross_validate`` refits a fresh model per fold via a
factory, scores held-out documents, and returns per-fold plus aggregate metrics for
:class:`tbci.viz.CrossValidationPlot`.
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["Folds", "make_folds", "CrossValResult", "cross_validate"]


@dataclass
class Folds:
    """A reproducible set of train/test document splits."""

    splits: list
    strategy: str
    seed: int
    fold_seeds: list
    oof_mask: np.ndarray
    n_docs: int
    window: Any = None
    groups_hash: Any = None
    times_hash: Any = None

    def __len__(self):
        return len(self.splits)

    def __iter__(self):
        return iter(self.splits)

    def __getitem__(self, index):
        return self.splits[index]

    def __repr__(self):
        return (
            "Folds(strategy=%r, folds=%d, n_docs=%d, tested=%d/%d)"
            % (self.strategy, len(self.splits), self.n_docs,
               int(self.oof_mask.sum()), self.n_docs)
        )


def _hash_array(array):
    if array is None:
        return None
    arr = np.asarray(array)
    raw = repr(arr.tolist()).encode("utf-8") + str(arr.shape).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def _derive_fold_seeds(seed, count):
    sequence = np.random.SeedSequence(int(seed))
    children = sequence.spawn(count)
    seeds = [int(child.generate_state(1, dtype=np.uint32)[0]) for child in children]
    return sequence, seeds


def _validate_split(train, test, n_docs):
    for name, indices in (("train", train), ("test", test)):
        if indices.dtype != np.int64:
            raise ValueError("%s indices must be int64, got %s" % (name, indices.dtype))
        if indices.size == 0:
            raise ValueError("a fold has an empty %s set" % name)
        if indices.min() < 0 or indices.max() >= n_docs:
            raise ValueError("%s index out of bounds [0, %d)" % (name, n_docs))
        if np.unique(indices).size != indices.size:
            raise ValueError("duplicate indices within a fold %s set" % name)
    if np.intersect1d(train, test).size:
        raise ValueError("train and test indices overlap")


def _validate_folds_obj(fold_obj, n_docs):
    if not isinstance(fold_obj, Folds):
        raise TypeError("folds must be a Folds object or an integer")
    if fold_obj.n_docs != n_docs:
        raise ValueError(
            "prebuilt Folds is for %d docs, got %d" % (fold_obj.n_docs, n_docs)
        )
    for split in fold_obj.splits:
        if len(split) != 2:
            raise ValueError("each fold must be a (train_idx, test_idx) pair")
        _validate_split(split[0], split[1], n_docs)
    expected = np.zeros(n_docs, dtype=bool)
    expected[np.unique(np.concatenate([test for _, test in fold_obj.splits]))] = True
    if not np.array_equal(np.asarray(fold_obj.oof_mask, dtype=bool), expected):
        raise ValueError("Folds.oof_mask does not match the union of test indices")


def _make_kfold(n_docs, folds, rng):
    perm = rng.permutation(n_docs)
    test_blocks = np.array_split(perm, folds)
    splits = []
    for block in test_blocks:
        test = np.sort(block).astype(np.int64)
        train = np.setdiff1d(np.arange(n_docs, dtype=np.int64), test, assume_unique=False)
        splits.append((train, test))
    return splits


def _make_grouped(n_docs, folds, groups, rng):
    groups = np.asarray(groups)
    if groups.shape[0] != n_docs:
        raise ValueError("groups has length %d, expected %d" % (groups.shape[0], n_docs))
    missing = np.array([
        group is None or (isinstance(group, float) and np.isnan(group))
        for group in groups
    ])
    if missing.any():
        raise ValueError("%d documents have a missing group id" % int(missing.sum()))
    uniq, counts = np.unique(groups, return_counts=True)
    if uniq.size < folds:
        raise ValueError(
            "grouped CV needs at least folds=%d distinct groups, got %d"
            % (folds, uniq.size)
        )
    order = np.argsort(-counts)
    bins = [[] for _ in range(folds)]
    bin_sizes = np.zeros(folds, dtype=np.int64)
    for group_index in order:
        target = int(np.argmin(bin_sizes))
        bins[target].append(uniq[group_index])
        bin_sizes[target] += counts[group_index]
    if (bin_sizes == 0).any():
        biggest = uniq[order[0]]
        raise ValueError(
            "cannot build %d group-disjoint folds: group %r holds %d/%d documents, "
            "leaving an empty fold. Reduce folds or merge groups."
            % (folds, biggest, counts[order[0]], n_docs)
        )
    balanced = n_docs / float(folds)
    if bin_sizes.max() > 2.0 * balanced:
        biggest = uniq[order[0]]
        warnings.warn(
            "grouped folds are imbalanced: the largest test fold holds %d docs vs "
            "a balanced ~%.0f (group %r alone is %d/%d)."
            % (int(bin_sizes.max()), balanced, biggest, counts[order[0]], n_docs),
            stacklevel=2,
        )
    all_idx = np.arange(n_docs, dtype=np.int64)
    splits = []
    for bucket in bins:
        test_mask = np.isin(groups, bucket)
        split = (all_idx[~test_mask], all_idx[test_mask])
        splits.append(split)
    return splits


def _make_temporal(n_docs, folds, times, window):
    times = np.asarray(times)
    if times.shape[0] != n_docs:
        raise ValueError("times has length %d, expected %d" % (times.shape[0], n_docs))
    if times.dtype.kind == "f" and np.isnan(times).any():
        raise ValueError("%d documents have a missing (NaN) timestamp" % int(np.isnan(times).sum()))
    order = np.argsort(times, kind="stable")
    sorted_times = times[order]
    boundaries = np.flatnonzero(sorted_times[1:] != sorted_times[:-1]) + 1
    tie_starts = np.concatenate(([0], boundaries))
    tie_ends = np.concatenate((boundaries, [n_docs]))
    n_ties = tie_starts.size
    if n_ties < folds + 1:
        raise ValueError(
            "temporal CV with folds=%d needs at least %d distinct timestamps, got %d"
            % (folds, folds + 1, n_ties)
        )
    block_of_tie = np.array_split(np.arange(n_ties), folds + 1)

    def tie_block_positions(tie_ids):
        lo = tie_starts[tie_ids[0]]
        hi = tie_ends[tie_ids[-1]]
        return lo, hi

    splits = []
    for fold in range(1, folds + 1):
        test_lo, test_hi = tie_block_positions(block_of_tie[fold])
        if window is None:
            train_lo = 0
        else:
            first_train_block = max(0, fold - int(window))
            train_lo, _ = tie_block_positions(block_of_tie[first_train_block])
        train_hi = test_lo
        train = np.sort(order[train_lo:train_hi]).astype(np.int64)
        test = np.sort(order[test_lo:test_hi]).astype(np.int64)
        if train.size and times[train].max() >= times[test].min():
            raise ValueError(
                "temporal split would place a shared timestamp in both train and test"
            )
        splits.append((train, test))
    test_sizes = np.array([test.size for _, test in splits])
    balanced = n_docs / float(folds + 1)
    if test_sizes.max() > 3.0 * balanced:
        warnings.warn(
            "temporal folds are imbalanced: a tied-timestamp block gives a test fold "
            "of %d docs vs a balanced ~%.0f." % (int(test_sizes.max()), balanced),
            stacklevel=2,
        )
    return splits


def make_folds(n_docs, *, strategy="kfold", folds=5, groups=None, times=None,
               window=None, seed=13):
    """Build a reproducible :class:`Folds` split for ``n_docs`` documents."""
    if not isinstance(n_docs, (int, np.integer)) or n_docs < 2:
        raise ValueError("n_docs must be an int >= 2, got %r" % (n_docs,))
    if not isinstance(folds, (int, np.integer)) or folds < 2:
        raise ValueError("folds must be an int >= 2, got %r" % (folds,))
    if folds > n_docs:
        raise ValueError("folds=%d exceeds n_docs=%d" % (folds, n_docs))
    sequence, fold_seeds = _derive_fold_seeds(seed, folds)
    rng = np.random.default_rng(sequence)
    if strategy == "kfold":
        splits = _make_kfold(n_docs, folds, rng)
    elif strategy == "grouped":
        if groups is None:
            raise ValueError("strategy='grouped' requires groups=")
        splits = _make_grouped(n_docs, folds, groups, rng)
    elif strategy == "temporal":
        if times is None:
            raise ValueError("strategy='temporal' requires times=")
        splits = _make_temporal(n_docs, folds, times, window)
    else:
        raise ValueError(
            "unknown strategy %r; use 'kfold', 'grouped', or 'temporal'" % (strategy,)
        )
    for train, test in splits:
        _validate_split(train, test, n_docs)
    tested = np.concatenate([test for _, test in splits])
    if strategy in ("kfold", "grouped"):
        if np.unique(tested).size != n_docs or tested.size != n_docs:
            raise ValueError(
                "%s folds must test every document exactly once (covered %d/%d)"
                % (strategy, np.unique(tested).size, n_docs)
            )
    oof_mask = np.zeros(n_docs, dtype=bool)
    oof_mask[np.unique(tested)] = True
    return Folds(
        splits=splits, strategy=strategy, seed=int(seed), fold_seeds=fold_seeds,
        oof_mask=oof_mask, n_docs=int(n_docs), window=window,
        groups_hash=_hash_array(groups), times_hash=_hash_array(times),
    )


@dataclass
class CrossValResult:
    """Per-fold and aggregate cross-validation metrics."""

    per_fold: list
    aggregate: dict
    folds: Folds
    vocab: str = "per_fold"
    kind: str = "topic"
    stability: Any = None
    covariate_stability: Any = None
    oof_predictions: Any = None
    oof_std: Any = None
    scored_mask: Any = None
    calibration_table: Any = None

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self.per_fold)

    def covariate_stability_frame(self):
        if self.covariate_stability is None:
            return None
        import pandas as pd

        rows = [
            {"feature": name, **stat}
            for name, stat in self.covariate_stability["per_feature"].items()
        ]
        return pd.DataFrame(rows)

    def summary(self):
        if self.kind == "supervised":
            agg = self.aggregate
            count = int(self.scored_mask.sum()) if self.scored_mask is not None else 0
            lines = [
                "cross_validate (supervised): %d folds, strategy=%s, %d out-of-fold predictions"
                % (len(self.per_fold), self.folds.strategy, count),
                "  RMSE (pooled): %.4g   MAE: %.4g   R2: %.4g"
                % (agg.get("rmse_pooled", float("nan")),
                   agg.get("mae_pooled", float("nan")),
                   agg.get("r2_pooled", float("nan"))),
            ]
            if "rmse_macro" in agg:
                macro = agg["rmse_macro"]
                lines.append(
                    "  RMSE (per-fold): %.4g +/- %.4g over %d folds"
                    % (macro["mean"], macro["std"], macro["n_valid_folds"])
                )
            return "\n".join(lines)
        lines = [
            "cross_validate: %d folds, strategy=%s, vocab=%s"
            % (len(self.per_fold), self.folds.strategy, self.vocab)
        ]
        for metric, agg in self.aggregate.items():
            lines.append("  %s: %.4g +/- %.4g" % (metric, agg["mean"], agg["std"]))
        if self.stability is not None:
            lines.append(
                "  stability: %.4g +/- %.4g"
                % (self.stability["mean"], self.stability["std"])
            )
        if self.vocab == "per_fold":
            lines.append("  (perplexity is per-fold; vocabularies differ so it is not pooled)")
        return "\n".join(lines)

    def __repr__(self):
        return "CrossValResult(folds=%d, metrics=%s)" % (
            len(self.per_fold), list(self.aggregate)
        )


def _normalise_docs(docs):
    if hasattr(docs, "documents"):
        return [list(doc) for doc in docs.documents()]
    return [list(doc) for doc in docs]


def _topic_phi(model):
    phi = np.asarray(model.topic_word, dtype=np.float64)
    if phi.ndim == 3:
        phi = phi.mean(axis=1)
    return phi


def _top_topics(phi, vocabulary, topn):
    vocabulary = list(vocabulary)
    out = []
    for topic in range(phi.shape[0]):
        order = np.argsort(phi[topic])[::-1][:topn]
        out.append([vocabulary[int(index)] for index in order])
    return out


def _heldout_completion(model, test_docs, seed):
    """Document-completion held-out likelihood, splitting each test doc in two."""
    phi = _topic_phi(model)
    vocab = {word: index for index, word in enumerate(model.vocabulary)}
    est = []
    ev = []
    oov_dropped = 0
    for doc in test_docs:
        in_vocab = [word for word in doc if word in vocab]
        oov_dropped += len(doc) - len(in_vocab)
        if len(in_vocab) >= 2:
            est.append(in_vocab[0::2])
            ev.append(in_vocab[1::2])
    if not est:
        raise ValueError("no test document had at least two in-vocabulary tokens")
    if not hasattr(model, "transform"):
        raise ValueError("%s has no transform() for held-out scoring" % type(model).__name__)
    try:
        theta = np.asarray(model.transform(est, seed=seed), dtype=np.float64)
    except TypeError:
        theta = np.asarray(model.transform(est), dtype=np.float64)
    logp = 0.0
    n_tokens = 0
    for row, tokens in zip(theta, ev):
        ids = [vocab[word] for word in tokens if word in vocab]
        if not ids:
            continue
        probability = np.clip(row @ phi[:, ids], 1e-12, None)
        logp += float(np.log(probability).sum())
        n_tokens += len(ids)
    if n_tokens == 0:
        raise ValueError("no held-out token was in the fold vocabulary")
    return {
        "perplexity": float(np.exp(-logp / n_tokens)),
        "heldout_loglik": logp,
        "n_eval_tokens": n_tokens,
        "n_scored_docs": len(est),
        "oov_dropped": int(oov_dropped),
    }


def _fold_quality(model, train_docs, coherence_type, topn):
    out = {}
    phi = _topic_phi(model)
    vocabulary = getattr(model, "vocabulary", None)
    if vocabulary is None:
        return out
    topics = _top_topics(phi, vocabulary, topn)
    try:
        from .shared.coherence import coherence

        out["coherence"] = float(np.mean(
            coherence(topics, train_docs, coherence_type=coherence_type, topn=topn)
        ))
    except Exception as exc:
        warnings.warn("fold coherence dropped (%s)" % exc, stacklevel=3)
    try:
        from .shared.coherence import exclusivity

        out["exclusivity"] = float(np.mean(exclusivity(phi, n=topn)))
    except Exception as exc:
        warnings.warn("fold exclusivity dropped (%s)" % exc, stacklevel=3)
    return out


def _macro_metrics(per_fold, keys):
    aggregate = {}
    for key in keys:
        values = np.array([
            row[key] for row in per_fold
            if isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool)
            and np.isfinite(row[key])
        ], dtype=np.float64)
        if values.size:
            aggregate[key] = {
                "mean": float(values.mean()),
                "std": float(values.std()),
                "se": float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else float("nan"),
            }
    return aggregate


def _calibration_table(pred, obs, bins=10):
    import pandas as pd

    if pred.size < 2:
        return None, float("nan"), float("nan")
    order = np.argsort(pred, kind="stable")
    pred_sorted = pred[order]
    obs_sorted = obs[order]
    n_bins = max(2, min(int(bins), pred.size))
    edges = np.linspace(0, pred.size, n_bins + 1, dtype=int)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        rows.append({
            "mean_pred": float(pred_sorted[lo:hi].mean()),
            "mean_obs": float(obs_sorted[lo:hi].mean()),
            "n": int(hi - lo),
        })
    table = pd.DataFrame(rows)
    if table.empty or float(np.var(pred)) == 0.0:
        slope, intercept = float("nan"), float("nan")
    else:
        slope, intercept = np.polyfit(pred, obs, 1)
        slope, intercept = float(slope), float(intercept)
    return table, slope, intercept


def _fit_predict_fold(factory, seed_fold, train_docs, test_docs, y, train_idx,
                      test_idx, cov, vocab, fixed_corpus, fit_kwargs):
    from ._tbci import Corpus

    model = factory(seed_fold)
    name = type(model).__name__
    if vocab == "per_fold":
        train_corpus = Corpus.from_documents(train_docs)
    else:
        train_corpus = fixed_corpus.transform(train_docs)
    train_keep = np.asarray(train_corpus.kept_indices, dtype=np.int64)
    y_train = y[train_idx[train_keep]]
    fit_cov = {key: value[train_idx][train_keep] for key, value in cov.items()}
    if not hasattr(model, "predict"):
        raise ValueError(
            "%s has no predict(); the supervised out-of-fold path needs a response "
            "model such as SupervisedLDA. For unsupervised evaluation omit y=." % name
        )
    model.fit(train_corpus, y_train, **fit_cov, **fit_kwargs)
    test_corpus = train_corpus.transform(test_docs)
    test_keep = np.asarray(test_corpus.kept_indices, dtype=np.int64)
    destination = test_idx[test_keep]
    out = model.predict(test_corpus, return_std=True)
    yhat, std = out
    yhat = np.asarray(yhat, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    if not (len(yhat) == len(std) == len(destination)):
        raise ValueError(
            "supervised fold length mismatch: %d predictions for %d surviving test docs"
            % (len(yhat), len(destination))
        )
    y_test = y[destination]
    record = {
        "model_class": name,
        "n_train": int(train_idx.size),
        "n_oof": int(destination.size),
        "yhat_std": float(np.std(yhat)) if yhat.size else float("nan"),
    }
    if destination.size >= 1:
        record["rmse"] = float(np.sqrt(np.mean((y_test - yhat) ** 2)))
        record["mae"] = float(np.mean(np.abs(y_test - yhat)))
        ss_res = float(np.sum((y_test - yhat) ** 2))
        ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
        record["r2"] = float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot
    else:
        record["rmse"] = record["mae"] = record["r2"] = float("nan")
    return destination, yhat, std, record


def _fold_workers(n_jobs, doc_lists, n_jobs_total, memory_limit=None):
    from .shared.runtime import resolve_workers

    tokens = sum(len(d) for d in doc_lists)
    bytes_per_fold = max(1, tokens * 24 + len(doc_lists) * 32)
    return resolve_workers(
        n_jobs, n_jobs_total, bytes_per_task=bytes_per_fold,
        memory_limit=memory_limit,
    )


def _supervised_cv(factory, doc_lists, y, cov, fold_obj, vocab, fixed_corpus,
                   fit_kwargs, n_jobs, progress=None, memory_limit=None):
    n_docs = len(doc_lists)
    oof_pred = np.full(n_docs, np.nan)
    oof_std = np.full(n_docs, np.nan)
    jobs = [
        (seed_fold, [doc_lists[i] for i in train_idx], [doc_lists[i] for i in test_idx],
         train_idx, test_idx)
        for (train_idx, test_idx), seed_fold in zip(fold_obj.splits, fold_obj.fold_seeds)
    ]

    def run(job):
        seed_fold, train_docs, test_docs, train_idx, test_idx = job
        return _fit_predict_fold(
            factory, seed_fold, train_docs, test_docs, y, train_idx, test_idx,
            cov, vocab, fixed_corpus, fit_kwargs,
        )

    from .shared.progress import resolve_progress, report
    reporter = resolve_progress(progress, "cross_validate")
    total = len(jobs)
    report(reporter, 0, total)
    workers = _fold_workers(n_jobs, doc_lists, total, memory_limit=memory_limit)
    if workers > 1:
        import contextlib
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from .shared.runtime import blas_threads, blas_threads_per_worker

        results = [None] * total
        pool_guard = (
            blas_threads(blas_threads_per_worker(workers))
            if workers > 1 else contextlib.nullcontext()
        )
        with pool_guard:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = {pool.submit(run, job): i for i, job in enumerate(jobs)}
                done = 0
                for future in as_completed(pending):
                    results[pending[future]] = future.result()
                    done += 1
                    report(reporter, done, total)
    else:
        results = []
        for index, job in enumerate(jobs, 1):
            results.append(run(job))
            report(reporter, index, total)

    per_fold = []
    for fold_index, (destination, yhat, std, record) in enumerate(results):
        oof_pred[destination] = yhat
        oof_std[destination] = std
        per_fold.append({
            "fold": fold_index,
            "seed_fold": int(fold_obj.fold_seeds[fold_index]),
            **record,
        })
    scored_mask = ~np.isnan(oof_pred)
    if scored_mask.sum() < 2:
        raise ValueError("fewer than two out-of-fold predictions survived vocabulary pruning")
    pred = oof_pred[scored_mask]
    obs = y[scored_mask]
    table, slope, intercept = _calibration_table(pred, obs)
    ss_res = float(np.sum((obs - pred) ** 2))
    ss_tot = float(np.sum((obs - obs.mean()) ** 2))
    aggregate = {
        "rmse_pooled": float(np.sqrt(np.mean((obs - pred) ** 2))),
        "mae_pooled": float(np.mean(np.abs(obs - pred))),
        "r2_pooled": float("nan") if ss_tot == 0 else 1.0 - ss_res / ss_tot,
        "calibration_slope": slope,
        "calibration_intercept": intercept,
    }
    rmse_vals = np.array(
        [row["rmse"] for row in per_fold if np.isfinite(row.get("rmse", float("nan")))],
        dtype=np.float64,
    )
    r2_vals = np.array(
        [row["r2"] for row in per_fold if np.isfinite(row.get("r2", float("nan")))],
        dtype=np.float64,
    )
    if rmse_vals.size:
        aggregate["rmse_macro"] = {
            "mean": float(rmse_vals.mean()),
            "std": float(rmse_vals.std()),
            "n_valid_folds": int(rmse_vals.size),
        }
    if r2_vals.size:
        aggregate["r2_macro"] = {
            "mean": float(r2_vals.mean()),
            "std": float(r2_vals.std()),
            "n_valid_folds": int(r2_vals.size),
        }
    dropped = int(fold_obj.oof_mask.sum() - scored_mask.sum())
    if dropped > 0:
        warnings.warn(
            "%d tested documents were dropped from out-of-fold scoring because they "
            "were empty after per-fold vocabulary pruning." % dropped,
            stacklevel=3,
        )
    return CrossValResult(
        per_fold=per_fold, aggregate=aggregate, folds=fold_obj, vocab=vocab,
        kind="supervised", oof_predictions=oof_pred, oof_std=oof_std,
        scored_mask=scored_mask, calibration_table=table,
    )


def cross_validate(factory, docs, *, y=None, covariates=None, folds=5,
                   strategy="kfold", groups=None, times=None, window=None,
                   vocab="per_fold", seed=13, fit_kwargs=None,
                   coherence_type="c_v", topn=10, n_jobs=1,
                   fit_fn=None, score_fn=None, preprocessing=None, progress=None,
                   memory_limit=None):
    """Cross-validate a topic model or a supervised response model.

    ``factory(seed_fold)`` must return a fresh unfitted model. Without ``y`` the
    result reports held-out perplexity plus fold coherence and exclusivity; with
    ``y`` it runs the out-of-fold regression path and returns predictive metrics
    plus a calibration table. ``fit_fn`` / ``score_fn`` provide a custom topic path.
    """
    del preprocessing
    if fit_fn is not None and score_fn is None:
        raise ValueError("fit_fn requires a matching score_fn")
    if score_fn is not None and fit_fn is None:
        raise ValueError("score_fn requires a matching fit_fn")
    if y is not None and (fit_fn is not None or score_fn is not None):
        raise ValueError("the supervised path does not use fit_fn/score_fn")
    if vocab not in ("per_fold", "fixed"):
        raise ValueError("vocab must be 'per_fold' or 'fixed'")

    doc_lists = _normalise_docs(docs)
    n_docs = len(doc_lists)
    if isinstance(folds, Folds):
        fold_obj = folds
        _validate_folds_obj(fold_obj, n_docs)
        if any(item is not None for item in (groups, times, window)) or strategy != "kfold":
            warnings.warn(
                "a prebuilt Folds was supplied; strategy/groups/times/window are ignored.",
                stacklevel=2,
            )
    else:
        fold_obj = make_folds(
            n_docs, strategy=strategy, folds=folds, groups=groups, times=times,
            window=window, seed=seed,
        )

    if covariates is None:
        cov = {}
    elif isinstance(covariates, dict):
        cov = {key: np.asarray(value) for key, value in covariates.items()}
    else:
        cov = {"prevalence": np.asarray(covariates)}
    for key, value in cov.items():
        if value.shape[0] != n_docs:
            raise ValueError(
                "covariate %r has length %d, expected n_docs=%d"
                % (key, value.shape[0], n_docs)
            )
    fit_kwargs = dict(fit_kwargs or {})
    for key in cov:
        if key in fit_kwargs:
            raise ValueError("covariate %r collides with a fit_kwargs key" % (key,))

    if y is not None:
        y = np.asarray(y, dtype=np.float64)
        if y.ndim != 1 or y.shape[0] != n_docs:
            raise ValueError(
                "y must be a 1-D array of length n_docs=%d (one value per document); got shape %s"
                % (n_docs, tuple(y.shape))
            )
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or inf; the response must be finite")

    from ._tbci import Corpus

    fixed_corpus = None
    if vocab == "fixed":
        warnings.warn(
            "vocab='fixed': the vocabulary is learned once on the full corpus, so "
            "test-fold word frequencies leak into feature selection.",
            stacklevel=2,
        )
        fixed_corpus = Corpus.from_documents(doc_lists)

    if y is not None:
        return _supervised_cv(
            factory, doc_lists, y, cov, fold_obj, vocab, fixed_corpus, fit_kwargs,
            n_jobs, progress=progress, memory_limit=memory_limit,
        )

    jobs = [
        (index, (train_idx, test_idx), seed_fold)
        for index, ((train_idx, test_idx), seed_fold)
        in enumerate(zip(fold_obj.splits, fold_obj.fold_seeds))
    ]
    from .shared.progress import resolve_progress, report
    reporter = resolve_progress(progress, "cross_validate")
    total = len(jobs)
    report(reporter, 0, total)

    def run(job):
        fold_index, (train_idx, test_idx), seed_fold = job
        train_docs = [doc_lists[i] for i in train_idx]
        test_docs = [doc_lists[i] for i in test_idx]
        record = {
            "fold": fold_index,
            "n_train": int(train_idx.size),
            "n_test": int(test_idx.size),
            "seed_fold": int(seed_fold),
        }
        if fit_fn is not None:
            model = fit_fn(train_docs, train_idx, seed_fold)
            record.update(score_fn(model, test_docs, test_idx, seed_fold) or {})
            return record
        model = factory(seed_fold)
        if vocab == "per_fold":
            train_corpus = Corpus.from_documents(train_docs)
        else:
            train_corpus = fixed_corpus.transform(train_docs)
        kept = np.asarray(train_corpus.kept_indices, dtype=np.int64)
        fit_cov = {key: value[train_idx][kept] for key, value in cov.items()}
        record["vocab_size"] = int(train_corpus.num_words)
        model.fit(train_corpus, **fit_cov, **fit_kwargs)
        try:
            record.update(_heldout_completion(model, test_docs, seed_fold))
        except Exception as exc:
            warnings.warn(
                "fold %d held-out perplexity dropped (%s: %s)"
                % (fold_index, type(exc).__name__, exc),
                stacklevel=3,
            )
        record.update(_fold_quality(model, train_docs, coherence_type, topn))
        return record

    workers = _fold_workers(n_jobs, doc_lists, total, memory_limit=memory_limit)
    if workers > 1:
        import contextlib
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from .shared.runtime import blas_threads, blas_threads_per_worker

        per_fold = [None] * total
        pool_guard = (
            blas_threads(blas_threads_per_worker(workers))
            if workers > 1 else contextlib.nullcontext()
        )
        with pool_guard:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = {pool.submit(run, job): i for i, job in enumerate(jobs)}
                done = 0
                for future in as_completed(pending):
                    per_fold[pending[future]] = future.result()
                    done += 1
                    report(reporter, done, total)
    else:
        per_fold = []
        for index, job in enumerate(jobs, 1):
            per_fold.append(run(job))
            report(reporter, index, total)

    aggregate = _macro_metrics(per_fold, ("perplexity", "coherence", "exclusivity"))
    return CrossValResult(
        per_fold=per_fold, aggregate=aggregate, folds=fold_obj, vocab=vocab, kind="topic"
    )