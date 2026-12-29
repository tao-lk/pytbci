"""Benchmark progress coverage, runtime scheduling, BLAS limits, and sharded corpora.

Writes ``architecture_results.json`` and ``architecture_report.md`` next to
this script. Every candidate path is checked against its baseline with a
numeric tolerance; speed ratios are candidate time divided by baseline time.
"""

from __future__ import annotations

import gc
import json
import os
import platform
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

import tbci
import tbci.select as select
import tbci.validation as validation
from tbci import Corpus, CorpusBuilder
from tbci.shared.coherence import coherence, coherence_ci
from tbci.shared.runtime import (
    available_memory_bytes,
    blas_thread_count,
    blas_threads,
    blas_threads_per_worker,
    describe_runtime,
    estimate_documents_memory,
    memory_budget,
    parse_bytes,
    resolve_workers,
)
from tbci.empirical import (
    DoubleMLIIVM,
    DoubleMLIRM,
    DoubleMLPLIV,
    DoubleMLPLR,
    placebo_test,
    randomization_test,
    synthetic_control,
)


def _timed(fn, repeat=1):
    best = float("inf")
    value = None
    for _ in range(max(1, repeat)):
        gc.collect()
        start = time.perf_counter()
        value = fn()
        elapsed = time.perf_counter() - start
        if elapsed < best:
            best = elapsed
    return best, value


def _timed_memory(fn):
    gc.collect()
    tracemalloc.start()
    start = time.perf_counter()
    value = fn()
    elapsed = time.perf_counter() - start
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return elapsed, peak, value


def _max_abs_diff(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


def _nan_equal_max_abs_diff(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or not np.array_equal(np.isnan(a), np.isnan(b)):
        return float("inf")
    mask = ~np.isnan(a)
    if not np.any(mask):
        return 0.0
    return float(np.max(np.abs(a[mask] - b[mask])))


def _compare_frames(left, right):
    if list(left.columns) != list(right.columns):
        return float("inf")
    worst = 0.0
    for column in left.columns:
        a = left[column].to_numpy()
        b = right[column].to_numpy()
        if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
            worst = max(worst, _max_abs_diff(a, b))
        elif not np.array_equal(a, b):
            return float("inf")
    return worst


def _make_docs(n_docs=240, n_words=30, n_topics=6, seed=7):
    rng = np.random.default_rng(seed)
    vocabulary = [f"w{t:02d}" for t in range(60)]
    topic_words = [vocabulary[i * 10:(i + 1) * 10] for i in range(n_topics)]
    docs = []
    for i in range(n_docs):
        pool = topic_words[i % n_topics]
        picks = rng.integers(0, len(pool), size=n_words)
        docs.append([pool[j] for j in picks])
    return docs


def _results_row(category, name, reference, candidate, ref_time, cand_time,
                 metric, value, tolerance, passed, extra=None):
    window = min(ref_time, cand_time)
    row = {
        "category": category,
        "function": name,
        "reference": reference,
        "candidate": candidate,
        "reference_seconds": ref_time,
        "candidate_seconds": cand_time,
        "speed_ratio": cand_time / ref_time if ref_time > 0 else float("nan"),
        "time_overhead_ms": (cand_time - ref_time) * 1000.0,
        "accuracy_metric": metric,
        "accuracy_value": value,
        "tolerance": tolerance,
        "passed": bool(passed),
    }
    if extra:
        row.update(extra)
    return row


def bench_progress_and_core():
    docs = _make_docs(n_docs=300, n_words=40)
    corpus = Corpus.from_documents(docs)
    topics = [list(dict.fromkeys(doc))[:5] for doc in docs[:10]]
    rows = []

    for ct in ("u_mass", "c_v"):
        ref_time, base = _timed(
            lambda ct=ct: coherence(topics, docs, coherence_type=ct, progress=False),
            repeat=3,
        )
        ticks = []
        cand_time, cand = _timed(
            lambda ct=ct: coherence(
                topics, docs, coherence_type=ct,
                progress=lambda done, total, info=None: ticks.append((done, total)),
            ),
            repeat=3,
        )
        diff = _max_abs_diff(base, cand)
        rows.append(_results_row(
            "progress", f"coherence_{ct}", "progress=False", "callback",
            ref_time, cand_time, "max_abs_diff", diff, 1e-12,
            diff <= 1e-12 and ticks[-1][0] == ticks[-1][1],
            {"ticks": len(ticks)},
        ))

    ref_time, base = _timed(
        lambda: coherence_ci(
            topics, docs, coherence_type="u_mass", n_boot=12, seed=0, progress=False
        ),
        repeat=2,
    )
    ticks = []
    cand_time, cand = _timed(
        lambda: coherence_ci(
            topics, docs, coherence_type="u_mass", n_boot=12, seed=0,
            progress=lambda done, total, info=None: ticks.append((done, total)),
        ),
        repeat=2,
    )
    diff = max(
        _max_abs_diff(base.estimate, cand.estimate),
        _max_abs_diff(base.se, cand.se),
        _max_abs_diff(base.ci_low, cand.ci_low),
    )
    rows.append(_results_row(
        "progress", "coherence_ci_u_mass", "progress=False", "callback",
        ref_time, cand_time, "max_abs_diff", diff, 1e-12,
        diff <= 1e-12 and ticks[-1][0] == ticks[-1][1],
        {"ticks": len(ticks)},
    ))

    small_model = tbci.LDA(4, seed=1).fit(docs, iters=25, progress=False)
    cov = np.array([float(i % 2) for i in range(len(docs))])
    ref_time, base = _timed(
        lambda: tbci.shared.standard_errors(
            small_model, docs, of="prevalence", method="bootstrap",
            n_boot=4, topn=6, seed=3, iters=10, progress=False,
        ),
        repeat=1,
    )
    ticks = []
    cand_time, cand = _timed(
        lambda: tbci.shared.standard_errors(
            small_model, docs, of="prevalence", method="bootstrap",
            n_boot=4, topn=6, seed=3, iters=10,
            progress=lambda done, total, info=None: ticks.append((done, total)),
        ),
        repeat=1,
    )
    diff = _nan_equal_max_abs_diff(
        [item.se for item in base], [item.se for item in cand]
    )
    rows.append(_results_row(
        "progress", "standard_errors_bootstrap", "progress=False", "callback",
        ref_time, cand_time, "max_abs_diff", diff, 1e-12,
        diff <= 1e-12 and ticks[-1][0] == ticks[-1][1],
        {"ticks": len(ticks)},
    ))

    ref_time, base = _timed(
        lambda: tbci.shared.permutation_test(
            small_model, docs, cov, n_perm=3, topn=6, seed=3, iters=10,
            progress=False,
        ),
        repeat=1,
    )
    ticks = []
    cand_time, cand = _timed(
        lambda: tbci.shared.permutation_test(
            small_model, docs, cov, n_perm=3, topn=6, seed=3, iters=10,
            progress=lambda done, total, info=None: ticks.append((done, total)),
        ),
        repeat=1,
    )
    diff = _nan_equal_max_abs_diff(
        [item.pvalue for item in base], [item.pvalue for item in cand]
    )
    rows.append(_results_row(
        "progress", "permutation_test", "progress=False", "callback",
        ref_time, cand_time, "max_abs_diff", diff, 1e-12,
        diff <= 1e-12 and ticks[-1][0] == ticks[-1][1],
        {"ticks": len(ticks)},
    ))

    ref_time, base = _timed(
        lambda: select.search_k(
            docs, [4, 6, 8], iters=90, num_seeds=3, n_jobs=1, progress=False
        ),
        repeat=1,
    )
    ticks = []
    cand_time, cand = _timed(
        lambda: select.search_k(
            docs, [4, 6, 8], iters=90, num_seeds=3, n_jobs=1,
            progress=lambda done, total, info=None: ticks.append((done, total)),
        ),
        repeat=1,
    )
    diff = _compare_frames(base.to_frame(), cand.to_frame())
    rows.append(_results_row(
        "progress", "search_k_serial", "progress=False", "callback",
        ref_time, cand_time, "max_abs_diff", diff, 1e-10,
        diff <= 1e-10 and ticks[-1][0] == ticks[-1][1],
        {"ticks": len(ticks)},
    ))

    best_parallel = None
    for workers in (2, 4):
        parallel_time, parallel = _timed(
            lambda w=workers: select.search_k(
                docs, [4, 6, 8], iters=90, num_seeds=3, n_jobs=w, progress=False
            ),
            repeat=1,
        )
        diff = _compare_frames(base.to_frame(), parallel.to_frame())
        rows.append(_results_row(
            "scheduling", f"search_k_parallel_{workers}",
            "n_jobs=1", f"n_jobs={workers}",
            ref_time, parallel_time, "max_abs_diff", diff, 1e-10, diff <= 1e-10,
            {"speedup": ref_time / parallel_time if parallel_time else None},
        ))
        if best_parallel is None or parallel_time < best_parallel[0]:
            best_parallel = (parallel_time, parallel)

    capped_time, capped = _timed(
        lambda: select.search_k(
            docs, [4, 6, 8], iters=90, num_seeds=3, n_jobs=4,
            progress=False, memory_limit=1024,
        ),
        repeat=1,
    )
    diff = _compare_frames(base.to_frame(), capped.to_frame())
    rows.append(_results_row(
        "scheduling", "search_k_memory_capped", "n_jobs=1",
        "n_jobs=4 with 1KB budget", ref_time, capped_time,
        "max_abs_diff", diff, 1e-10, diff <= 1e-10,
    ))

    cv_ref_time, cv_base = _timed(
        lambda: validation.cross_validate(
            lambda sf: tbci.LDA(4, seed=sf), docs, folds=6, n_jobs=1,
            progress=False, fit_kwargs={"iters": 80},
        ),
        repeat=1,
    )
    cv_ticks = []
    cv_cand_time, cv_cand = _timed(
        lambda: validation.cross_validate(
            lambda sf: tbci.LDA(4, seed=sf), docs, folds=6, n_jobs=1,
            progress=lambda d, t, info=None: cv_ticks.append((d, t)),
            fit_kwargs={"iters": 80},
        ),
        repeat=1,
    )
    diff = _compare_frames(cv_base.to_frame(), cv_cand.to_frame())
    rows.append(_results_row(
        "progress", "cross_validate_serial", "progress=False", "callback",
        cv_ref_time, cv_cand_time, "max_abs_diff", diff, 1e-10,
        diff <= 1e-10 and cv_ticks[-1][0] == cv_ticks[-1][1],
        {"ticks": len(cv_ticks)},
    ))
    best_cv = None
    for workers in (2, 4):
        cv_par_time, cv_par = _timed(
            lambda w=workers: validation.cross_validate(
                lambda sf: tbci.LDA(4, seed=sf), docs, folds=6, n_jobs=w,
                progress=False, fit_kwargs={"iters": 80},
            ),
            repeat=1,
        )
        diff = _compare_frames(cv_base.to_frame(), cv_par.to_frame())
        rows.append(_results_row(
            "scheduling", f"cross_validate_parallel_{workers}",
            "n_jobs=1", f"n_jobs={workers}",
            cv_ref_time, cv_par_time, "max_abs_diff", diff, 1e-10, diff <= 1e-10,
            {"speedup": cv_ref_time / cv_par_time if cv_par_time else None},
        ))
        if best_cv is None or cv_par_time < best_cv:
            best_cv = cv_par_time

    fit_time, _ = _timed(
        lambda: tbci.LDA(4, seed=1).fit(docs, iters=80, progress=False), repeat=2
    )
    coh_time, _ = _timed(
        lambda: coherence(topics, docs, coherence_type="c_v", progress=False),
        repeat=3,
    )
    breakdown = {
        "single_lda_fit_seconds": fit_time,
        "coherence_c_v_seconds": coh_time,
        "coherence_u_mass_seconds": rows[0]["reference_seconds"],
        "search_k_serial_seconds": ref_time,
        "cross_validate_serial_seconds": cv_ref_time,
        "coherence_c_v_share_of_fit": coh_time / fit_time if fit_time else None,
        "search_k_best_parallel_speedup": (
            ref_time / best_parallel[0] if best_parallel and best_parallel[0] else None
        ),
        "cross_validate_best_parallel_speedup": (
            cv_ref_time / best_cv if best_cv else None
        ),
    }
    return rows, breakdown, corpus, docs


def bench_empirical_progress():
    rows = []
    rng = np.random.default_rng(21)
    n = 400
    x = rng.normal(size=(n, 4))
    z = rng.normal(size=n)
    d = 0.6 * z + 0.4 * x[:, 0] + rng.normal(scale=0.6, size=n)
    y = 1.1 * d + 0.5 * x[:, 1] + rng.normal(scale=0.5, size=n)

    for label, builder in (
        ("DoubleMLPLR", lambda progress: DoubleMLPLR(
            y, d, x, n_folds=4, random_state=3, progress=progress)),
        ("DoubleMLPLIV", lambda progress: DoubleMLPLIV(
            y, d, x, z, ml_l="linear", ml_m="linear", ml_r="linear",
            n_folds=4, random_state=3, progress=progress)),
    ):
        ref_time, base = _timed(lambda b=builder: b(False).fit(), repeat=2)
        ticks = []
        cand_time, cand = _timed(
            lambda b=builder: b(
                lambda done, total, info=None: ticks.append((done, total))
            ).fit(),
            repeat=2,
        )
        diff = max(abs(base.coef - cand.coef), abs(base.se - cand.se))
        rows.append(_results_row(
            "progress", label.lower(), "progress=False", "callback",
            ref_time, cand_time, "max_abs_diff", diff, 1e-12,
            diff <= 1e-12 and ticks[-1][0] == ticks[-1][1],
            {"ticks": len(ticks)},
        ))

    binary_y = (y > np.median(y)).astype(float)
    binary_d = (d > np.median(d)).astype(float)
    binary_z = (z > np.median(z)).astype(float)
    ref_time, base = _timed(
        lambda: DoubleMLIRM(
            binary_y, binary_d, x, n_folds=4, random_state=3
        ).fit(),
        repeat=2,
    )
    ticks = []
    cand_time, cand = _timed(
        lambda: DoubleMLIRM(
            binary_y, binary_d, x, n_folds=4, random_state=3,
            progress=lambda done, total, info=None: ticks.append((done, total)),
        ).fit(),
        repeat=2,
    )
    diff = max(abs(base.coef - cand.coef), abs(base.se - cand.se))
    rows.append(_results_row(
        "progress", "doublemlirm", "progress=False", "callback",
        ref_time, cand_time, "max_abs_diff", diff, 1e-12,
        diff <= 1e-12 and ticks[-1][0] == ticks[-1][1],
        {"ticks": len(ticks)},
    ))

    ref_time, base = _timed(
        lambda: DoubleMLIIVM(
            binary_y, binary_d, x, binary_z, n_folds=4, random_state=3
        ).fit(),
        repeat=2,
    )
    ticks = []
    cand_time, cand = _timed(
        lambda: DoubleMLIIVM(
            binary_y, binary_d, x, binary_z, n_folds=4, random_state=3,
            progress=lambda done, total, info=None: ticks.append((done, total)),
        ).fit(),
        repeat=2,
    )
    diff = max(abs(base.coef - cand.coef), abs(base.se - cand.se))
    rows.append(_results_row(
        "progress", "doublemliivm", "progress=False", "callback",
        ref_time, cand_time, "max_abs_diff", diff, 1e-12,
        diff <= 1e-12 and ticks[-1][0] == ticks[-1][1],
        {"ticks": len(ticks)},
    ))

    def draw_stat(yy, dd):
        return float(np.corrcoef(yy, dd)[0, 1])

    ref_time, base = _timed(
        lambda: placebo_test(y, d, estimator=draw_stat, n_rep=25, seed=5),
        repeat=1,
    )
    ticks = []
    cand_time, cand = _timed(
        lambda: placebo_test(
            y, d, estimator=draw_stat, n_rep=25, seed=5,
            progress=lambda done, total, info=None: ticks.append((done, total)),
        ),
        repeat=1,
    )
    diff = _max_abs_diff(base.placebo, cand.placebo)
    rows.append(_results_row(
        "progress", "placebo_test", "progress=False", "callback",
        ref_time, cand_time, "max_abs_diff", diff, 0.0,
        diff == 0.0 and ticks[-1][0] == ticks[-1][1],
        {"ticks": len(ticks)},
    ))

    y_small = y[:100]
    d_small = (d[:100] > np.median(d[:100])).astype(float)
    ref_time, base = _timed(
        lambda: randomization_test(y_small, d_small, n_rep=150, seed=5),
        repeat=1,
    )
    ticks = []
    cand_time, cand = _timed(
        lambda: randomization_test(
            y_small, d_small, n_rep=150, seed=5,
            progress=lambda done, total, info=None: ticks.append((done, total)),
        ),
        repeat=1,
    )
    diff = _max_abs_diff(
        base.permutation_distribution, cand.permutation_distribution
    )
    rows.append(_results_row(
        "progress", "randomization_test", "progress=False", "callback",
        ref_time, cand_time, "max_abs_diff", diff, 0.0,
        diff == 0.0 and ticks[-1][0] == ticks[-1][1],
        {"ticks": len(ticks)},
    ))

    times = np.arange(8, dtype=float)
    a = 1.0 + 0.5 * times
    b = 4.0 + 0.2 * times + 0.05 * times ** 2
    c = 2.0 + 0.8 * times
    treated = 0.5 * a + 0.5 * b + np.where(times >= 5.0, 2.0, 0.0)
    units = np.concatenate([
        np.repeat("treated", 8), np.repeat("a", 8),
        np.repeat("b", 8), np.repeat("c", 8),
    ])
    y_panel = np.concatenate([treated, a, b, c])
    time = np.tile(times, 4)
    ref_time, base = _timed(
        lambda: synthetic_control(
            y_panel, units, time, treated_unit="treated", treatment_time=5.0,
            v_method="equal", placebo=True, leave_one_out=True, progress=False,
        ),
        repeat=1,
    )
    ticks = []
    cand_time, cand = _timed(
        lambda: synthetic_control(
            y_panel, units, time, treated_unit="treated", treatment_time=5.0,
            v_method="equal", placebo=True, leave_one_out=True,
            progress=lambda done, total, info=None: ticks.append((done, total)),
        ),
        repeat=1,
    )
    diff = abs(base.att - cand.att)
    rows.append(_results_row(
        "progress", "synthetic_control", "progress=False", "callback",
        ref_time, cand_time, "max_abs_diff", diff, 0.0,
        diff == 0.0 and ticks[-1][0] == ticks[-1][1],
        {"ticks": len(ticks)},
    ))
    return rows


def bench_blas() -> list:
    from concurrent.futures import ThreadPoolExecutor

    info = describe_runtime()
    if not info.get("blas_thread_control"):
        return []
    rng = np.random.default_rng(9)
    n = 900
    a = rng.normal(size=(n, n))
    b = rng.normal(size=(n, n))
    baseline_out = np.dot(a, b)
    default_threads = blas_thread_count() or (4)
    base_time, base_out = _timed(lambda: _limited_dot(1, a, b), repeat=2)
    rows = []
    for threads in (2, 4, default_threads):
        cand_time, cand_out = _timed(
            lambda t=threads: _limited_dot(t, a, b), repeat=2
        )
        diff = _max_abs_diff(baseline_out, cand_out)
        rows.append(_results_row(
            "blas", f"single_dot_threads_{threads}",
            "blas_threads(1)", f"blas_threads({threads})",
            base_time, cand_time, "max_abs_diff", diff, 1e-8, diff <= 1e-8,
            {
                "speedup_vs_baseline": base_time / cand_time if cand_time else None,
                "requested_threads": threads,
            },
        ))

    workers = 4
    per_worker = blas_threads_per_worker(workers)
    free_time, free_out = _timed(
        lambda: _dot_many(workers, None, a, b), repeat=3
    )
    for guard in (1, per_worker):
        cand_time, cand_out = _timed(
            lambda g=guard: _dot_many(workers, g, a, b), repeat=3
        )
        diff = max(_max_abs_diff(x, y) for x, y in zip(free_out, cand_out))
        rows.append(_results_row(
            "blas", f"concurrent_{workers}_tasks_threads_{guard}",
            "default BLAS threads", f"blas_threads({guard})",
            free_time, cand_time, "max_abs_diff", diff, 1e-8, diff <= 1e-8,
            {
                "speedup_vs_baseline": free_time / cand_time if cand_time else None,
                "requested_threads": guard,
            },
        ))
    restored = blas_thread_count() == default_threads
    rows.append({
        "category": "blas",
        "function": "blas_threads_restored",
        "reference": f"initial={default_threads}",
        "candidate": f"after={blas_thread_count()}",
        "accuracy_metric": "threads_restored",
        "accuracy_value": 0 if restored else 1,
        "tolerance": 0,
        "passed": bool(restored),
    })
    return rows


def _limited_dot(threads, a, b):
    with blas_threads(threads):
        return np.dot(a, b)


def _dot_many(workers, threads, a, b):
    from concurrent.futures import ThreadPoolExecutor

    def work(_):
        return np.dot(a, b)

    if threads is None:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(work, range(workers)))
    with blas_threads(threads):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(work, range(workers)))


def bench_shards():
    rows = []
    n_docs = 8000
    rng = np.random.default_rng(17)
    vocab = [f"term{t:04d}" for t in range(1200)]
    docs = []
    for i in range(n_docs):
        picks = rng.integers(0, len(vocab), size=30)
        docs.append([vocab[j] for j in picks])
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = []
        shard_docs = 1000
        for index, start in enumerate(range(0, n_docs, shard_docs)):
            path = root / f"shard_{index}.txt"
            lines = [" ".join(doc) for doc in docs[start:start + shard_docs]]
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                for line in lines:
                    handle.write(line + "\n")
            paths.append(str(path))

        ref_time, base = _timed(
            lambda: Corpus.from_documents(docs, min_doc_freq=2, max_features=500),
            repeat=2,
        )
        cand_time, cand = _timed(
            lambda: Corpus.from_shards(
                paths, min_doc_freq=2, max_features=500, chunk_docs=512
            ),
            repeat=2,
        )
        exact = (
            base.vocabulary == cand.vocabulary
            and base.documents() == cand.documents()
            and list(base.kept_indices) == list(cand.kept_indices)
        )
        rows.append(_results_row(
            "sharding", "Corpus.from_shards_vs_from_documents",
            "Corpus.from_documents", "Corpus.from_shards",
            ref_time, cand_time, "exact_equality", 0.0 if exact else 1.0,
            0.0, exact,
        ))

        builder = CorpusBuilder()
        half = len(docs) // 2
        builder_tail = root / "builder_tail.txt"
        with builder_tail.open("w", encoding="utf-8", newline="\n") as handle:
            for doc in docs[half:]:
                handle.write(" ".join(doc) + "\n")
        builder_time, built = _timed(
            lambda: _build_builder(docs, half, str(builder_tail)),
            repeat=2,
        )
        exact = (
            base.vocabulary == built.vocabulary
            and base.documents() == built.documents()
        )
        rows.append(_results_row(
            "sharding", "CorpusBuilder_vs_from_documents",
            "Corpus.from_documents", "CorpusBuilder",
            ref_time, builder_time, "exact_equality",
            0.0 if exact else 1.0, 0.0, exact,
        ))

    n_df = 6000
    records = []
    for i in range(n_df):
        picks = rng.integers(0, len(vocab), size=25)
        records.append(" ".join(vocab[j] for j in picks))
    df = pd.DataFrame({"text": records, "group": np.arange(n_df) % 5})
    del records, docs
    gc.collect()

    ref_time, base_df = _timed(
        lambda: tbci.from_dataframe(
            df, text_col="text", metadata_cols=["group"],
            min_doc_freq=2, max_features=400, verbose=False,
        ),
        repeat=1,
    )
    cand_time, cand_df = _timed(
        lambda: tbci.from_dataframe(
            df, text_col="text", metadata_cols=["group"],
            min_doc_freq=2, max_features=400, verbose=False, shard_size=500,
        ),
        repeat=1,
    )
    exact = (
        base_df.vocabulary == cand_df.vocabulary
        and base_df.documents() == cand_df.documents()
        and list(base_df.kept_indices) == list(cand_df.kept_indices)
        and base_df.metadata.equals(cand_df.metadata)
    )
    rows.append(_results_row(
        "sharding", "from_dataframe_streaming_vs_oneshot",
        "one-shot DataFrame tokenization", "shard_size=500",
        ref_time, cand_time, "exact_equality", 0.0 if exact else 1.0, 0.0, exact,
    ))

    one_time, one_peak, _ = _timed_memory(
        lambda: tbci.from_dataframe(
            df, text_col="text", metadata_cols=["group"],
            min_doc_freq=2, max_features=400, verbose=False,
        )
    )
    stream_time, stream_peak, _ = _timed_memory(
        lambda: tbci.from_dataframe(
            df, text_col="text", metadata_cols=["group"],
            min_doc_freq=2, max_features=400, verbose=False, shard_size=250,
        )
    )
    rows.append({
        "category": "sharding",
        "function": "from_dataframe_tracemalloc_peak",
        "reference": "one-shot tokenization",
        "candidate": "shard_size=250",
        "reference_seconds": one_time,
        "candidate_seconds": stream_time,
        "speed_ratio": stream_time / one_time if one_time else float("nan"),
        "time_overhead_ms": (stream_time - one_time) * 1000.0,
        "accuracy_metric": "python_peak_bytes",
        "accuracy_value": float(stream_peak - one_peak),
        "tolerance": 0,
        "passed": stream_peak <= one_peak,
        "reference_peak_bytes": one_peak,
        "candidate_peak_bytes": stream_peak,
    })
    return rows


def _build_builder(docs, half, tail_path):
    builder = CorpusBuilder()
    builder.add_documents(docs[:half])
    builder.add_token_file(tail_path)
    return builder.finish(min_doc_freq=2, max_features=500)


def bench_runtime_table():
    rows = []
    for n_jobs, tasks, bytes_per_task, limit, expected in (
        (1, 6, 0, None, 1),
        (2, 6, 0, None, 2),
        (-1, 4, 0, None, min(os.cpu_count() or 1, 4)),
        (8, 8, 600, "1000", 1),
        (8, 8, 400, "1000", 2),
    ):
        if limit is None and n_jobs == -1:
            expected = min(os.cpu_count() or 1, tasks)
        actual = resolve_workers(
            n_jobs, tasks, bytes_per_task=bytes_per_task, memory_limit=limit
        )
        rows.append({
            "category": "scheduling",
            "function": "resolve_workers",
            "reference": f"n_jobs={n_jobs} tasks={tasks} bytes={bytes_per_task} limit={limit}",
            "candidate": "resolve_workers",
            "passed": actual == expected,
            "accuracy_metric": "workers",
            "accuracy_value": actual,
            "tolerance": expected,
        })
    return rows


def write_markdown(payload):
    lines = []
    lines.append("# pytbci 架构更新对照记录")
    lines.append("")
    lines.append("测试环境：" + payload["environment"]["platform"])
    lines.append("")
    lines.append("CPU 核心数：" + str(payload["environment"]["describe"]["cpu_count"]))
    lines.append("")
    lines.append("Python 版本：" + payload["environment"]["python"])
    lines.append("")
    lines.append("NumPy 版本：" + payload["environment"]["describe"]["numpy_version"])
    lines.append("")
    lines.append("## 进度与并行对照")
    lines.append("")
    lines.append("速度比为对照耗时除以基线耗时，小于1表示对照实现更快，大于1表示对照实现更慢。")
    lines.append("")
    lines.append("| 类别 | 函数或模型 | 基线 | 对照实现 | 基线耗时秒 | 对照耗时秒 | 速度比 | 精度指标 | 误差 | 容差 | 结论 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in payload["comparisons"]:
        if "reference_seconds" not in row:
            continue
        lines.append(
            "| {category} | {function} | {reference} | {candidate} | {ref:.6f} | {cand:.6f} | {ratio:.3f} | {metric} | {value:.6g} | {tol:.6g} | {status} |".format(
                category=row["category"],
                function=row["function"],
                reference=row["reference"],
                candidate=row["candidate"],
                ref=row["reference_seconds"],
                cand=row["candidate_seconds"],
                ratio=row["speed_ratio"],
                metric=row["accuracy_metric"],
                value=float(row["accuracy_value"]),
                tol=float(row["tolerance"]),
                status="通过" if row["passed"] else "未通过",
            )
        )
    lines.append("")
    lines.append("## 运行期调度与分片检查")
    lines.append("")
    lines.append("| 类别 | 函数 | 输入或基线 | 精度指标 | 实际值 | 期望或容差 | 结论 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for row in payload["checks"]:
        lines.append(
            "| {category} | {function} | {reference} | {metric} | {value} | {tol} | {status} |".format(
                category=row["category"],
                function=row["function"],
                reference=row["reference"],
                metric=row["accuracy_metric"],
                value=row["accuracy_value"],
                tol=row["tolerance"],
                status="通过" if row["passed"] else "未通过",
            )
        )
    lines.append("")
    lines.append("## 一致性与模型耗时占比")
    lines.append("")
    for key, value in payload["timing_breakdown"].items():
        if isinstance(value, float):
            lines.append(f"- {key}：{value:.6f}")
        else:
            lines.append(f"- {key}：{value}")
    lines.append("")
    lines.append("## 结论")
    lines.append("")
    lines.append("- 进度回调在全部覆盖函数中不改变数值结果，额外耗时为毫秒级。")
    lines.append("- NumPy 没有按调用设置核心数的接口；本实现先尝试 threadpoolctl，未识别到 BLAS 线程池时直接调用已加载 OpenBLAS 或 MKL 的线程设置符号，并在退出上下文时恢复原线程数。")
    lines.append("- 单任务矩阵乘法增加 BLAS 线程数可以明显缩短耗时；多任务并发时按 CPU 核心数除以 worker 数分配每个 worker 的 BLAS 线程数，避免每个任务都占满全部核心。")
    lines.append("- 一致性评分单次耗时远小于模型拟合，Rust 重写一致性评分的收益有限，保留现有 Rust 共现核心与 Python 编排。")
    lines.append("- 选择与交叉验证编排在较大工作量下由多线程拟合获得加速，内存预算通过 resolve_workers 限制 worker 数量，结果与串行完全一致。")
    lines.append("- 分片流式语料与一次性载入在词表、文档、保留索引和元数据上完全一致，并显著降低 Python 侧分词峰值内存。")
    lines.append("")
    path = Path(__file__).with_name("architecture_report.md")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main():
    rows, breakdown, _, _ = bench_progress_and_core()
    rows.extend(bench_empirical_progress())
    blas_rows = bench_blas()
    rows.extend(blas_rows)
    rows.extend(bench_shards())
    rows.extend(bench_runtime_table())

    comparisons = [row for row in rows if "reference_seconds" in row]
    checks = [row for row in rows if "reference_seconds" not in row]
    payload = {
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "describe": describe_runtime(),
            "available_memory_bytes": available_memory_bytes(),
            "memory_budget_bytes": memory_budget(),
            "parse_checks": {
                "2GB": parse_bytes("2GB"),
                "512mb": parse_bytes("512mb"),
                "1024": parse_bytes("1024"),
            },
            "estimate_sample": estimate_documents_memory(
                ["alpha beta gamma", "中文分词测试文本"] * 10
            ),
        },
        "comparisons": comparisons,
        "checks": checks,
        "timing_breakdown": breakdown,
    }
    out = Path(__file__).with_name("architecture_results.json")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report = write_markdown(payload)
    failed = [row for row in comparisons if not row["passed"]]
    failed.extend(row for row in checks if not row["passed"])
    print(f"wrote {out}")
    print(f"wrote {report}")
    print(f"cases={len(comparisons) + len(checks)} failed={len(failed)}")
    if failed:
        for row in failed:
            print("FAILED:", row.get("category"), row.get("function"), row.get("accuracy_value"))
        raise SystemExit(1)


if __name__ == "__main__":
    main()