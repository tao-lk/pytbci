"""Tests for unified progress reporting, runtime scheduling, and sharded corpora."""

from __future__ import annotations

import io
import warnings

import numpy as np
import pandas as pd
import pytest

import tbci
from tbci import Corpus, CorpusBuilder
from tbci.shared.progress import ProgressBar, report, resolve_progress
from tbci.shared.runtime import (
    available_memory_bytes,
    blas_threads,
    describe_runtime,
    estimate_documents_memory,
    memory_budget,
    parse_bytes,
    resolve_workers,
)


def _docs():
    rng = np.random.default_rng(11)
    words_a = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta"]
    words_b = ["theta", "iota", "kappa", "lambda", "mu", "nu", "xi"]
    docs = []
    for i in range(30):
        pool = words_a if i % 2 == 0 else words_b
        picks = rng.choice(len(pool), size=8, replace=True)
        docs.append([pool[j] for j in picks])
    return docs


def _collect(ticks):
    def cb(done, total, info=None):
        ticks.append((int(done), int(total)))

    return cb


def _call_progress(ticks):
    return lambda done, total, info=None: ticks.append((int(done), int(total)))


def test_progress_contract_and_rendering():
    buf = io.StringIO()
    bar = tbci.progress("demo", stream=buf)
    assert isinstance(bar, ProgressBar)
    bar(0, 4)
    bar(2, 4)
    bar(4, 4)
    text = buf.getvalue()
    assert "demo" in text
    assert "4/4" in text
    assert "100%" in text
    assert text.endswith("\n")

    assert resolve_progress(False, "x") is None
    assert isinstance(resolve_progress(True, "x"), ProgressBar)
    ticks = []
    cb = _call_progress(ticks)
    assert resolve_progress(cb, "x") is cb
    report(cb, 3, 5)
    assert ticks == [(3, 5)]
    non_tty = io.StringIO()
    assert resolve_progress(None, "x", stream=non_tty) is None
    with pytest.raises(TypeError):
        resolve_progress("yes", "x")

    def broken(done, total, info=None):
        if done > 0:
            raise RuntimeError("callback failed")

    assert report(broken, 0, 10) is None
    assert report(broken, 1, 10) is None


def test_runtime_memory_and_worker_controls(monkeypatch):
    assert parse_bytes("2GB") == 2 * 1024 ** 3
    assert parse_bytes("512mb") == 512 * 1024 ** 2
    assert parse_bytes("1024") == 1024
    with pytest.raises(ValueError):
        parse_bytes("nope")
    with pytest.raises(ValueError):
        parse_bytes(True)

    assert memory_budget("1kb") == 1024
    monkeypatch.setenv("TBCI_MEMORY_LIMIT", "2kb")
    assert memory_budget() == 2048
    assert memory_budget("1kb") == 1024
    monkeypatch.delenv("TBCI_MEMORY_LIMIT", raising=False)

    cpus = tbci.shared.runtime.os.cpu_count() or 1
    assert resolve_workers(1, 8) == 1
    assert resolve_workers(3, 2) == 2
    assert resolve_workers(-1, 4) == min(cpus, 4)
    assert resolve_workers(0, 4) == min(cpus, 4)
    assert resolve_workers(8, 8, bytes_per_task=600, memory_limit=1000) == 1
    assert resolve_workers(8, 8, bytes_per_task=400, memory_limit=1000) == 2

    available = available_memory_bytes()
    assert available is None or available > 0
    info = describe_runtime()
    assert {"cpu_count", "available_memory_bytes", "memory_limit_bytes"} <= set(info)
    assert "blas_thread_control" in info

    measure = estimate_documents_memory(
        ["alpha beta gamma", "中文分词测试文本"] * 10
    )
    assert measure["raw_bytes"] > 0
    assert measure["tokens"] > 0
    assert measure["peak_bytes"] > measure["raw_bytes"]
    assert estimate_documents_memory([])["peak_bytes"] == 0

    try:
        import threadpoolctl
    except ImportError:
        assert blas_threads(1) is not None
        return
    from tbci.shared.runtime import blas_thread_count, blas_threads_per_worker

    assert blas_threads_per_worker(4) == max(1, cpus // 4)
    before_count = blas_thread_count()
    before = threadpoolctl.threadpool_info()
    if info["blas_thread_control"]:
        with blas_threads(1) as limited:
            assert limited is True
            if before_count is not None:
                assert blas_thread_count() == 1
            after = threadpoolctl.threadpool_info()
            for item in after:
                if "num_threads" in item:
                    assert item["num_threads"] == 1
    else:
        with blas_threads(1) as limited:
            assert limited is False
    if before_count is not None:
        assert blas_thread_count() == before_count
    restored = threadpoolctl.threadpool_info()
    assert [x.get("num_threads") for x in restored] == [
        x.get("num_threads") for x in before
    ]


def test_sharded_corpus_matches_one_shot(tmp_path):
    docs = _docs() + [[], ["alpha"], ["alpha", "beta", "beta"]]
    flat_variants = [
        {},
        {"min_doc_freq": 2},
        {"max_doc_fraction": 0.8},
        {"min_cf": 2},
        {"rm_top": 1},
        {"max_features": 5},
        {"stopwords": ["alpha"]},
        {"min_doc_freq": 2, "max_features": 6, "rm_top": 1},
    ]
    for params in flat_variants:
        expected = Corpus.from_documents(docs, **params)
        paths = []
        for shard_index, start in enumerate(range(0, len(docs), 5)):
            path = tmp_path / f"shard_{shard_index}.txt"
            lines = [" ".join(doc) for doc in docs[start:start + 5]]
            path.write_text("\n".join(lines), encoding="utf-8")
            paths.append(str(path))
        actual = Corpus.from_shards(paths, **params)
        assert actual.vocabulary == expected.vocabulary
        assert actual.documents() == expected.documents()
        assert list(actual.kept_indices) == list(expected.kept_indices)
        assert actual.num_docs == expected.num_docs
        assert actual.num_words == expected.num_words
        assert actual.total_tokens == expected.total_tokens
        np.testing.assert_array_equal(actual.doc_lengths, expected.doc_lengths)
        np.testing.assert_array_equal(actual.word_counts, expected.word_counts)

    fixed = ["beta", "missing", "alpha", "gamma"]
    expected = Corpus.from_documents(docs, vocabulary=fixed)
    paths = []
    for index, start in enumerate(range(0, len(docs), 7)):
        path = tmp_path / f"fixed_{index}.txt"
        path.write_text(
            "\n".join(" ".join(doc) for doc in docs[start:start + 7]),
            encoding="utf-8",
        )
        paths.append(str(path))
    actual = Corpus.from_shards(paths, vocabulary=fixed)
    assert actual.vocabulary == expected.vocabulary
    assert actual.documents() == expected.documents()
    with pytest.raises(ValueError):
        Corpus.from_shards(paths, vocabulary=fixed, min_doc_freq=2)


def test_corpus_builder_and_shard_progress(tmp_path):
    docs = _docs()
    ticks = []
    builder = CorpusBuilder()
    assert builder.num_documents == 0
    builder.add_documents(docs[:10])
    assert builder.num_documents == 10
    assert builder.num_tokens == sum(len(d) for d in docs[:10])
    path = tmp_path / "rest.txt"
    path.write_text(
        "\n".join(" ".join(doc) for doc in docs[10:]),
        encoding="utf-8",
    )
    builder.add_token_file(str(path), progress=_collect(ticks))
    assert ticks and ticks[0][0] >= 0 and ticks[-1][0] == ticks[-1][1]
    assert builder.num_documents == len(docs)
    corpus = builder.finish(min_doc_freq=2)
    expected = Corpus.from_documents(docs, min_doc_freq=2)
    assert corpus.vocabulary == expected.vocabulary
    assert corpus.documents() == expected.documents()
    with pytest.raises(ValueError):
        builder.finish()
    with pytest.raises(ValueError):
        builder.add_documents(docs[:1])

    shard_ticks = []
    shard_path = tmp_path / "one.txt"
    shard_path.write_text(
        "\n".join(" ".join(doc) for doc in docs),
        encoding="utf-8",
    )
    streamed = Corpus.from_shards(
        [str(shard_path)], progress=_collect(shard_ticks), chunk_docs=4
    )
    assert streamed.documents() == expected.documents()
    assert shard_ticks and shard_ticks[-1][0] == shard_ticks[-1][1]

    with pytest.raises(ValueError):
        Corpus.from_shards([])
    with pytest.raises(OSError):
        Corpus.from_shards([str(tmp_path / "missing.txt")])
    bad = tmp_path / "bad.txt"
    bad.write_text("alpha beta\n", encoding="utf-8")
    broken = CorpusBuilder()
    with pytest.raises(ValueError):
        broken.finish(min_doc_freq=5)


def test_from_dataframe_streaming_equivalence_and_progress():
    docs = _docs()
    df = pd.DataFrame({
        "text": [" ".join(doc) for doc in docs],
        "group": np.arange(len(docs)) % 3,
        "drop_me": ["x"] * len(docs),
    })
    df.loc[3, "text"] = "<a href=\"http://example.com/x.aspx\">alpha</a> beta"
    df.loc[7, "text"] = "alpha alpha"
    base = tbci.from_dataframe(
        df, text_col="text", metadata_cols=["group"],
        min_doc_freq=2, max_features=6, strip_html=True, verbose=False,
    )
    for kwargs in (
        {"shard_size": 1},
        {"shard_size": 4},
        {"memory_limit": 1},
        {"progress": False},
    ):
        if "progress" in kwargs:
            streamed = tbci.from_dataframe(
                df, text_col="text", metadata_cols=["group"],
                min_doc_freq=2, max_features=6, strip_html=True, **kwargs,
            )
        else:
            streamed = tbci.from_dataframe(
                df, text_col="text", metadata_cols=["group"],
                min_doc_freq=2, max_features=6, strip_html=True, verbose=False,
                **kwargs,
            )
        assert streamed.vocabulary == base.vocabulary
        assert streamed.documents() == base.documents()
        assert list(streamed.kept_indices) == list(base.kept_indices)
        pd.testing.assert_frame_equal(streamed.metadata, base.metadata)

    ticks = []
    counted = tbci.from_dataframe(
        df, text_col="text", shard_size=3, progress=_collect(ticks)
    )
    assert ticks and ticks[0][0] == 0 and ticks[-1][0] == ticks[-1][1]
    assert counted.documents() == tbci.from_dataframe(
        df, text_col="text", verbose=False
    ).documents()

    with pytest.raises(ValueError):
        tbci.from_dataframe(df, text_col="text", verbose=False, progress=False)
    with pytest.raises(ValueError):
        tbci.from_dataframe(df, text_col="text", shard_size=0)

    tick_ticks = []
    tbci.from_dataframe(
        df, text_col="text", custom_stopwords=["alpha"], domain_dict=["alpha beta"],
        progress=_collect(tick_ticks), shard_size=5,
    )
    assert tick_ticks and tick_ticks[-1][0] == tick_ticks[-1][1]

    custom_ticks = []
    custom = tbci.from_dataframe(
        df, text_col="text", tokenizer=lambda s: s.split()[:3],
        shard_size=4, progress=_collect(custom_ticks),
    )
    assert custom_ticks and custom_ticks[-1][0] == custom_ticks[-1][1]
    assert custom.documents() == tbci.from_dataframe(
        df, text_col="text", tokenizer=lambda s: s.split()[:3], verbose=False
    ).documents()

    with pytest.warns(UserWarning):
        tbci.from_dataframe(
            df, text_col="text", max_doc_fraction=0.5,
            shard_size=5, progress=False,
        )


def test_progress_hooks_select_validation_coherence():
    import tbci.select as select
    import tbci.validation as validation
    from tbci.shared.coherence import coherence, coherence_ci

    docs = _docs()
    topics = [
        ["alpha", "beta", "gamma"],
        ["theta", "iota", "kappa"],
    ]
    ticks = []
    score = coherence(topics, docs, coherence_type="u_mass", progress=_collect(ticks))
    assert ticks == [(0, 3), (1, 3), (2, 3), (3, 3)]
    assert np.all(np.isfinite(score))

    ci_ticks = []
    coherence_ci(
        topics, docs, coherence_type="u_mass", n_boot=4, seed=0,
        progress=_collect(ci_ticks),
    )
    assert ci_ticks[0] == (0, 5)
    assert ci_ticks[-1] == (5, 5)

    sel_ticks = []
    serial = select.search_k(
        docs, [2, 3], iters=15, num_seeds=2, n_jobs=1, progress=False,
        memory_limit="1GB",
    )
    parallel = select.search_k(
        docs, [2, 3], iters=15, num_seeds=2, n_jobs=2,
        progress=_collect(sel_ticks), memory_limit="1GB",
    )
    assert sel_ticks[0] == (0, 4)
    assert sel_ticks[-1] == (4, 4)
    pd.testing.assert_frame_equal(serial.to_frame(), parallel.to_frame())

    cv_ticks = []
    cv_serial = validation.cross_validate(
        lambda seed_fold: tbci.LDA(2, seed=seed_fold),
        docs, folds=3, n_jobs=1, progress=False, fit_kwargs={"iters": 15},
    )
    cv_parallel = validation.cross_validate(
        lambda seed_fold: tbci.LDA(2, seed=seed_fold),
        docs, folds=3, n_jobs=2, progress=_collect(cv_ticks),
        fit_kwargs={"iters": 15}, memory_limit="1GB",
    )
    assert cv_ticks[0] == (0, 3)
    assert cv_ticks[-1] == (3, 3)
    pd.testing.assert_frame_equal(cv_serial.to_frame(), cv_parallel.to_frame())


def test_progress_hooks_empirical_resampling():
    from tbci.empirical import (
        DoubleMLIRM,
        DoubleMLPLIV,
        DoubleMLPLR,
        placebo_test,
        randomization_test,
        synthetic_control,
    )

    rng = np.random.default_rng(3)
    n = 80
    x = rng.normal(size=(n, 3))
    z = rng.normal(size=n)
    d = 0.5 * z + 0.3 * x[:, 0] + rng.normal(scale=0.5, size=n)
    y = 1.0 * d + 0.4 * x[:, 1] + rng.normal(scale=0.4, size=n)

    plr_ticks = []
    base = DoubleMLPLR(y, d, x, n_folds=4, random_state=2).fit()
    with_ticks = DoubleMLPLR(
        y, d, x, n_folds=4, random_state=2, progress=_collect(plr_ticks)
    ).fit()
    assert base.coef == pytest.approx(with_ticks.coef, abs=1e-12)
    assert base.se == pytest.approx(with_ticks.se, abs=1e-12)
    assert plr_ticks[-1][0] == plr_ticks[-1][1] == 8

    pliv_ticks = []
    base = DoubleMLPLIV(
        y, d, x, z, ml_l="linear", ml_m="linear", ml_r="linear",
        n_folds=4, random_state=2,
    ).fit()
    with_ticks = DoubleMLPLIV(
        y, d, x, z, ml_l="linear", ml_m="linear", ml_r="linear",
        n_folds=4, random_state=2, progress=_collect(pliv_ticks),
    ).fit()
    assert base.coef == pytest.approx(with_ticks.coef, abs=1e-12)
    assert pliv_ticks[-1][0] == pliv_ticks[-1][1] == 12

    binary_y = (y > np.median(y)).astype(float)
    binary_d = (d > np.median(d)).astype(float)
    binary_z = (z > np.median(z)).astype(float)
    irm_ticks = []
    base = DoubleMLIRM(binary_y, binary_d, x, n_folds=4, random_state=2).fit()
    with_ticks = DoubleMLIRM(
        binary_y, binary_d, x, n_folds=4, random_state=2,
        progress=_collect(irm_ticks),
    ).fit()
    assert base.coef == pytest.approx(with_ticks.coef, abs=1e-12)
    assert irm_ticks[-1][0] == irm_ticks[-1][1] == 12

    p_ticks = []
    p_base = placebo_test(
        y, d, estimator=lambda yy, dd: np.corrcoef(yy, dd)[0, 1],
        n_rep=6, seed=1,
    )
    p_with = placebo_test(
        y, d, estimator=lambda yy, dd: np.corrcoef(yy, dd)[0, 1],
        n_rep=6, seed=1, progress=_collect(p_ticks),
    )
    assert np.array_equal(p_base.placebo, p_with.placebo)
    assert p_ticks[-1][0] == p_ticks[-1][1] == 6

    r_ticks = []
    r_base = randomization_test(
        y[:16], (d[:16] > np.median(d[:16])).astype(float), n_rep=8, seed=4,
    )
    r_with = randomization_test(
        y[:16], (d[:16] > np.median(d[:16])).astype(float), n_rep=8, seed=4,
        progress=_collect(r_ticks),
    )
    assert np.array_equal(
        r_base.permutation_distribution, r_with.permutation_distribution
    )
    assert r_ticks[-1][0] == r_ticks[-1][1] == 8

    exact_ticks = []
    exact = randomization_test(
        y[:10], (d[:10] > np.median(d[:10])).astype(float), exact=True,
        progress=_collect(exact_ticks),
    )
    assert exact_ticks[-1][0] == exact_ticks[-1][1]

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
    s_ticks = []
    res = synthetic_control(
        y_panel, units, time, treated_unit="treated", treatment_time=5.0,
        v_method="equal", placebo=True, leave_one_out=True,
        progress=_collect(s_ticks),
    )
    assert s_ticks[0][0] == 0
    assert s_ticks[-1][0] == s_ticks[-1][1] == 7
    assert np.isfinite(res.att)


def test_progress_hooks_standard_errors_and_permutation():
    docs = _docs()
    model = tbci.LDA(num_topics=3, seed=2).fit(docs, iters=10)
    cov = np.array([float(i % 2) for i in range(len(docs))])

    boot_ticks = []
    base = tbci.shared.standard_errors(
        model, docs, of="prevalence", method="bootstrap", n_boot=3,
        topn=5, seed=4, iters=5,
    )
    with_ticks = tbci.shared.standard_errors(
        model, docs, of="prevalence", method="bootstrap", n_boot=3,
        topn=5, seed=4, iters=5, progress=_collect(boot_ticks),
    )
    assert boot_ticks[0] == (0, 4)
    assert boot_ticks[-1] == (4, 4)
    np.testing.assert_allclose(
        [item.se for item in base], [item.se for item in with_ticks],
        rtol=0, atol=1e-12, equal_nan=True,
    )

    perm_ticks = []
    p_base = tbci.shared.permutation_test(
        model, docs, cov, n_perm=3, topn=5, seed=4, iters=5,
    )
    p_with = tbci.shared.permutation_test(
        model, docs, cov, n_perm=3, topn=5, seed=4, iters=5,
        progress=_collect(perm_ticks),
    )
    assert perm_ticks[0] == (0, 3)
    assert perm_ticks[-1] == (3, 3)
    np.testing.assert_allclose(
        [item.pvalue for item in p_base], [item.pvalue for item in p_with],
        rtol=0, atol=1e-12, equal_nan=True,
    )