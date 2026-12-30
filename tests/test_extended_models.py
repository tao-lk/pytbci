"""Smoke and contract tests for the six extended topic models and torch backend."""

from __future__ import annotations

import sys

import numpy as np
import pytest

import tbci


DOCS = [
    ["alpha", "beta", "gamma"],
    ["alpha", "beta"],
    ["delta", "epsilon", "zeta"],
    ["delta", "epsilon"],
    ["eta", "theta", "iota"],
    ["eta", "theta"],
    ["alpha", "delta", "eta"],
    ["beta", "epsilon", "theta"],
]
TIMES = [0, 0, 0, 0, 1, 1, 1, 1]


@pytest.mark.parametrize(
    "name", ["MTM", "RollingLDA", "ECRTM", "TSCTM", "DecTM", "CFDTM"]
)
def test_extended_models_fit_shape_and_determinism(name):
    cls = getattr(tbci, name)
    kwargs = {"num_topics": 3, "seed": 17, "iters": 3}
    if name not in ("MTM", "RollingLDA"):
        kwargs.update({"hidden_size": 12, "batch_size": 4})
    fit_kwargs = {"times": TIMES} if name in ("RollingLDA", "CFDTM") else {}
    first = cls(**kwargs).fit(DOCS, **fit_kwargs)
    second = cls(**kwargs).fit(DOCS, **fit_kwargs)
    phi = np.asarray(first.topic_word)
    theta = np.asarray(first.doc_topic)
    assert phi.shape == (3, 9)
    assert theta.shape == (len(DOCS), 3)
    assert np.allclose(phi.sum(axis=1), 1.0)
    assert np.allclose(theta.sum(axis=1), 1.0)
    assert np.array_equal(phi, np.asarray(second.topic_word))
    assert np.array_equal(theta, np.asarray(second.doc_topic))
    mapped = np.asarray(first.transform(DOCS[:2]))
    assert mapped.shape == (2, 3)
    assert np.allclose(mapped.sum(axis=1), 1.0)
    assert len(first.top_words(3)) == 3


def test_rollinglda_chunk_info_and_cfdtm_dynamic_words():
    rolling = tbci.RollingLDA(num_topics=2, iters=2, seed=3).fit(
        DOCS, times=TIMES
    )
    info = rolling.chunk_info
    assert len(info) == 2
    assert info[0]["num_docs"] == 4
    assert info[1]["memory_docs"] > 0
    cfdtm = tbci.CFDTM(num_topics=2, iters=2, hidden_size=8, batch_size=4, seed=3).fit(
        DOCS, times=TIMES
    )
    over_time = np.asarray(cfdtm.topic_word_over_time)
    assert over_time.ndim == 3
    assert np.allclose(over_time.sum(axis=2), 1.0)


def test_extended_model_save_load(tmp_path):
    for name, kwargs in (
        ("MTM", {"num_topics": 2, "iters": 2}),
        ("ECRTM", {"num_topics": 2, "iters": 2, "hidden_size": 8, "batch_size": 4}),
    ):
        model = getattr(tbci, name)(seed=5, **kwargs).fit(DOCS)
        path = tmp_path / f"{name}.bin"
        model.save(str(path))
        loaded = getattr(tbci, name).load(str(path))
        assert np.allclose(
            np.asarray(loaded.topic_word), np.asarray(model.topic_word)
        )


def test_torch_backend_is_lazy_and_works_when_available():
    code = (
        "import sys, tbci\n"
        "assert 'torch' not in sys.modules\n"
        "m = tbci.ProdLDA(num_topics=2, hidden_size=8, batch_size=4, epochs=1, "
        "backend='torch', device='auto', seed=2).fit([['a','b'],['c','d']])\n"
        "assert m.settings['backend'] == 'torch'\n"
        "assert 'torch' in sys.modules\n"
    )
    import subprocess

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if result.returncode != 0 and "requires the optional dependency torch" in result.stderr:
        pytest.skip("torch is not installed in this environment")
    assert result.returncode == 0, result.stderr


def test_torch_backend_alignment_for_dynamic_model():
    pytest.importorskip("torch")
    model = tbci.CFDTM(
        num_topics=2,
        hidden_size=8,
        batch_size=4,
        epochs=1,
        backend="torch",
        device="auto",
        seed=2,
    ).fit(DOCS, times=TIMES)
    assert model.topic_word.shape == (2, 9)
    assert model.doc_topic.shape == (len(DOCS), 2)
    assert model.topic_word_over_time.shape[0] == 2