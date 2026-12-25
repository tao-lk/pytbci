"""Tests for the bundled gadarian dataset."""

from __future__ import annotations

import pandas as pd

import tbci
from tbci.shared import datasets


def test_load_gadarian_dataframe():
    df = datasets.load_gadarian()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 341
    for col in ("MetaID", "treatment", "pid_rep", "open.ended.response"):
        assert col in df.columns


def test_load_gadarian_as_bunch_uniform_df():
    b = datasets.load_gadarian(as_bunch=True)
    assert isinstance(b, datasets.Bunch)
    assert isinstance(b.df, pd.DataFrame)
    assert len(b.df) == 341


def test_load_gadarian_return_path():
    path = datasets.load_gadarian(return_path=True)
    assert path.exists()
    assert path.name == "gadarian.csv"


def test_load_gadarian_checksum():
    path = datasets.load_gadarian(return_path=True)
    expected = datasets._REGISTRY["gadarian"]["sha256"]
    assert datasets._sha256(path) == expected


def test_gadarian_feeds_from_dataframe_and_fits():
    df = datasets.load_gadarian()
    corpus = tbci.from_dataframe(
        df,
        text_col="open.ended.response",
        stopwords=tbci.shared.stopwords.ENGLISH_STOPWORDS,
        min_doc_freq=2,
    )
    model = tbci.LDA(num_topics=4, seed=1)
    model.fit(corpus, iters=20)
    assert model.topic_word.shape[0] == 4