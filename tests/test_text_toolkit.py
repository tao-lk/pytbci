"""Tests for merged stopwords, keep-word priority, and domain-dictionary tokenization."""

from __future__ import annotations

import pandas as pd
import pytest

import tbci
from tbci.shared.stopwords import (
    filter_stopwords,
    merged_stopwords,
    stopwords,
)
from tbci.shared.tokenization import Tokenizer


def test_merged_resource_contains_nltk_and_local_chinese_entries():
    assert "ain" in stopwords("en")
    assert "一下" in stopwords("zh")
    assert len(stopwords("en")) >= len(stopwords("en", merged=False))
    assert len(stopwords("zh")) > len(stopwords("zh", merged=False))


def test_merged_stopwords_unions_languages_and_keeps_priority():
    union = merged_stopwords(["en", "zh"])
    assert union == stopwords("en") | stopwords("zh")
    kept = merged_stopwords(["en", "zh"], keep_words={"ain", "一下"})
    assert "ain" not in kept and "一下" not in kept
    assert "the" in kept


def test_filter_stopwords_keep_wins_over_stopwords_and_custom():
    tokens = ["the", "policy", "however", "本文", "人工智能"]
    out = filter_stopwords(
        tokens,
        stopwords={"the", "policy", "however"},
        custom_stopwords={"本文"},
        keep_words={"policy", "however"},
    )
    assert out == ["policy", "however", "人工智能"]

    zh = filter_stopwords(
        ["一下", "政策文本", "的"], languages="zh", keep_words={"一下"}
    )
    assert zh == ["一下", "政策文本"]


def test_regex_tokenizer_domain_dictionary_and_priority():
    tok = Tokenizer(
        backend="regex",
        stopwords={"国务院", "发布"},
        custom_stopwords={"发布"},
        keep_words={"国务院"},
        domain_dict=["国务院", "人工智能", "政策"],
    )
    assert tok("国务院发布人工智能政策") == ["国务院", "人工智能", "政策"]


def test_tokenize_root_accepts_new_parameters():
    out = tbci.tokenize(
        "国务院发布人工智能政策",
        stopwords={"国务院", "发布"},
        custom_stopwords={"发布"},
        keep_words={"国务院"},
        domain_dict=["国务院", "人工智能", "政策"],
    )
    assert out == ["国务院", "人工智能", "政策"]


def test_custom_backend_and_stopword_filtering():
    tok = Tokenizer(
        backend=lambda text: text.split(),
        stopwords={"x"},
        custom_stopwords={"y"},
        keep_words={"x"},
    )
    assert tok("x y z") == ["x", "z"]


def test_jieba_backend_keeps_domain_term_intact():
    pytest.importorskip("jieba")
    term = "超域治理词"
    tok = Tokenizer(backend="jieba", domain_dict=[term])
    out = tok("推动" + term + "创新")
    assert term in out


def test_from_dataframe_threads_keep_custom_and_domain_params():
    df = pd.DataFrame({"text": ["国务院发布人工智能政策", "地方落实人工智能政策"]})
    corpus = tbci.from_dataframe(
        df,
        text_col="text",
        stopwords={"国务院", "发布"},
        custom_stopwords={"发布"},
        keep_words={"国务院"},
        domain_dict=["国务院", "人工智能", "政策"],
        min_doc_freq=1,
    )
    assert "国务院" in corpus.vocabulary
    assert "人工智能" in corpus.vocabulary
    assert "发布" not in corpus.vocabulary