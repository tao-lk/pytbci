"""Tests for the bundled stopword lists (tbci.shared.stopwords.stopwords / stopword_languages)."""

from __future__ import annotations

import pytest

import tbci


def test_english_stopwords_unchanged():
    # The short curated default is stable (back-compat); it is NOT the iso list.
    assert isinstance(tbci.shared.stopwords.ENGLISH_STOPWORDS, frozenset)
    assert "the" in tbci.shared.stopwords.ENGLISH_STOPWORDS
    assert len(tbci.shared.stopwords.ENGLISH_STOPWORDS) == 115


def test_languages_listed():
    langs = tbci.shared.stopwords.stopword_languages()
    assert isinstance(langs, list)
    assert langs == sorted(langs)
    # a spread of families is present
    for code in ("en", "fr", "de", "es", "pt", "zh", "ar", "ru", "ja"):
        assert code in langs


def test_stopwords_by_code():
    fr = tbci.shared.stopwords.stopwords("fr")
    assert isinstance(fr, frozenset)
    assert "le" in fr and "et" in fr
    assert len(fr) > 100


def test_stopwords_by_name_and_case_insensitive():
    assert tbci.shared.stopwords.stopwords("french") == tbci.shared.stopwords.stopwords("fr")
    assert tbci.shared.stopwords.stopwords("German") == tbci.shared.stopwords.stopwords("de")
    assert tbci.shared.stopwords.stopwords(" Spanish ") == tbci.shared.stopwords.stopwords("es")


def test_iso_english_is_larger_than_default():
    # stopwords("en") is the comprehensive iso list; ENGLISH_STOPWORDS is the
    # short default. They are different objects with different sizes.
    assert len(tbci.shared.stopwords.stopwords("en")) > len(tbci.shared.stopwords.ENGLISH_STOPWORDS)


def test_unknown_language_raises_with_available_codes():
    with pytest.raises(ValueError, match="no bundled stopword list"):
        tbci.shared.stopwords.stopwords("klingon")
    try:
        tbci.shared.stopwords.stopwords("xx")
    except ValueError as e:
        assert "en" in str(e) and "fr" in str(e)  # lists the available codes


def test_plugs_into_corpus_builder():
    docs = [
        "le chat et le chien mangent",
        "la planete et la lune brillent",
    ] * 10
    tokenized = [tbci.tokenize(t, stopwords=tbci.shared.stopwords.stopwords("fr")) for t in docs]
    flat = {w for d in tokenized for w in d}
    # French function words dropped; content words kept.
    assert "le" not in flat and "et" not in flat and "la" not in flat
    assert "chat" in flat and "planete" in flat


def test_sentiment_stopwords_keep_negation_and_intensifiers():
    # issue #733 Tier 1: the default list strips negation, which silently inverts
    # a sentiment study. SENTIMENT_STOPWORDS retains it.
    ss = tbci.shared.stopwords.SENTIMENT_STOPWORDS
    for w in ["not", "no", "very", "too", "but", "however"]:
        assert w in tbci.shared.stopwords.ENGLISH_STOPWORDS  # default strips it
        assert w not in ss                     # sentiment-safe keeps it
    # but ordinary function words are still dropped
    for w in ["the", "and", "of", "is", "with"]:
        assert w in ss
    # it is a strict subset of the default
    assert ss < tbci.shared.stopwords.ENGLISH_STOPWORDS
