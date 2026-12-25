"""Bundled and merged stopword lists plus language-neutral filtering helpers.

``ENGLISH_STOPWORDS`` is a small frozenset of common English function words that
rarely carry topic-modeling meaning. ``stopwords(language)`` serves the merged
stopword resource: stopwords-iso, NLTK stopword corpora when available at build
time, the project local stopwords-master Chinese lists, and jieba analyzer
stopwords when configured. Pass any list or language code to
:func:`filter_stopwords`, :func:`tbci.tokenize`, or the corpus builders::

    docs = [tbci.tokenize(t, stopwords="english") for t in texts]
    kept = tbci.shared.stopwords.filter_stopwords(
        tokens, stopwords="zh", keep_words={"人工智能"},
        custom_stopwords={"本文"},
    )

The filtering interface is independent of language and backend. ``keep_words``
always wins over ``stopwords`` and ``custom_stopwords``.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

_DATA = Path(__file__).parent / "_data"
_ISO_DATA = _DATA / "stopwords_iso.json"
_MERGED_DATA = _DATA / "stopwords_merged.json"

# ISO 639-1 codes and common English names accepted by stopwords().
_NAME_TO_CODE = {
    "albanian": "sq", "arabic": "ar", "azerbaijani": "az", "basque": "eu",
    "belarusian": "be", "bengali": "bn", "bulgarian": "bg", "catalan": "ca",
    "chinese": "zh", "croatian": "hr", "czech": "cs", "danish": "da",
    "dutch": "nl", "english": "en", "esperanto": "eo", "estonian": "et",
    "finnish": "fi", "french": "fr", "galician": "gl", "german": "de",
    "greek": "el", "gujarati": "gu", "hebrew": "he", "hindi": "hi",
    "hinglish": "hi", "hungarian": "hu", "indonesian": "id",
    "italian": "it", "japanese": "ja", "kazakh": "kk", "korean": "ko",
    "latin": "la", "latvian": "lv", "lithuanian": "lt", "malay": "ms",
    "marathi": "mr", "nepali": "ne", "norwegian": "no", "persian": "fa",
    "polish": "pl", "portuguese": "pt", "romanian": "ro", "russian": "ru",
    "slovak": "sk", "slovene": "sl", "slovenian": "sl", "somali": "so",
    "spanish": "es", "swahili": "sw", "swedish": "sv", "tagalog": "tl",
    "tajik": "tg", "tamil": "ta", "thai": "th", "turkish": "tr",
    "ukrainian": "uk", "urdu": "ur", "uzbek": "uz", "vietnamese": "vi",
}

_WORD_SPLIT = re.compile(r"[\s,，]+")


@lru_cache(maxsize=1)
def _load_iso() -> dict:
    with open(_ISO_DATA, encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def _load_merged() -> dict:
    path = _MERGED_DATA if _MERGED_DATA.exists() else _ISO_DATA
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _load() -> dict:
    return _load_merged()


@lru_cache(maxsize=None)
def stopwords(language: str, *, merged: bool = True) -> frozenset:
    """Return the bundled stopword list for ``language`` as a ``frozenset``.

    ``language`` is an ISO 639-1 code such as ``"fr"``, ``"de"``, ``"zh"`` or a
    common English name such as ``"french"``, ``"german"``, ``"chinese"``,
    case-insensitive. With ``merged=True`` the default, the list combines
    stopwords-iso with NLTK additions, the project local Chinese library, and
    jieba analyzer stopwords when present. Pass ``merged=False`` for the raw ISO
    list.

    Raises ``ValueError`` with the available codes if the language is unknown.
    """
    key = language.strip().lower()
    code = _NAME_TO_CODE.get(key, key)
    data = _load_merged() if merged else _load_iso()
    if code not in data:
        raise ValueError(
            f"no bundled stopword list for {language!r}. Available ISO 639-1 "
            f"codes: {', '.join(sorted(data))}. (Pass your own list for anything "
            f"not covered.)"
        )
    return frozenset(data[code])


def stopword_languages() -> list:
    """Sorted list of ISO 639-1 codes with a bundled :func:`stopwords` list."""
    return sorted(_load_merged())


_bundled_stopwords = stopwords


def _normalize_words(words, lowercase: bool = True) -> set:
    if words is None:
        return set()
    if isinstance(words, str):
        items = [w for w in _WORD_SPLIT.split(words) if w]
    else:
        items = [str(w) for w in words]
    if lowercase:
        return {w.lower() for w in items if w}
    return {w for w in items if w}


def _language_codes(languages) -> list:
    if languages is None:
        return []
    if isinstance(languages, str):
        return [languages]
    return list(languages)


def merged_stopwords(languages=None, *, custom_stopwords=None,
                     keep_words=None, lowercase: bool = True) -> frozenset:
    """Union and deduplicate stopword lists across one or more languages.

    ``languages`` may be a code or name string, or an iterable of codes/names.
    When omitted, every bundled language is merged. ``custom_stopwords`` adds
    caller words, and ``keep_words`` is removed from the result with priority
    over every stopword source.
    """
    stop = set()
    codes = _language_codes(languages)
    if languages is None:
        codes = stopword_languages()
    for language in codes:
        stop.update(stopwords(language))
    stop.update(_normalize_words(custom_stopwords, lowercase=lowercase))
    stop.difference_update(_normalize_words(keep_words, lowercase=lowercase))
    return frozenset(stop)


def resolve_stopwords(stopwords=None, *, languages=None, custom_stopwords=None,
                      keep_words=None, lowercase: bool = True):
    """Return an effective stopword set with keep priority, or ``None``.

    ``stopwords`` accepts a language code/name string or an iterable of literal
    words. ``languages`` optionally merges bundled lists for one or more
    languages. ``custom_stopwords`` is additive, and ``keep_words`` is removed
    last so retained words are never filtered out.
    """
    stop = set()
    seen = False
    if stopwords is not None:
        seen = True
        if isinstance(stopwords, str):
            stop.update(_bundled_stopwords(stopwords))
        else:
            stop.update(_normalize_words(stopwords, lowercase=lowercase))
    if languages is not None:
        seen = True
        for language in _language_codes(languages):
            stop.update(_bundled_stopwords(language))
    if custom_stopwords is not None:
        seen = True
        stop.update(_normalize_words(custom_stopwords, lowercase=lowercase))
    if not seen:
        return None
    keep = _normalize_words(keep_words, lowercase=lowercase)
    stop.difference_update(keep)
    return frozenset(stop)


def filter_stopwords(tokens, stopwords=None, *, keep_words=None,
                     custom_stopwords=None, languages=None,
                     lowercase: bool = True) -> list:
    """Filter tokens with keep-word priority over stopwords.

    Parameters
    ----------
    tokens : iterable of str
        Tokens to filter.
    stopwords : str or iterable of str, optional
        A language code/name or an iterable of literal stopwords.
    keep_words : iterable of str, optional
        Words that must survive even when present in any stopword source.
    custom_stopwords : iterable of str, optional
        Extra stopwords added to the resolved list.
    languages : str or iterable of str, optional
        Bundled language lists to merge, independent of ``stopwords``.
    lowercase : bool, default True
        Compare tokens and lists case-insensitively while preserving the
        original token strings in the returned list.
    """
    stop = resolve_stopwords(
        stopwords, languages=languages, custom_stopwords=custom_stopwords,
        keep_words=keep_words, lowercase=lowercase,
    )
    keep = _normalize_words(keep_words, lowercase=lowercase)
    kept = []
    for token in tokens:
        text = str(token)
        probe = text.lower() if lowercase else text
        if probe in keep:
            kept.append(text)
        elif stop is None or probe not in stop:
            kept.append(text)
    return kept


ENGLISH_STOPWORDS = frozenset({
    "a", "about", "above", "after", "again", "against", "all", "also",
    "although", "an", "and", "any", "are", "as", "at", "be", "because",
    "been", "before", "being", "between", "both", "but", "by", "can", "could",
    "did", "do", "does", "doing", "down", "during", "each", "even", "few",
    "for", "from", "further", "get", "had", "has", "have", "having", "he",
    "her", "here", "him", "his", "how", "however", "if", "in", "into", "is",
    "it", "its", "itself", "just", "many", "more", "most", "much", "must",
    "no", "not", "now", "of", "on", "once", "only", "or", "other", "our",
    "out", "over", "own", "same", "she", "should", "since", "so", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "will", "with", "would", "you", "your",
})

# Words in ENGLISH_STOPWORDS that carry sentiment and must NOT be stripped for a
# sentiment / rating study: negation flips polarity and degree/contrast words
# modulate it. SENTIMENT_STOPWORDS is ENGLISH_STOPWORDS with these retained.
_SENTIMENT_BEARING = frozenset({
    "no", "not", "very", "too", "more", "most", "much", "only", "just",
    "so", "even", "few", "but", "however", "although", "against",
})

#: :data:`ENGLISH_STOPWORDS` minus negation, intensifier, and contrast words,
#: for sentiment or rating-covariate studies where those tokens carry signal.
SENTIMENT_STOPWORDS = ENGLISH_STOPWORDS - _SENTIMENT_BEARING