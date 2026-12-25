"""Language-neutral tokenization adapter with domain dictionary protection.

The default Rust tokenizer splits on Unicode word runs and accepts stopword
lists. This module adds a backend-neutral ``Tokenizer`` callable for workflows
that need Chinese segmentation or domain terms kept intact:

    from tbci.shared.tokenization import Tokenizer
    tok = Tokenizer(
        backend="auto",
        language="zh",
        stopwords="zh",
        keep_words={"人工智能"},
        custom_stopwords={"本文"},
        domain_dict={"人工智能": 50000, "国务院": 50000},
    )
    docs = [tok(text) for text in texts]

``backend`` may be ``"regex"``, ``"jieba"``, ``"auto"``, or any callable
``str -> iterable[str]``. ``domain_dict`` accepts an iterable of terms, a
mapping of term to jieba frequency, or a path to a UTF-8 newline-separated
term file. Domain terms are treated as retained words and are registered with
the jieba private tokenizer so they are not split into characters.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from collections.abc import Mapping
from pathlib import Path

from .._tbci import tokenize as _rust_tokenize
from .._tbci import tokenize_many as _rust_tokenize_many
from .stopwords import (
    _normalize_words,
    filter_stopwords,
    merged_stopwords,
    resolve_stopwords,
)

__all__ = ["Tokenizer", "make_tokenizer", "load_domain_dict", "filter_stopwords",
           "merged_stopwords"]

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")


def load_domain_dict(source) -> dict:
    """Normalize a domain dictionary into a ``{term: frequency}`` mapping.

    ``source`` may be ``None``, a mapping, a path to a UTF-8 text file with one
    term per line and optional ``term frequency`` columns, or an iterable of
    terms. Blank lines and lines beginning with ``#`` are ignored.
    """
    if source is None:
        return {}
    if isinstance(source, Mapping):
        return {str(term).strip(): int(freq) for term, freq in source.items()
                if str(term).strip()}
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.is_file():
            terms = {}
            with open(path, encoding="utf-8-sig") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#"):
                        continue
                    parts = stripped.split()
                    term = parts[0]
                    freq = None
                    if len(parts) > 1 and parts[1].lstrip("-").isdigit():
                        freq = int(parts[1])
                    terms[term] = freq if freq is not None else 1
            return terms
        text = str(source).strip()
        return {text: 1} if text else {}
    terms = {}
    for term in source:
        cleaned = str(term).strip()
        if cleaned:
            terms[cleaned] = 1
    return terms


class Tokenizer:
    """Callable tokenizer with pluggable backend and domain dictionary."""

    def __init__(self, *, backend="auto", language=None, stopwords=None,
                 custom_stopwords=None, keep_words=None, domain_dict=None,
                 min_length=1, lowercase=True, token_regex=None):
        if isinstance(backend, str):
            if backend not in ("auto", "regex", "jieba"):
                raise ValueError(
                    "backend must be 'auto', 'regex', 'jieba', or a callable"
                )
        elif not callable(backend):
            raise TypeError("backend must be 'auto', 'regex', 'jieba', or a callable")
        self.backend = backend
        self.language = language
        self.lowercase = bool(lowercase)
        self.min_length = int(min_length)
        self.token_regex = token_regex

        self.domain_dict = load_domain_dict(domain_dict)
        domain_terms = set(self.domain_dict)
        combined_keep = set(_normalize_words(keep_words, lowercase=self.lowercase))
        combined_keep.update(_normalize_words(domain_terms, lowercase=self.lowercase))

        self._stop = resolve_stopwords(
            stopwords, languages=language, custom_stopwords=custom_stopwords,
            keep_words=combined_keep, lowercase=self.lowercase,
        )
        self._keep = frozenset(combined_keep)

        normalized_domain = {}
        for term, freq in self.domain_dict.items():
            key = term.lower() if self.lowercase else term
            normalized_domain[key] = freq
        self._domain_terms = sorted(normalized_domain, key=lambda w: (-len(w), w))
        self._domain_freq = normalized_domain
        if self._domain_terms:
            flags = re.IGNORECASE if self.lowercase else 0
            alternation = "|".join(re.escape(term) for term in self._domain_terms)
            self._domain_re = re.compile(alternation, flags)
        else:
            self._domain_re = None

        self._jieba = None
        if backend == "jieba":
            self._jieba = self._make_jieba()
        elif backend == "auto":
            self._jieba = self._try_make_jieba()
        self._custom = backend if callable(backend) else None

    def _try_make_jieba(self):
        try:
            return self._make_jieba()
        except ImportError:
            return None

    def _make_jieba(self):
        try:
            import jieba
        except ImportError as exc:
            raise ImportError(
                "backend='jieba' requires the optional jieba package; "
                "install jieba or use backend='regex'"
            ) from exc
        tokenizer = jieba.Tokenizer()
        for term in self._domain_terms:
            freq = self._domain_freq.get(term)
            if freq and freq > 1:
                tokenizer.add_word(term, freq=freq)
            else:
                tokenizer.add_word(term)
        return tokenizer

    def _accept(self, tokens):
        out = []
        stop = self._stop
        for token in tokens:
            text = str(token).strip()
            if not text:
                continue
            if self.lowercase:
                text = text.lower()
            if len(text) < self.min_length:
                continue
            if stop is not None and text in stop:
                continue
            out.append(text)
        return out

    def _regex_tokens(self, text):
        if self._domain_re is None:
            stop = list(self._stop) if self._stop is not None else None
            return _rust_tokenize(
                text, lowercase=self.lowercase, stopwords=stop,
                token_regex=self.token_regex, min_length=self.min_length,
            )
        merged = []
        position = 0
        for match in self._domain_re.finditer(text):
            if match.start() > position:
                gap = text[position:match.start()]
                merged.extend(_rust_tokenize(
                    gap, lowercase=self.lowercase, stopwords=None,
                    token_regex=self.token_regex, min_length=1,
                ))
            term = match.group(0)
            merged.append(term.lower() if self.lowercase else term)
            position = match.end()
        if position < len(text):
            merged.extend(_rust_tokenize(
                text[position:], lowercase=self.lowercase, stopwords=None,
                token_regex=self.token_regex, min_length=1,
            ))
        return self._accept(merged)

    def _jieba_tokens(self, text):
        prepared = text.lower() if self.lowercase else text
        tokens = self._jieba.lcut(prepared)
        cleaned = [tok for tok in tokens
                   if tok and any(unicodedata.category(ch)[0] in ("L", "N")
                                  for ch in tok)]
        return self._accept(cleaned)

    def _custom_tokens(self, text):
        return self._accept(self._custom(text))

    def __call__(self, text):
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        if self._custom is not None:
            return self._custom_tokens(text)
        if self.backend == "jieba":
            return self._jieba_tokens(text)
        if self.backend == "auto" and self._jieba is not None and _CJK_RE.search(text):
            return self._jieba_tokens(text)
        return self._regex_tokens(text)

    def tokenize(self, text):
        return self(text)

    def tokenize_many(self, texts, progress=None):
        items = [t if isinstance(t, str) else "" for t in texts]
        if self.backend == "regex" and self._domain_re is None:
            stop = list(self._stop) if self._stop is not None else None
            return _rust_tokenize_many(
                items, lowercase=self.lowercase, stopwords=stop,
                token_regex=self.token_regex, min_length=self.min_length,
                progress=progress,
            )
        total = len(items)
        out = []
        for i, text in enumerate(items, 1):
            out.append(self(text))
            if progress is not None:
                progress(i, total, {})
        return out


def make_tokenizer(**kwargs) -> Tokenizer:
    """Factory returning a configured :class:`Tokenizer`."""
    return Tokenizer(**kwargs)