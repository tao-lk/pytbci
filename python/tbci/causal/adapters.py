"""Adapters for feeding externally fitted topic models into tbci.causal.

The adapter turns matrices or foreign model objects into an
:class:`ExternalTopicModel` that exposes the same read surface as a native tbci
model: ``doc_topic``, optional ``topic_word``/``vocabulary``, ``topic_names``,
``doc_lengths`` and optional ``theta_draws``. No external topic-model package
is imported here; duck-typed presets only call methods the caller's fitted
object already provides.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

__all__ = [
    "ExternalTopicModel",
    "TOPIC_MODEL_ADAPTERS",
    "register_topic_adapter",
    "unregister_topic_adapter",
    "list_topic_adapters",
    "from_external_topic_model",
]


def _as_matrix(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("%s must be a 2-D array; got %d-D" % (name, arr.ndim))
    if not np.all(np.isfinite(arr)):
        raise ValueError("%s must contain only finite values" % name)
    if np.any(arr < 0.0):
        raise ValueError("%s must be non-negative" % name)
    return arr


def _row_normalize(arr: np.ndarray, name: str) -> np.ndarray:
    totals = arr.sum(axis=1, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("%s contains a row whose weights sum to zero" % name)
    return arr / totals


def _check_draws(draws, d: int, k: int) -> np.ndarray:
    arr = np.asarray(draws, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(
            "theta_draws must have shape (S, D, K); got %d-D" % arr.ndim
        )
    if arr.shape[0] < 1 or arr.shape[1] != d or arr.shape[2] != k:
        raise ValueError(
            "theta_draws must have shape (S, %d, %d); got %s"
            % (d, k, tuple(arr.shape))
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("theta_draws must contain only finite values")
    if np.any(arr < -1e-12):
        raise ValueError("theta_draws must be non-negative")
    sums = arr.sum(axis=2)
    if not np.allclose(sums, 1.0, rtol=1e-6, atol=1e-6):
        raise ValueError("each row of theta_draws must sum to 1")
    return arr.copy()


def _check_lengths(lengths, d: int) -> Optional[np.ndarray]:
    if lengths is None:
        return None
    arr = np.asarray(lengths, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != d:
        raise ValueError("doc_lengths must be a 1-D array with one entry per document")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("doc_lengths must be finite and non-negative")
    return arr.copy()


@dataclass
class ExternalTopicModel:
    """A fitted topic model imported from outside tbci.

    ``doc_topic`` has shape (D, K) and is row-normalized. ``topic_word`` is
    optional, has shape (K, V), and requires a vocabulary. ``theta_draws`` is
    optional with shape (S, D, K); its presence marks the causal measurement as
    ``external_bootstrap`` in :func:`tbci.causal.extract`.
    """

    doc_topic: Any
    topic_word: Any = None
    vocabulary: Any = None
    topic_names: Any = None
    doc_lengths: Any = None
    theta_draws: Any = None
    source: Any = None
    display_name: Any = None
    treatment_blind: Any = None

    def __post_init__(self):
        theta = _as_matrix(self.doc_topic, "doc_topic")
        d, k = theta.shape
        if d < 1 or k < 1:
            raise ValueError("doc_topic must have at least one document and one topic")
        self.doc_topic = _row_normalize(theta, "doc_topic")

        phi = None
        vocab = None
        if self.topic_word is not None:
            phi = _as_matrix(self.topic_word, "topic_word")
            if phi.shape[0] != k:
                raise ValueError(
                    "topic_word has %d topics but doc_topic has %d columns"
                    % (phi.shape[0], k)
                )
            if self.vocabulary is None:
                raise ValueError("vocabulary is required when topic_word is supplied")
            vocab = [str(word) for word in self.vocabulary]
            if len(vocab) != phi.shape[1]:
                raise ValueError(
                    "vocabulary has %d entries but topic_word has %d columns"
                    % (len(vocab), phi.shape[1])
                )
            if not vocab:
                raise ValueError("vocabulary must not be empty")
            phi = _row_normalize(phi, "topic_word")
        elif self.vocabulary is not None:
            raise ValueError("vocabulary was provided without topic_word")
        self.topic_word = phi
        self.vocabulary = vocab

        names = list(self.topic_names) if self.topic_names is not None else []
        if not names:
            names = ["topic_%d" % index for index in range(k)]
        if len(names) < k:
            names = names + ["topic_%d" % index for index in range(len(names), k)]
        if len(names) != k:
            raise ValueError("topic_names must have one label per topic")
        self.topic_names = [str(name) for name in names[:k]]
        self.doc_lengths = _check_lengths(self.doc_lengths, d)
        self.theta_draws = (
            None if self.theta_draws is None else _check_draws(self.theta_draws, d, k)
        )
        self.source = dict(self.source or {})
        self.display_name = str(self.display_name or type(self).__name__)
        self.treatment_blind = (
            None if self.treatment_blind is None else bool(self.treatment_blind)
        )
        self.family = "external"
        self.model_family = "external"
        self.num_docs = d
        self.num_topics = k

    def top_words(self, n=10, topic=None, *, weights=False):
        """Return top words per topic, or for one topic when ``topic`` is given."""
        if self.topic_word is None:
            raise ValueError("this external model has no topic_word matrix")
        n = int(n)
        if n < 1:
            raise ValueError("n must be positive")
        if topic is not None:
            topic = int(topic)
            if topic < 0 or topic >= self.num_topics:
                raise IndexError("topic index out of range")
            out = self._topic_top_words(topic, n)
            return out if weights else [word for word, _ in out]
        all_rows = [self._topic_top_words(index, n) for index in range(self.num_topics)]
        if weights:
            return all_rows
        return [[word for word, _ in row] for row in all_rows]

    def _topic_top_words(self, topic, n):
        row = np.asarray(self.topic_word[topic], dtype=np.float64)
        order = np.argsort(-row, kind="stable")[: min(n, row.shape[0])]
        return [(self.vocabulary[i], float(row[i])) for i in order]

    def __repr__(self):
        return (
            "ExternalTopicModel(display_name=%r, num_docs=%d, num_topics=%d, "
            "has_draws=%s, treatment_blind=%r, source=%r)"
            % (
                self.display_name,
                self.num_docs,
                self.num_topics,
                self.theta_draws is not None,
                self.treatment_blind,
                self.source,
            )
        )

    @classmethod
    def from_matrices(cls, doc_topic, topic_word=None, vocabulary=None, **kwargs):
        """Build an adapter from raw matrices; alias of the constructor."""
        return cls(doc_topic, topic_word, vocabulary, **kwargs)

    @classmethod
    def from_sklearn(
        cls,
        model,
        X,
        vocabulary=None,
        *,
        topic_names=None,
        doc_lengths=None,
        theta_draws=None,
        source=None,
        **kwargs,
    ):
        """Wrap an sklearn-style topic model with ``transform`` and ``components_``."""
        if not hasattr(model, "transform"):
            raise TypeError("sklearn-style model must provide transform(X)")
        if not hasattr(model, "components_"):
            raise TypeError("sklearn-style model must provide components_")
        if vocabulary is None and hasattr(model, "get_feature_names_out"):
            try:
                vocabulary = list(model.get_feature_names_out())
            except Exception:
                vocabulary = None
        if vocabulary is None:
            raise ValueError("vocabulary is required for sklearn-style models")
        theta = np.asarray(model.transform(X), dtype=np.float64)
        info = dict(source or {})
        info.setdefault("backend", "sklearn")
        info.setdefault("model", type(model).__name__)
        display = kwargs.pop("display_name", type(model).__name__)
        return cls(
            doc_topic=theta,
            topic_word=np.asarray(model.components_, dtype=np.float64),
            vocabulary=vocabulary,
            topic_names=topic_names,
            doc_lengths=doc_lengths,
            theta_draws=theta_draws,
            source=info,
            display_name=display,
            **kwargs,
        )

    @classmethod
    def from_gensim(
        cls,
        model,
        bow_corpus,
        *,
        vocabulary=None,
        topic_names=None,
        doc_lengths=None,
        theta_draws=None,
        source=None,
        **kwargs,
    ):
        """Wrap a gensim-style model exposing ``get_document_topics``/``get_topics``."""
        if not hasattr(model, "get_document_topics") or not hasattr(model, "get_topics"):
            raise TypeError(
                "gensim-style model must provide get_document_topics and get_topics"
            )
        topics = np.asarray(model.get_topics(), dtype=np.float64)
        if topics.ndim != 2:
            raise ValueError("get_topics() must return a 2-D topic-word matrix")
        k, v = topics.shape
        docs = list(bow_corpus)
        theta = np.zeros((len(docs), k), dtype=np.float64)
        lengths = []
        for row, bow in enumerate(docs):
            bow = list(bow)
            entries = list(model.get_document_topics(bow, minimum_probability=0.0))
            if not entries:
                raise ValueError("document %d has no topic distribution" % row)
            for topic_id, probability in entries:
                idx = int(topic_id)
                if idx < 0 or idx >= k:
                    raise ValueError("get_document_topics returned an invalid topic id")
                theta[row, idx] = float(probability)
            try:
                lengths.append(sum(float(count) for _, count in bow))
            except Exception:
                lengths = None
        if lengths is not None and doc_lengths is None:
            doc_lengths = lengths
        if vocabulary is None:
            if hasattr(model, "id2word"):
                id2word = model.id2word
                if hasattr(id2word, "items"):
                    items = list(id2word.items())
                    if items and all(
                        isinstance(key, (int, np.integer))
                        and isinstance(value, str)
                        for key, value in items
                    ):
                        pairs = sorted(items, key=lambda item: int(item[0]))
                        vocabulary = [value for _, value in pairs]
                    elif items and all(
                        isinstance(value, (int, np.integer))
                        for _, value in items
                    ):
                        pairs = sorted(items, key=lambda item: int(item[1]))
                        vocabulary = [str(word) for word, _ in pairs]
                    else:
                        vocabulary = [str(value) for _, value in items]
                else:
                    vocabulary = [str(word) for word in id2word]
            elif hasattr(model, "vocabulary"):
                vocabulary = list(model.vocabulary)
        if vocabulary is None:
            raise ValueError("vocabulary is required for gensim-style models")
        if len(vocabulary) != v:
            raise ValueError(
                "vocabulary has %d entries but get_topics() has %d columns"
                % (len(vocabulary), v)
            )
        info = dict(source or {})
        info.setdefault("backend", "gensim")
        info.setdefault("model", type(model).__name__)
        display = kwargs.pop("display_name", type(model).__name__)
        return cls(
            doc_topic=theta,
            topic_word=topics,
            vocabulary=vocabulary,
            topic_names=topic_names,
            doc_lengths=doc_lengths,
            theta_draws=theta_draws,
            source=info,
            display_name=display,
            **kwargs,
        )

    @classmethod
    def from_bertopic(
        cls,
        model,
        docs,
        *,
        skip_outliers=True,
        topic_names=None,
        doc_lengths=None,
        theta_draws=None,
        source=None,
        **kwargs,
    ):
        """Wrap a BERTopic-style model.

        Outlier documents labelled ``-1`` are dropped by default; set
        ``skip_outliers=False`` to raise instead of silently mixing noise into
        the substantive topics.
        """
        if not hasattr(model, "transform") or not hasattr(model, "get_topic"):
            raise TypeError("BERTopic-style model must provide transform and get_topic")
        topics_raw, probabilities = model.transform(docs)
        topics_arr = np.asarray(topics_raw).reshape(-1)
        if topics_arr.shape[0] != len(docs):
            raise ValueError("transform(docs) must return one topic per document")
        keep = np.ones(topics_arr.shape[0], dtype=bool)
        if np.any(topics_arr == -1):
            if not skip_outliers:
                raise ValueError(
                    "BERTopic assigned outlier label -1; pass skip_outliers=True "
                    "to drop those documents explicitly"
                )
            keep = topics_arr != -1
        kept_topics = topics_arr[keep]
        topic_ids = sorted(int(value) for value in np.unique(kept_topics))
        if not topic_ids:
            raise ValueError("transform(docs) produced no substantive topics")
        topic_index = {topic_id: idx for idx, topic_id in enumerate(topic_ids)}
        vocab_index: Dict[str, int] = {}
        rows = []
        for topic_id in topic_ids:
            weights = list(model.get_topic(topic_id) or [])
            if not weights:
                raise ValueError("get_topic(%d) returned no words" % topic_id)
            row = {}
            for word, weight in weights:
                word = str(word)
                if word not in vocab_index:
                    vocab_index[word] = len(vocab_index)
                row[vocab_index[word]] = float(weight)
            rows.append(row)
        vocabulary = [None] * len(vocab_index)
        for word, idx in vocab_index.items():
            vocabulary[idx] = word
        phi = np.zeros((len(topic_ids), len(vocabulary)), dtype=np.float64)
        for row_idx, row in enumerate(rows):
            for col_idx, value in row.items():
                phi[row_idx, col_idx] = value
        theta = np.zeros((int(np.sum(keep)), len(topic_ids)), dtype=np.float64)
        for row_idx, topic_id in enumerate(kept_topics):
            theta[row_idx, topic_index[int(topic_id)]] = 1.0
        lengths = None
        if doc_lengths is not None:
            lengths = np.asarray(doc_lengths, dtype=np.float64)[keep]
        draws = None
        if theta_draws is not None:
            raw_draws = np.asarray(theta_draws, dtype=np.float64)
            if raw_draws.ndim == 3 and raw_draws.shape[1] == len(docs):
                draws = raw_draws[:, keep, :]
            elif raw_draws.ndim == 3 and raw_draws.shape[1] == int(np.sum(keep)):
                draws = raw_draws
            else:
                raise ValueError(
                    "theta_draws must have shape (S, D, K) with D equal to the "
                    "input or retained document count"
                )
        names = list(topic_names) if topic_names is not None else [
            "topic_%d" % topic_id for topic_id in topic_ids
        ]
        info = dict(source or {})
        info.setdefault("backend", "bertopic")
        info.setdefault("model", type(model).__name__)
        info["dropped_outliers"] = int(np.sum(~keep))
        display = kwargs.pop("display_name", type(model).__name__)
        return cls(
            doc_topic=theta,
            topic_word=phi,
            vocabulary=vocabulary,
            topic_names=names,
            doc_lengths=lengths,
            theta_draws=draws,
            source=info,
            display_name=display,
            **kwargs,
        )


TOPIC_MODEL_ADAPTERS: Dict[str, Callable[..., ExternalTopicModel]] = {}


def register_topic_adapter(name, adapter=None, *, overwrite=False):
    """Register a named external-topic adapter.

    ``adapter`` is a callable accepting the foreign object and returning an
    :class:`ExternalTopicModel`. When ``adapter`` is omitted this returns a
    decorator.
    """
    def _register(fn):
        key = str(name)
        if not key:
            raise ValueError("adapter name must be non-empty")
        if not callable(fn):
            raise TypeError("adapter must be callable")
        if key in TOPIC_MODEL_ADAPTERS and not overwrite:
            raise ValueError("adapter %r is already registered" % key)
        TOPIC_MODEL_ADAPTERS[key] = fn
        return fn

    if adapter is None:
        return _register
    return _register(adapter)


def unregister_topic_adapter(name):
    """Remove a named adapter; return whether an entry was removed."""
    return TOPIC_MODEL_ADAPTERS.pop(str(name), None) is not None


def list_topic_adapters():
    """Return registered adapter names in sorted order."""
    return sorted(TOPIC_MODEL_ADAPTERS)


def _coerce_external_result(result, **kwargs) -> ExternalTopicModel:
    if isinstance(result, ExternalTopicModel):
        return result
    if isinstance(result, Mapping):
        data = dict(result)
        data.update({key: value for key, value in kwargs.items() if value is not None})
        return ExternalTopicModel(**data)
    raise TypeError("adapter must return ExternalTopicModel or a mapping")


def from_external_topic_model(
    obj=None,
    *,
    adapter=None,
    backend="auto",
    doc_topic=None,
    topic_word=None,
    vocabulary=None,
    topic_names=None,
    doc_lengths=None,
    theta_draws=None,
    source=None,
    display_name=None,
    **kwargs,
):
    """Convert an external fitted topic model or result mapping into an adapter.

    Parameters
    ----------
    obj : object or mapping
        Already-fitted external model or mapping with ``doc_topic`` and
        optional ``topic_word``/``vocabulary``/``theta_draws``.
    adapter : callable or str, optional
        Explicit adapter callback or registered adapter name. When omitted,
        ``backend`` selects a preset: ``"auto"``, ``"matrices"``,
        ``"sklearn"``, ``"gensim"`` or ``"bertopic"``.
    """
    if adapter is not None:
        if callable(adapter):
            return _coerce_external_result(adapter(obj, **kwargs))
        key = str(adapter)
        if key not in TOPIC_MODEL_ADAPTERS:
            raise KeyError(
                "unknown topic adapter %r; registered: %s"
                % (key, ", ".join(list_topic_adapters()) or "<none>")
            )
        return _coerce_external_result(TOPIC_MODEL_ADAPTERS[key](obj, **kwargs))

    if doc_topic is not None:
        return ExternalTopicModel(
            doc_topic,
            topic_word,
            vocabulary,
            topic_names=topic_names,
            doc_lengths=doc_lengths,
            theta_draws=theta_draws,
            source=source,
            display_name=display_name,
        )
    if isinstance(obj, ExternalTopicModel):
        return obj
    if isinstance(obj, Mapping):
        data = dict(obj)
        return ExternalTopicModel(**data)

    key = str(backend)
    preset_overrides = {}
    for name, value in (
        ("topic_names", topic_names),
        ("doc_lengths", doc_lengths),
        ("theta_draws", theta_draws),
        ("source", source),
        ("display_name", display_name),
    ):
        if value is not None:
            preset_overrides[name] = value
    if key in TOPIC_MODEL_ADAPTERS:
        merged = dict(kwargs)
        merged.update(preset_overrides)
        return _coerce_external_result(TOPIC_MODEL_ADAPTERS[key](obj, **merged))

    def _preset(call, extra):
        merged = dict(kwargs)
        merged.update(extra)
        merged.update(preset_overrides)
        return call(**merged)

    if key == "sklearn" or (key == "auto" and hasattr(obj, "transform") and hasattr(obj, "components_")):
        return _preset(lambda **kw: ExternalTopicModel.from_sklearn(obj, **kw), {})
    if key == "gensim" or (
        key == "auto"
        and hasattr(obj, "get_document_topics")
        and hasattr(obj, "get_topics")
    ):
        return _preset(lambda **kw: ExternalTopicModel.from_gensim(obj, **kw), {})
    if key == "bertopic" or (
        key == "auto"
        and hasattr(obj, "transform")
        and hasattr(obj, "get_topic")
    ):
        return _preset(lambda **kw: ExternalTopicModel.from_bertopic(obj, **kw), {})
    if key not in ("auto", "matrices"):
        raise ValueError(
            "unknown backend %r; expected auto, matrices, sklearn, gensim, "
            "bertopic or a registered adapter name" % backend
        )
    if hasattr(obj, "doc_topic"):
        return ExternalTopicModel(
            doc_topic=obj.doc_topic,
            topic_word=getattr(obj, "topic_word", None),
            vocabulary=getattr(obj, "vocabulary", None),
            topic_names=topic_names or getattr(obj, "topic_names", None),
            doc_lengths=getattr(obj, "doc_lengths", None),
            theta_draws=theta_draws or getattr(obj, "theta_draws", None),
            source=source or {"backend": "attributes", "model": type(obj).__name__},
            display_name=display_name or type(obj).__name__,
        )
    raise TypeError(
        "could not infer an adapter for %s; pass adapter=... or an explicit "
        "doc_topic/topic_word/vocabulary" % type(obj).__name__
    )