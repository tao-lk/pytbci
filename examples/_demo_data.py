"""Shared data loading, preprocessing, and native topic-model fitting for the examples."""

from __future__ import annotations

import csv
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import tbci
from tbci import causal

DOMAIN_KEYWORDS = {
    "zh": ["人工智能", "教育", "高校", "人才", "数字", "创新", "数据", "安全"],
    "en": ["polit", "polic", "govern", "educ", "econom", "health", "secur", "technolog"],
}

ALL_MODEL_NAMES = [
    "LDA", "CTM", "STM", "KeyATM", "STS", "DMR", "GDMR", "SAGE",
    "DTM", "TopicsOverTime", "SupervisedLDA", "Scholar", "DETM",
]
CAUSAL_LAYER_MODELS = ["LDA", "STS", "SAGE", "TopicsOverTime"]
VISUAL_MODEL_NAMES = [name for name in ALL_MODEL_NAMES if name != "CTM"]


def add_data_args(parser):
    parser.add_argument("--lang", choices=("zh", "en"), default="zh")
    parser.add_argument("--data-dir", default=str(ROOT / "examples" / "data"))
    parser.add_argument("--topic-rows", type=int, default=96)
    parser.add_argument("--max-vocab", type=int, default=500)
    parser.add_argument("--quick", action="store_true",
                        help="use fewer iterations for faster smoke runs")


def add_viz_args(parser):
    parser.add_argument("--viz-dir", default=str(ROOT / "examples" / "output" / "figures"))
    parser.add_argument("--palette", default=None,
                        help="viz palette: dawn, autumn, ggstyle, ocean, or colorblind")


def load_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("template dataset is empty: %s" % path)
    return rows


def load_template(lang, data_dir):
    return load_rows(Path(data_dir) / ("%s_template.csv" % lang))


def numeric(rows, name):
    return np.array(
        [float(row[name]) if row[name] != "" else np.nan for row in rows],
        dtype=np.float64,
    )


def int_column(rows, name):
    return numeric(rows, name).astype(int)


def _subset_indices(n, k):
    if k >= n:
        return np.arange(n, dtype=int)
    return np.unique(np.linspace(0, n - 1, int(k)).round().astype(int))


class TopicData:
    def __init__(self, rows, rows_idx, docs):
        self.rows = [rows[int(i)] for i in rows_idx]
        self.docs = docs
        self.n = len(docs)
        self.y = numeric(self.rows, "y_continuous")
        self.y_binary = numeric(self.rows, "y_binary").astype(int)
        self.prev = np.column_stack([
            numeric(self.rows, "x1"),
            numeric(self.rows, "x2"),
            numeric(self.rows, "treatment"),
        ])
        self.groups = [row["group"] for row in self.rows]
        self.group_names = sorted(set(self.groups))
        self.content = np.column_stack([
            np.array([1.0 if row["group"] == name else 0.0 for row in self.rows])
            for name in self.group_names
        ])
        self.sentiment = numeric(self.rows, "sentiment_seed")
        raw_times = int_column(self.rows, "time")
        unique_times = sorted(set(int(value) for value in raw_times))
        self.times_int = np.array(
            [unique_times.index(int(value)) for value in raw_times], dtype=int
        )
        self.timestamps = numeric(self.rows, "time")
        self.metadata = numeric(self.rows, "x1").reshape(-1, 1)


def prepare_topic_data(rows, max_rows, max_vocab):
    indices = _subset_indices(len(rows), max_rows)
    raw_docs = [rows[int(i)]["tokens"].split() for i in indices]
    counts = Counter(token for doc in raw_docs for token in doc)
    vocab = [word for word, _ in counts.most_common(max_vocab)]
    vocab_set = set(vocab)
    kept_indices = []
    docs = []
    for index, doc in zip(indices, raw_docs):
        filtered = [token for token in doc if token in vocab_set]
        if len(filtered) >= 2:
            kept_indices.append(index)
            docs.append(filtered)
    if len(docs) < 24:
        raise ValueError("topic demo needs at least 24 non-empty documents")
    return TopicData(rows, kept_indices, docs)


def prepare_from_args(args):
    rows = load_template(args.lang, args.data_dir)
    topic_data = prepare_topic_data(rows, args.topic_rows, args.max_vocab)
    print(
        "loaded %d rows; topic subset %d documents, vocabulary capped at %d"
        % (len(rows), topic_data.n, args.max_vocab)
    )
    return rows, topic_data


def _keyatm_keywords(docs, language):
    counts = Counter(token for doc in docs for token in doc)
    ordered = [word for word, _ in counts.most_common()]
    present = [word for word in DOMAIN_KEYWORDS[language] if word in counts]
    chosen = []
    for word in present:
        if word not in chosen and counts[word] >= 2:
            chosen.append(word)
    for word in ordered:
        if len(chosen) >= 8:
            break
        if word not in chosen and len(word) >= 2:
            chosen.append(word)
    if len(chosen) < 4:
        raise ValueError("KeyATM needs at least four distinct keywords")
    return {"anchor_a": chosen[:3], "anchor_b": chosen[3:6]}


def _dmr_svd_embeddings(docs, vocabulary, n_components=16):
    vocab_index = {word: idx for idx, word in enumerate(vocabulary)}
    matrix = np.zeros((len(docs), len(vocabulary)), dtype=np.float64)
    for row, doc in enumerate(docs):
        for word in doc:
            col = vocab_index.get(word)
            if col is not None:
                matrix[row, col] += 1.0
    if matrix.shape[1] <= 1:
        return np.ones((matrix.shape[1], 2), dtype=np.float64)
    _, _, vt = np.linalg.svd(matrix, full_matrices=False)
    dims = min(n_components, vt.shape[0])
    embeddings = vt[:dims].T.copy()
    if embeddings.shape[1] < 2:
        embeddings = np.column_stack([embeddings, np.zeros(embeddings.shape[0])])
    return embeddings


def _fit_keyatm(data, language, quick):
    keywords = _keyatm_keywords(data.docs, language)
    model = tbci.KeyATM(keywords, num_topics=3, seed=13)
    model.fit(
        data.docs,
        covariates=data.prev[:, :2],
        feature_names=["x1", "x2"],
        burn_in=20,
        optimize_interval=20,
        iters=60 if quick else 150,
    )
    return model


def _fit_gdmr(data, quick):
    model = tbci.GDMR(3, degrees=[2], seed=13, optimize_interval=25, burn_in=25)
    model.fit(
        data.docs,
        data.metadata,
        metadata_names=["x1"],
        iters=60 if quick else 120,
        num_samples=2,
        sample_interval=10,
    )
    return model


def _fit_detm(data, quick):
    vocabulary = sorted(set(token for doc in data.docs for token in doc))
    if len(vocabulary) < 10:
        raise ValueError("DETM needs a vocabulary of at least ten words")
    embeddings = _dmr_svd_embeddings(data.docs, vocabulary)
    model = tbci.DETM(
        3,
        hidden_size=32,
        lr=0.02,
        seed=13,
    )
    model.fit(
        data.docs,
        embeddings,
        vocabulary,
        times=data.times_int,
        iters=5 if quick else 9,
    )
    return model


def fit_topic_models(data, language, quick=False, names=None):
    selected = list(ALL_MODEL_NAMES if names is None else names)
    model_builders = {
        "LDA": lambda: tbci.LDA(3, seed=13).fit(data.docs, iters=50 if quick else 120),
        "CTM": lambda: tbci.CTM(3, seed=13).fit(data.docs, iters=25 if quick else 60),
        "STM": lambda: tbci.STM(3, seed=13).fit(
            data.docs,
            prevalence=data.prev,
            prevalence_names=["x1", "x2", "treatment"],
            content=data.groups,
            content_names=data.group_names,
            iters=20 if quick else 40,
        ),
        "KeyATM": lambda: _fit_keyatm(data, language, quick),
        "STS": lambda: tbci.STS(3, seed=13).fit(
            data.docs,
            sentiment_seed=data.sentiment,
            prevalence=data.prev,
            iters=3 if quick else 6,
        ),
        "DMR": lambda: tbci.DMR(3, seed=13, optimize_interval=25, burn_in=30).fit(
            data.docs,
            data.prev,
            feature_names=["x1", "x2", "treatment"],
            iters=60 if quick else 120,
            num_samples=2,
            sample_interval=10,
        ),
        "GDMR": lambda: _fit_gdmr(data, quick),
        "SAGE": lambda: tbci.SAGE(3, seed=13, optimize_interval=25, burn_in=30).fit(
            data.docs,
            data.groups,
            group_names=data.group_names,
            iters=60 if quick else 120,
            num_samples=2,
            sample_interval=10,
        ),
        "DTM": lambda: tbci.DTM(3, chain_variance=0.2, seed=13).fit(
            data.docs,
            data.times_int,
            iters=8 if quick else 14,
        ),
        "TopicsOverTime": lambda: tbci.TopicsOverTime(3, seed=13).fit(
            data.docs,
            times=data.timestamps,
            iters=50 if quick else 120,
        ),
        "SupervisedLDA": lambda: tbci.SupervisedLDA(3, seed=13).fit(
            data.docs,
            data.y,
            iters=8 if quick else 15,
            var_iters=6,
        ),
        "Scholar": lambda: tbci.Scholar(
            3,
            covariate_names=["x1", "x2", "treatment"],
            content_names=data.group_names,
            seed=13,
        ).fit(
            data.docs,
            covariates=data.prev,
            labels=data.y_binary,
            content=data.content,
            iters=20 if quick else 50,
        ),
        "DETM": lambda: _fit_detm(data, quick),
    }
    fitted = {}
    checks = []
    for name in selected:
        builder = model_builders[name]
        started = time.time()
        try:
            model = builder()
            theta = np.asarray(model.doc_topic, dtype=np.float64)
            raw_phi = model.topic_word
            phi = raw_phi(0) if callable(raw_phi) else raw_phi
            phi = np.asarray(phi, dtype=np.float64)
            if theta.ndim != 2 or phi.ndim not in (2, 3):
                raise AssertionError("unexpected parameter matrix dimensionality")
            if phi.shape[0] != theta.shape[1]:
                raise AssertionError("inconsistent doc_topic/topic_word shapes")
            if not np.all(np.isfinite(theta)) or not np.all(np.isfinite(phi)):
                raise AssertionError("non-finite parameter matrix")
            measurement = causal.extract(model, corpus=data.docs, nsims=5, seed=0)
            expected = "none" if name in ("DTM", "DETM", "TopicsOverTime", "Scholar") else "posterior"
            if measurement.uncertainty != expected:
                raise AssertionError(
                    "expected uncertainty %r, got %r" % (expected, measurement.uncertainty)
                )
            fitted[name] = model
            top_words = []
            try:
                top_words = model.top_words(3)
            except TypeError:
                top_words = []
            checks.append({
                "name": name,
                "status": "pass",
                "seconds": round(time.time() - started, 3),
                "shape": list(theta.shape),
                "uncertainty": measurement.uncertainty,
                "top_words": top_words,
            })
        except Exception as exc:
            checks.append({
                "name": name,
                "status": "fail",
                "seconds": round(time.time() - started, 3),
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=4),
            })
    return fitted, checks