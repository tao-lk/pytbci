"""Numerical parity of tbci FASTopic against the official FASTopic core.

The official package is loaded from the local checkout. A lightweight
sentence-transformers stub and a dictionary preprocessor avoid model downloads,
and both implementations receive the same document embeddings and parameter
initialization before training. The reference runs on CPU in float32, tbci in
float64, so the reported tolerance is 2e-3 on probabilities.
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_ROOT = Path(r"F:\后续纳入研究\FASTopic-master")

# Stub optional heavy dependencies that the official package imports at module
# import time but does not use when preset embeddings and a custom preprocessor
# are supplied.
if "sentence_transformers" not in sys.modules:
    st = types.ModuleType("sentence_transformers")
    class _DummySentenceTransformer:
        def __init__(self, *args, **kwargs):
            pass
        def encode(self, docs, **kwargs):
            raise RuntimeError("encode is not used when preset embeddings are supplied")
    st.SentenceTransformer = _DummySentenceTransformer
    sys.modules["sentence_transformers"] = st
if "plotly" not in sys.modules:
    pl = types.ModuleType("plotly")
    ff = types.ModuleType("plotly.figure_factory")
    go = types.ModuleType("plotly.graph_objects")
    sp = types.ModuleType("plotly.subplots")
    sp.make_subplots = lambda *a, **k: None
    pl.figure_factory = ff
    pl.graph_objects = go
    pl.subplots = sp
    sys.modules["plotly"] = pl
    sys.modules["plotly.figure_factory"] = ff
    sys.modules["plotly.graph_objects"] = go
    sys.modules["plotly.subplots"] = sp
if "topmost" not in sys.modules:
    tm = types.ModuleType("topmost")
    class _DummyPreprocess:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("topmost is not used in parity")
    tm.Preprocess = _DummyPreprocess
    sys.modules["topmost"] = tm

sys.path.insert(0, str(OFFICIAL_ROOT))
import torch
from fastopic import FASTopic as OfficialFASTopic
from fastopic._model_utils import pairwise_euclidean_distance
import tbci


class DictPreprocess:
    def __init__(self, bow, vocab):
        self.bow = bow
        self.vocab = vocab

    def preprocess(self, docs):
        return {"train_bow": self.bow, "vocab": self.vocab}


def build_fixture(n_docs=16, n_topics=3, dim=6, seed=5):
    rng = np.random.RandomState(seed)
    vocab = [f"w{i:02d}" for i in range(12)]
    docs_tokens = []
    rows = []
    for i in range(n_docs):
        block = 0 if i < n_docs // 2 else 1
        base = block * 6
        counts = np.zeros(len(vocab), dtype=np.float64)
        for j in range(6):
            wi = base + (i + j) % 6
            docs_tokens.append  # no-op for clarity
            counts[wi] += 1.0 + (j % 2)
        tokens = []
        for wi, c in enumerate(counts):
            tokens.extend([vocab[wi]] * int(c))
        docs_tokens.append(tokens)
        rows.append(counts)
    bow = sparse.csr_matrix(np.asarray(rows))
    doc_emb = rng.normal(size=(n_docs, dim))
    doc_emb /= np.linalg.norm(doc_emb, axis=1, keepdims=True)
    topic_init = rng.normal(size=(n_topics, dim))
    topic_init /= np.linalg.norm(topic_init, axis=1, keepdims=True)
    word_init = rng.normal(size=(len(vocab), dim))
    word_init /= np.linalg.norm(word_init, axis=1, keepdims=True)
    topic_logits = rng.normal(scale=0.1, size=n_topics)
    word_logits = rng.normal(scale=0.1, size=len(vocab))
    return docs_tokens, vocab, bow, doc_emb, topic_init, word_init, topic_logits, word_logits


def run_official(docs_tokens, vocab, bow, doc_emb, topic_init, word_init, topic_logits, word_logits, epochs, lr):
    docs = [" ".join(d) for d in docs_tokens]
    pre = DictPreprocess(bow, vocab)
    model = OfficialFASTopic(
        num_topics=topic_init.shape[0],
        preprocess=pre,
        num_top_words=3,
        device="cpu",
        low_memory=False,
        verbose=False,
        log_interval=1000000,
    )
    orig_init = model.model.init

    def patched_init(vocab_size, embed_size, *args, **kwargs):
        orig_init(vocab_size, embed_size, *args, **kwargs)
        with torch.no_grad():
            model.model.topic_embeddings.copy_(torch.tensor(topic_init, dtype=torch.float32))
            model.model.word_embeddings.copy_(torch.tensor(word_init, dtype=torch.float32))
            model.model.topic_weights.copy_(torch.tensor(topic_logits, dtype=torch.float32).reshape(-1, 1))
            model.model.word_weights.copy_(torch.tensor(word_logits, dtype=torch.float32).reshape(-1, 1))

    model.model.init = patched_init
    model.fit(docs, epochs=epochs, learning_rate=lr, preset_doc_embeddings=doc_emb.astype(np.float32))
    return {
        "beta": model.beta,
        "theta": model.train_theta,
        "topic_embeddings": model.topic_embeddings,
        "word_embeddings": model.word_embeddings,
    }


def run_tbci(docs_tokens, doc_emb, topic_init, word_init, topic_logits, word_logits, epochs, lr):
    model = tbci.FASTopic(
        num_topics=topic_init.shape[0],
        lr=lr,
        dt_alpha=3.0,
        tw_alpha=2.0,
        theta_temp=1.0,
        convergence_tol=0.0,
        seed=13,
    )
    model.fit(
        docs_tokens,
        doc_emb,
        epochs=epochs,
        init_topic_embeddings=topic_init,
        init_word_embeddings=word_init,
        init_topic_logits=topic_logits,
        init_word_logits=word_logits,
    )
    return {
        "beta": model.topic_word,
        "theta": model.doc_topic,
        "topic_embeddings": model.topic_embeddings,
        "word_embeddings": model.word_embeddings,
    }


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="FASTopic numerical parity check")
    parser.add_argument("--epochs", default="1,3,8,25,60")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    epochs_list = [int(x) for x in args.epochs.split(",") if x.strip()]
    rows = []
    for epochs in epochs_list:
        fixture = build_fixture()
        off = run_official(*fixture, epochs=epochs, lr=0.002)
        bt = run_tbci(fixture[0], fixture[3], fixture[4], fixture[5], fixture[6], fixture[7], epochs=epochs, lr=0.002)
        row = {"epochs": epochs}
        for key in ("beta", "theta", "topic_embeddings", "word_embeddings"):
            diff = float(np.max(np.abs(np.asarray(off[key], dtype=np.float64) - np.asarray(bt[key], dtype=np.float64))))
            row[f"{key}_max_abs_diff"] = diff
        row["row_sum_beta_error"] = float(np.max(np.abs(bt["beta"].sum(axis=1) - 1.0)))
        row["row_sum_theta_error"] = float(np.max(np.abs(bt["theta"].sum(axis=1) - 1.0)))
        rows.append(row)
        print(row)
    out = {
        "reference": "F:/后续纳入研究/FASTopic-master",
        "tbci_version": tbci.__version__,
        "tolerance": 2e-3,
        "all_within_tolerance": all(
            max(r["beta_max_abs_diff"], r["theta_max_abs_diff"],
                r["topic_embeddings_max_abs_diff"], r["word_embeddings_max_abs_diff"]) <= 2e-3
            for r in rows
        ),
        "rows": rows,
    }
    out_path = Path(args.out) if args.out else Path(__file__).with_name("fastopic_parity.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("all_within_tolerance", out["all_within_tolerance"])
    if not out["all_within_tolerance"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
