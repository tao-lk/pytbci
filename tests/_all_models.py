"""Shared fixture and canonical 53-model catalog for full-surface tests.

The same synthetic two-block corpus drives every model through its public fit
entry point so output validation, metrics and visualization checks cover the
entire built-in model surface.
"""
from __future__ import annotations

import numpy as np
import tbci


MODEL_NAMES = [
    "LDA", "CTM", "STM", "KeyATM", "STS", "DMR", "GDMR", "SAGE", "DTM", "DETM",
    "TopicsOverTime", "Scholar", "SupervisedLDA", "OnlineLDA", "ProdLDA", "HDP",
    "NMF", "AnchorLDA", "PolylingualLDA", "MGLDA", "TopicalNGrams", "TensorLDA",
    "RTM", "FactorialLDA", "AuthorTopic", "AuthorRecipientTopic", "SITS",
    "SeededLDA", "GuidedNMF", "LabeledLDA", "DiscLDA", "GSDMM", "PT", "BTM",
    "PA", "ETM", "GaussianLDA", "KeyNMF", "FASTopic", "CombinedTM", "ZeroShotTM",
    "InfoCTM", "BERTopic", "Top2Vec", "SemanticSignalSeparation", "TopicGPT",
    "ART", "MTM", "RollingLDA", "ECRTM", "TSCTM", "DecTM", "CFDTM",
]


def mock_llm(prompt):
    if "merge topics" in prompt or "near-duplicate" in prompt:
        return "None"
    if "identify generalizable topics" in prompt:
        return "[1] Alpha: alpha words\n[1] Beta: beta words"
    if "Assign the document" in prompt:
        if "a0" in prompt:
            return '[1] Alpha: alpha words ("alpha")'
        return '[1] Beta: beta words ("beta")'
    return "None"


def make_fixture(n_docs=24, seed=7, n_links=None):
    rng = np.random.RandomState(seed)
    block_words_a = [f"a{i}" for i in range(8)]
    block_words_b = [f"b{i}" for i in range(8)]
    docs, times, authors, labels, y_str, y_float = [], [], [], [], [], []
    groups = []
    for i in range(n_docs):
        pool = block_words_a if i % 2 == 0 else block_words_b
        docs.append([pool[(i * 3 + j) % 8] for j in range(8)])
        if n_docs >= 10:
            times.append(min(4, i * 5 // n_docs))
        else:
            times.append(0)
        authors.append([f"au{i % 2}"])
        labels.append(["la"] if i % 2 == 0 else ["lb"])
        y_str.append("c0" if i % 2 == 0 else "c1")
        y_float.append(float(i % 2))
        groups.append("g0" if i % 2 == 0 else "g1")
    vocab = sorted({w for d in docs for w in d})
    if n_links is None:
        n_links = min(40, max(4, n_docs * 2))
    links = []
    for i in range(n_docs):
        for j in range(i + 1, n_docs):
            if i % 2 == j % 2:
                links.append((i, j))
                if len(links) >= n_links:
                    break
        if len(links) >= n_links:
            break
    dim = 8
    D = np.zeros((n_docs, dim))
    W = np.zeros((len(vocab), dim))
    for i in range(n_docs):
        D[i, i % 2] = 3.0
        D[i, 2 + (i % 3)] += 0.2
        D[i] += rng.normal(0, 0.05, dim)
    for wi, _w in enumerate(vocab):
        block = wi // 8
        W[wi, block] = 3.0
        W[wi, 2 + wi % 3] += 0.2
        W[wi] += rng.normal(0, 0.05, dim)
    X = np.column_stack(
        [np.arange(n_docs, dtype=float) / max(n_docs, 1), (np.arange(n_docs) % 2).astype(float)]
    )
    sent = np.asarray([float(i % 2) for i in range(n_docs)])
    docs_x = [["x" + w for w in d] for d in docs]
    docs_y = [["y" + w for w in d] for d in docs]
    dictionary = [("x" + w, "y" + w) for w in vocab]
    return {
        "docs": docs, "vocab": vocab, "times": times, "authors": authors,
        "labels": labels, "y_str": y_str, "y_float": y_float, "groups": groups,
        "links": links, "D": D, "W": W, "X": X, "sent": sent,
        "docs_x": docs_x, "docs_y": docs_y, "dictionary": dictionary,
        "n_docs": n_docs,
    }


def fit_model(name, fx):
    """Fit one model from the canonical catalog and return the fitted instance."""
    docs = fx["docs"]
    vocab = fx["vocab"]
    times = fx["times"]
    X = fx["X"]
    D = fx["D"]
    W = fx["W"]
    batch = int(fx.get("batch_size", 8))
    if name == "LDA":
        return tbci.LDA(num_topics=2, seed=13).fit(docs, iters=3)
    if name == "CTM":
        return tbci.CTM(num_topics=2, seed=13).fit(docs, iters=2)
    if name == "STM":
        return tbci.STM(num_topics=2, seed=13).fit(docs, prevalence=X, iters=2)
    if name == "KeyATM":
        return tbci.KeyATM(keywords={"alpha": ["a0", "a1"], "beta": ["b0", "b1"]}, seed=13).fit(docs, iters=2)
    if name == "STS":
        return tbci.STS(num_topics=2, seed=13).fit(docs, sentiment_seed=fx["sent"], iters=2)
    if name == "DMR":
        return tbci.DMR(num_topics=2, seed=13).fit(docs, features=X, iters=2)
    if name == "GDMR":
        model = tbci.GDMR(num_topics=2, degrees=[2, 2], seed=13)
        model.fit(docs, features=X, iters=2)
        return model
    if name == "SAGE":
        return tbci.SAGE(num_topics=2, seed=13).fit(docs, groups=fx["groups"], iters=2)
    if name == "DTM":
        return tbci.DTM(num_topics=2, seed=13).fit(docs, times=times, iters=2)
    if name == "DETM":
        return tbci.DETM(num_topics=2, hidden_size=8, seed=13).fit(
            docs, word_embeddings=W, vocabulary=vocab, times=times, iters=2)
    if name == "TopicsOverTime":
        return tbci.TopicsOverTime(num_topics=2, seed=13).fit(docs, times=times, iters=2)
    if name == "Scholar":
        return tbci.Scholar(num_topics=2, hidden_size=8, seed=13).fit(docs, covariates=X, iters=2)
    if name == "SupervisedLDA":
        return tbci.SupervisedLDA(num_topics=2, seed=13).fit(docs, y=fx["y_float"], iters=2)
    if name == "OnlineLDA":
        return tbci.OnlineLDA(num_topics=2, batch_size=batch, inner_iters=5).fit(docs, iters=2)
    if name == "ProdLDA":
        return tbci.ProdLDA(num_topics=2, hidden_size=8, batch_size=batch, seed=13).fit(docs, iters=2)
    if name == "HDP":
        return tbci.HDP(seed=13).fit(docs, iters=2)
    if name == "NMF":
        return tbci.NMF(num_topics=2, seed=13).fit(docs, iters=5)
    if name == "AnchorLDA":
        return tbci.AnchorLDA(num_topics=2, min_count=1, seed=13).fit(docs, iters=20)
    if name == "PolylingualLDA":
        return tbci.PolylingualLDA(num_topics=2, seed=13).fit([docs, docs], iters=2)
    if name == "MGLDA":
        return tbci.MGLDA(num_global_topics=1, num_local_topics=1, seed=13).fit(
            [[d[:4], d[4:]] for d in docs], iters=2)
    if name == "TopicalNGrams":
        return tbci.TopicalNGrams(num_topics=2, min_count=1, seed=13).fit([list(d) for d in docs], iters=2)
    if name == "TensorLDA":
        return tbci.TensorLDA(num_topics=2, n_iter_train=2, batch_size=batch, seed=13).fit(
            [list(d) for d in docs], iters=2)
    if name == "RTM":
        return tbci.RTM(num_topics=2, seed=13).fit(docs, links=fx["links"], iters=2)
    if name == "FactorialLDA":
        return tbci.FactorialLDA(factor_sizes=[2, 1], seed=13).fit(docs, iters=2, samples=2)
    if name == "AuthorTopic":
        return tbci.AuthorTopic(num_topics=2, seed=13).fit(docs, authors=fx["authors"], iters=2)
    if name == "AuthorRecipientTopic":
        return tbci.AuthorRecipientTopic(num_topics=2, seed=13).fit(
            docs,
            authors=[f"s{i % 2}" for i in range(len(docs))],
            recipients=[[f"r{i % 2}"] for i in range(len(docs))],
            iters=2,
        )
    if name == "SITS":
        return tbci.SITS(num_topics=2, seed=13).fit(
            docs,
            speakers=[f"s{i % 2}" for i in range(len(docs))],
            conversations=[0] * len(docs),
            iters=2,
        )
    if name == "SeededLDA":
        return tbci.SeededLDA(seed_words={"alpha": ["a0", "a1"], "beta": ["b0", "b1"]}, residual=0, seed=13).fit(docs, iters=2)
    if name == "GuidedNMF":
        return tbci.GuidedNMF(num_topics=2, seed_words={"alpha": ["a0", "a1"], "beta": ["b0", "b1"]}, seed=13).fit(docs, iters=5)
    if name == "LabeledLDA":
        return tbci.LabeledLDA(seed=13).fit(docs, labels=fx["labels"], iters=2)
    if name == "DiscLDA":
        return tbci.DiscLDA(k_class=1, k_shared=1, seed=13).fit(docs, y=fx["y_str"], iters=2)
    if name == "GSDMM":
        return tbci.GSDMM(num_topics=2, seed=13).fit(docs, iters=2)
    if name == "PT":
        return tbci.PT(num_topics=2, num_pseudo=10, seed=13).fit(docs, iters=2)
    if name == "BTM":
        return tbci.BTM(num_topics=2, window=5, seed=13).fit(docs, iters=2)
    if name == "PA":
        model = tbci.PA(num_super=2, num_sub=3, seed=13)
        model.fit(docs, iters=2)
        return model
    if name == "ETM":
        return tbci.ETM(num_topics=2, hidden_size=8, seed=13).fit(docs, W, vocab, iters=2)
    if name == "GaussianLDA":
        return tbci.GaussianLDA(num_topics=2, seed=13).fit(docs, W, vocab, iters=2)
    if name == "KeyNMF":
        return tbci.KeyNMF(num_topics=2, top_n=4, seed=13).fit(docs, D, word_embeddings=W, vocabulary=vocab, iters=5)
    if name == "FASTopic":
        return tbci.FASTopic(num_topics=2, seed=13).fit(docs, D, iters=2)
    if name == "CombinedTM":
        return tbci.CombinedTM(num_topics=2, hidden_size=8, seed=13).fit(docs, D, iters=2)
    if name == "ZeroShotTM":
        return tbci.ZeroShotTM(num_topics=2, hidden_size=8, seed=13).fit(docs, D, iters=2)
    if name == "InfoCTM":
        return tbci.InfoCTM(num_topics=2, hidden_size=8, seed=13).fit(
            fx["docs_x"], fx["docs_y"], dictionary=fx["dictionary"], iters=2, batch_size=batch)
    if name == "BERTopic":
        return tbci.BERTopic(n_components=2, min_cluster_size=4, reducer="pca", seed=13).fit(docs, D)
    if name == "Top2Vec":
        return tbci.Top2Vec(n_components=2, min_cluster_size=4, reducer="pca", seed=13).fit(docs, D)
    if name == "SemanticSignalSeparation":
        return tbci.SemanticSignalSeparation(num_topics=2, seed=13).fit(docs, D, W, vocabulary=vocab)
    if name == "TopicGPT":
        return tbci.TopicGPT(backend=mock_llm, assignment="soft", seed=13).fit(docs)
    if name == "ART":
        return tbci.topics.ART(num_topics=2, seed=13).fit(
            docs,
            authors=[f"s{i % 2}" for i in range(len(docs))],
            recipients=[[f"r{i % 2}"] for i in range(len(docs))],
            iters=2,
        )
    if name == "MTM":
        return tbci.MTM(num_topics=2, seed=13).fit(docs, iters=2)
    if name == "RollingLDA":
        return tbci.RollingLDA(num_topics=2, seed=13).fit(docs, times=times, iters=2)
    if name == "ECRTM":
        return tbci.ECRTM(num_topics=2, hidden_size=8, batch_size=batch, seed=13).fit(docs, iters=2)
    if name == "TSCTM":
        return tbci.TSCTM(num_topics=2, hidden_size=8, batch_size=batch, seed=13).fit(docs, iters=2)
    if name == "DecTM":
        return tbci.DecTM(num_topics=2, hidden_size=8, batch_size=batch, seed=13).fit(docs, iters=2)
    if name == "CFDTM":
        return tbci.CFDTM(num_topics=2, hidden_size=8, seed=13).fit(docs, times=times, iters=2)
    raise KeyError(name)