"""Offline committed-gold parity runner for the 13 retained tbci models."""

from __future__ import annotations

import csv
import datetime
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GOLD_NAMES = [
    "stm", "ctm", "lda", "dmr", "gdmr", "sage", "dtm", "detm",
    "tot", "keyatm", "sts", "sts_cran", "supervisedlda",
]


def gold_paths(name):
    return HERE / f"{name}_gold.npz", HERE / f"{name}_gold.json"


def save_gold(name, arrays, meta):
    npz_path, json_path = gold_paths(name)
    np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in arrays.items()})
    json_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def load_gold(name):
    npz_path, json_path = gold_paths(name)
    if not npz_path.exists():
        raise FileNotFoundError(
            f"gold fixture {npz_path} not found; regenerate it with the matching "
            "source driver"
        )
    try:
        with np.load(npz_path, allow_pickle=True) as g:
            arrays = {k: g[k] for k in g.files}
    except ModuleNotFoundError as exc:
        if "numpy._core" not in str(exc):
            raise
        import numpy.core
        import numpy.core.multiarray
        import numpy.core.numeric
        sys.modules.setdefault("numpy._core", numpy.core)
        sys.modules.setdefault("numpy._core.multiarray", numpy.core.multiarray)
        sys.modules.setdefault("numpy._core.numeric", numpy.core.numeric)
        with np.load(npz_path, allow_pickle=True) as g:
            arrays = {k: g[k] for k in g.files}
    meta = json.loads(json_path.read_text()) if json_path.exists() else {}
    return arrays, meta


def docs_to_lines(docs):
    return "\n".join(" ".join(doc) for doc in docs) + "\n"


def lines_to_docs(text):
    return [line.split() for line in text.splitlines() if line.strip()]


def _row_normalize(m):
    return m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)


def align_cosine(beta_a, beta_b):
    from scipy.optimize import linear_sum_assignment

    an = _row_normalize(np.asarray(beta_a, dtype=float))
    bn = _row_normalize(np.asarray(beta_b, dtype=float))
    sim = an @ bn.T
    row, col = linear_sum_assignment(-sim)
    perm = np.empty(beta_a.shape[0], dtype=int)
    perm[row] = col
    mean_cos = float(np.mean([sim[i, perm[i]] for i in range(beta_a.shape[0])]))
    return mean_cos, perm


def top_word_jaccard(beta_a, beta_b, n=10):
    _, perm = align_cosine(beta_a, beta_b)
    b_aligned = np.asarray(beta_b)[perm]
    scores = []
    for i in range(beta_a.shape[0]):
        sa = set(np.argsort(np.asarray(beta_a)[i])[::-1][:n])
        sb = set(np.argsort(b_aligned[i])[::-1][:n])
        u = len(sa | sb)
        scores.append(len(sa & sb) / u if u else 0.0)
    return float(np.mean(scores))


def doc_topic_correlation(theta_a, theta_b):
    a = np.asarray(theta_a, dtype=float)
    b = np.asarray(theta_b, dtype=float)
    _, perm = align_cosine(a.T, b.T)
    b = b[:, perm]
    cors = []
    for k in range(a.shape[1]):
        if np.std(a[:, k]) < 1e-12 or np.std(b[:, k]) < 1e-12:
            continue
        cors.append(float(np.corrcoef(a[:, k], b[:, k])[0, 1]))
    return float(np.mean(cors)) if cors else float("nan")





# --- validity invariants and planted corpora ---
def effective_topics(theta) -> float:
    """The effective number of topics carrying mass: ``exp(H(mean_d theta_d))``.

    ``theta`` is a ``(D, K)`` document-topic matrix. We average over documents to
    get the corpus-level topic distribution, then return the exponential of its
    Shannon entropy (the "perplexity" of the topic distribution). A perfectly
    flat distribution over ``K`` topics gives ``K``; a distribution collapsed
    onto one topic gives ``1``. This is the single number that #270 would have
    tripped on (it collapsed to ~1).
    """
    theta = np.asarray(theta, dtype=float)
    mean_t = theta.mean(axis=0)
    total = mean_t.sum()
    if total <= 0:
        raise AssertionError("mean theta has non-positive mass; cannot be a topic distribution")
    mean_t = mean_t / total
    # entropy with a tiny floor so log(0) is well-behaved for empty topics
    h = -(mean_t * np.log(mean_t + 1e-12)).sum()
    return float(np.exp(h))


def assert_finite(*arrays, model: str = "") -> None:
    """Assert every supplied array is all-finite (no NaN, no Inf)."""
    tag = f"[{model}] " if model else ""
    for i, a in enumerate(arrays):
        if a is None:
            continue
        arr = np.asarray(a, dtype=float)
        if not np.isfinite(arr).all():
            n_bad = int((~np.isfinite(arr)).sum())
            raise AssertionError(
                f"{tag}array #{i} has {n_bad} non-finite value(s) "
                f"(NaN or Inf) out of {arr.size}"
            )


def assert_simplex(matrix, axis: int = 1, *, atol: float = 1e-5, model: str = "") -> None:
    """Assert the rows (``axis=1``) or columns (``axis=0``) form valid simplices:
    non-negative and summing to one."""
    tag = f"[{model}] " if model else ""
    m = np.asarray(matrix, dtype=float)
    if (m < -atol).any():
        raise AssertionError(f"{tag}simplex has a negative entry (min={m.min():.3e})")
    sums = m.sum(axis=axis)
    if not np.allclose(sums, 1.0, atol=atol):
        worst = float(np.abs(sums - 1.0).max())
        raise AssertionError(
            f"{tag}simplex rows do not sum to 1 along axis {axis} "
            f"(max |sum - 1| = {worst:.3e})"
        )


def assert_healthy_theta(
    theta,
    n_topics: int,
    *,
    max_mass: float = 0.8,
    min_eff_frac: float = 0.25,
    model: str = "",
) -> None:
    """Assert a document-topic matrix ``theta`` describes a *healthy*, non-degenerate
    fit. Three conditions, each of which #270's collapse would have violated:

    1. Every row is a valid simplex (non-negative, sums to ~1).
    2. No single topic holds more than ``max_mass`` of the corpus-mean mass.
       (A collapse parks ~all the mass on one topic.)
    3. The effective topic count exceeds ``min_eff_frac * n_topics``.
       (A collapse drives effective_topics toward 1.)

    Raises ``AssertionError`` naming the model and the offending number.
    """
    tag = f"[{model}] " if model else ""
    theta = np.asarray(theta, dtype=float)

    # 1) valid simplex per document
    assert_finite(theta, model=model)
    assert_simplex(theta, axis=1, model=model)

    # 2) no single topic dominates the mean mass
    mean_mass = theta.mean(axis=0)
    mean_mass = mean_mass / mean_mass.sum()
    top_mass = float(mean_mass.max())
    if top_mass > max_mass:
        raise AssertionError(
            f"{tag}theta collapsed: one topic holds {top_mass:.3f} of the mean "
            f"mass (> max_mass={max_mass}); fit is degenerate"
        )

    # 3) enough effective topics
    eff = effective_topics(theta)
    floor = min_eff_frac * n_topics
    if eff <= floor:
        raise AssertionError(
            f"{tag}theta collapsed: effective_topics={eff:.2f} <= "
            f"{floor:.2f} (= {min_eff_frac} * {n_topics}); fit carries too few topics"
        )


def adjusted_rand_index(labels_true, labels_pred) -> float:
    """Adjusted Rand index between two label assignments, numpy-only.

    A vendored equivalent of ``sklearn.metrics.adjusted_rand_score`` so the
    clustering gold tests (Top2Vec/BERTopic) stay reference-toolchain-free at test
    time — CI installs numpy/scipy but not scikit-learn (which is only a *reference*
    here, used at regenerate time)."""
    a = np.asarray(labels_true)
    b = np.asarray(labels_pred)
    _, a_idx = np.unique(a, return_inverse=True)
    _, b_idx = np.unique(b, return_inverse=True)
    n = a.shape[0]
    cont = np.zeros((a_idx.max() + 1, b_idx.max() + 1), dtype=np.int64)
    np.add.at(cont, (a_idx, b_idx), 1)

    def _comb2(x):
        x = np.asarray(x, dtype=np.float64)
        return (x * (x - 1.0) / 2.0).sum()

    sum_comb = _comb2(cont.ravel())
    sum_comb_a = _comb2(cont.sum(axis=1))
    sum_comb_b = _comb2(cont.sum(axis=0))
    comb_n = n * (n - 1.0) / 2.0
    expected = sum_comb_a * sum_comb_b / comb_n if comb_n else 0.0
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    if max_index == expected:
        return 1.0
    return float((sum_comb - expected) / (max_index - expected))


K = 4


def _planted_blocks(k=4, block=8, n=300, length=14, seed=0):
    """K disjoint word-blocks; each document draws all its tokens from one block,
    cycling through the blocks so the corpus-level topic distribution is roughly
    flat (a healthy fit spreads mass across K topics). Returns (docs, vocab)."""
    rng = np.random.default_rng(seed)
    vocab = [f"b{b}w{i}" for b in range(k) for i in range(block)]
    docs = []
    for d in range(n):
        b = d % k
        docs.append([f"b{b}w{int(rng.integers(block))}" for _ in range(length)])
    return docs, vocab


def _planted_embeddings(k=4, block=8, seed=0):
    """Word embeddings for the planted-block vocabulary: each word points along
    its block's axis. Returns (vocab, word_emb)."""
    rng = np.random.default_rng(seed)
    vocab = [f"b{b}w{i}" for b in range(k) for i in range(block)]
    e = k + 2
    word_emb = rng.normal(0, 0.2, (k * block, e))
    for w in range(k * block):
        word_emb[w, w // block] += 3.0
    return vocab, word_emb


def _supervised_corpus(n=200, seed=0):
    """Mixed two-block docs with a response driven by block-0 prevalence."""
    rng = np.random.default_rng(seed)
    T0 = [f"a{i}" for i in range(6)]
    T1 = [f"g{i}" for i in range(6)]
    docs, y = [], []
    for _ in range(n):
        p = rng.random()
        doc = [(T0 if rng.random() < p else T1)[rng.integers(6)] for _ in range(20)]
        docs.append(doc)
        y.append(2 * p - 1 + (rng.random() - 0.5) * 0.2)
    return docs, np.array(y)


# --- keyatm corpus helpers ---

POLIBLOG = HERE.parent / "examples" / "poliblog.csv"
MIN_DOC_FREQ = 3
NUM_REGULAR_BASE = 6
NUM_REGULAR_COV = 4
NUM_TIME_BINS = 8
KEYWORD_SETS = {
    "econ": ["tax", "economi", "econom", "market", "spend", "budget"],
    "war": ["iraq", "iraqi", "war", "troop", "militari", "surg"],
    "elect": ["obama", "mccain", "vote", "voter", "campaign", "elect"],
    "social": ["abort", "gay", "marriag", "religi", "church", "famili"],
}


def load_and_prep():
    """Load the tokenized poliblog corpus and keep keyword sets to the vocabulary."""
    if not POLIBLOG.exists():
        raise FileNotFoundError(
            f"expected poliblog corpus at {POLIBLOG}; keyatm offline parity needs it"
        )
    with open(POLIBLOG, newline="") as f:
        rows = list(csv.DictReader(f))
    toks = [r["text"].split() for r in rows]
    df = Counter()
    for d in toks:
        df.update(set(d))
    vocab = {w for w, c in df.items() if c >= MIN_DOC_FREQ}
    toks = [[w for w in d if w in vocab] for d in toks]
    docs = [d for d in toks if d]
    keywords = {
        name: [w for w in ws if w in vocab]
        for name, ws in KEYWORD_SETS.items()
    }
    keywords = {name: ws for name, ws in keywords.items() if ws}
    return docs, keywords


def load_with_covariates():
    """Poliblog docs filtered to the shared vocab, with aligned rating and time."""
    if not POLIBLOG.exists():
        raise FileNotFoundError(
            f"expected poliblog corpus at {POLIBLOG}; keyatm offline parity needs it"
        )
    with open(POLIBLOG, newline="") as f:
        rows = list(csv.DictReader(f))
    toks_all = [r["text"].split() for r in rows]
    df = Counter()
    for d in toks_all:
        df.update(set(d))
    vocab = {w for w, c in df.items() if c >= MIN_DOC_FREQ}

    docs, rating, day = [], [], []
    for r, t in zip(rows, toks_all):
        kept = [w for w in t if w in vocab]
        if kept:
            docs.append(kept)
            rating.append(1.0 if r["rating"] == "Conservative" else 0.0)
            day.append(float(r["day"]))
    keywords = {n: [w for w in ws if w in vocab] for n, ws in KEYWORD_SETS.items()}
    keywords = {n: ws for n, ws in keywords.items() if ws}

    order = np.argsort(day, kind="stable")
    docs = [docs[i] for i in order]
    rating = np.array(rating)[order]
    day = np.array(day)[order]
    ranks = np.arange(len(day))
    time = (ranks * NUM_TIME_BINS // len(day) + 1).astype(int)
    return docs, keywords, rating, time


def r_keyatm_available():
    """True iff Rscript is on PATH and the keyATM package loads."""
    if shutil.which("Rscript") is None:
        return False
    try:
        out = subprocess.run(
            ["Rscript", "-e", 'cat(requireNamespace("keyATM", quietly=TRUE))'],
            capture_output=True, text=True, timeout=60,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return out.stdout.strip().endswith("TRUE")


def _read_r_phi(path, vocab):
    with open(path, newline="") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        cols = [h.strip('"') for h in header[1:]]
        rows = [[float(x) for x in row[1:]] for row in rdr]
    mat = np.array(rows)
    idx = {w: i for i, w in enumerate(cols)}
    out = np.zeros((mat.shape[0], len(vocab)))
    for j, w in enumerate(vocab):
        if w in idx:
            out[:, j] = mat[:, idx[w]]
    return out


def _read_theta(path):
    with open(path, newline="") as f:
        rdr = csv.reader(f)
        next(rdr)
        return np.array([[float(x) for x in row] for row in rdr])


def _best_alignment_cosine(a, b, return_pairs=False):
    k = a.shape[0]
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    sim = an @ bn.T
    used = set()
    total = 0.0
    pairs = []
    for i in np.argsort(-sim.max(axis=1)):
        for j in np.argsort(-sim[i]):
            if j not in used:
                used.add(j)
                total += sim[i, j]
                pairs.append((int(i), int(j), float(sim[i, j])))
                break
    return (total / k, pairs) if return_pairs else total / k


def _group_sign(theta, group):
    hi = theta[group == 1].mean(axis=0)
    lo = theta[group == 0].mean(axis=0)
    return np.sign(hi - lo)


def _trend_sign(theta, time):
    ts = np.unique(time)
    means = np.array([theta[time == t].mean(axis=0) for t in ts])
    tc = ts - ts.mean()
    slope = (tc[:, None] * (means - means.mean(0))).sum(0) / (tc**2).sum()
    return np.sign(slope)



# --- wave-2 shared scaffolding ---
def topic_word_on(model, vocab_order):
    """Return ``model.topic_word`` reordered onto ``vocab_order`` (K, len(vocab))."""
    vocab = list(model.vocabulary)
    idx = {w: i for i, w in enumerate(vocab)}
    tw = np.asarray(model.topic_word, dtype=float)
    out = np.zeros((tw.shape[0], len(vocab_order)))
    for j, w in enumerate(vocab_order):
        if w in idx:
            out[:, j] = tw[:, idx[w]]
    return out


def block_of_bw(word):
    """``b{B}w{i}`` -> B; returns None for non-block tokens (e.g. HLDA shared)."""
    if word.startswith("b") and "w" in word:
        try:
            return int(word.split("w")[0][1:])
        except ValueError:
            return None
    return None


def block_of_supervised(word):
    """SupervisedLDA corpus: ``a*`` -> block 0, ``g*`` -> block 1."""
    if word.startswith("a"):
        return 0
    if word.startswith("g"):
        return 1
    return None


def block_purity(topic_word, vocab, block_fn, top_n=5):
    """Mean fraction of each topic's top-``top_n`` words drawn from its dominant
    planted block, plus the count of distinct dominant blocks covered.

    A topic whose top words are scattered across blocks (a degenerate / shuffled
    fit) scores low purity; a clean planted recovery scores ~1.0 with coverage
    equal to the number of blocks.
    """
    tw = np.asarray(topic_word, dtype=float)
    purities = []
    dominant = []
    for k in range(tw.shape[0]):
        top = np.argsort(tw[k])[::-1][:top_n]
        blocks = [block_fn(vocab[j]) for j in top]
        blocks = [b for b in blocks if b is not None]
        if not blocks:
            purities.append(0.0)
            continue
        cnt = Counter(blocks)
        dom, n = cnt.most_common(1)[0]
        purities.append(n / len(blocks))
        dominant.append(dom)
    return float(np.mean(purities)), len(set(dominant))


def fit_detm(iters=40):
    import tbci

    docs, vocab = _planted_blocks(k=K, block=6, n=240, length=20, seed=0)
    _, word_emb = _planted_embeddings(k=K, block=6, seed=0)
    times = np.array([i % 4 for i in range(len(docs))])
    m = tbci.DETM(K, delta=0.005, hidden_size=32, lr=0.02, seed=42)
    m.fit(docs, word_emb, vocab, times=times, iters=iters)
    return m


def fit_supervisedlda(iters=25):
    import tbci

    docs, y = _supervised_corpus()
    m = tbci.SupervisedLDA(num_topics=2, seed=7)
    m.fit(docs, y, iters=iters, var_iters=15)
    return m, y


def emb_detm():
    return _planted_embeddings(k=K, block=6, seed=0)[1]


class Spec:
    """Per-model gold configuration."""

    def __init__(
        self,
        name,
        model_label,
        fit,
        *,
        block_fn=None,
        top_n=5,
        purity_bar=0.6,
        coverage_bar=2,
        cosine_bar=0.99,
        is_hlda=False,
        eff_paths_bar=2.0,
        corpus_desc="",
        embeddings=None,
        extra_meta=None,
    ):
        self.name = name
        self.model_label = model_label
        self.fit = fit
        self.block_fn = block_fn if block_fn is not None else block_of_bw
        self.top_n = top_n
        self.purity_bar = purity_bar
        self.coverage_bar = coverage_bar
        self.cosine_bar = cosine_bar
        self.is_hlda = is_hlda
        self.eff_paths_bar = eff_paths_bar
        self.corpus_desc = corpus_desc
        # ``embeddings``: a zero-arg callable returning the (V, E) word-embedding
        # matrix to FREEZE into the npz for the embedding models (ETM/DETM/
        # EmbeddingLDA), so the committed gold is self-contained.
        self.embeddings = embeddings
        self.extra_meta = extra_meta or {}

    def _fit_model(self):
        out = self.fit()
        return out[0] if isinstance(out, tuple) else out


def _measure(spec, model):
    """Return (vocab, topic_word_on_vocab, theta, n_topics, recovery_dict)."""
    vocab = list(model.vocabulary)
    tw = topic_word_on(model, vocab)
    if spec.is_hlda:
        theta, n_nodes = theta_from_doc_paths(model)
        eff = effective_topics(theta)
        recovery = {"effective_paths": float(eff), "num_nodes": int(n_nodes)}
        return vocab, tw, theta, int(n_nodes), recovery
    theta = np.asarray(model.doc_topic, dtype=float)
    pur, cov = block_purity(tw, vocab, spec.block_fn, spec.top_n)
    recovery = {"block_purity": float(pur), "blocks_covered": int(cov),
                "n_topics": int(tw.shape[0])}
    return vocab, tw, theta, int(tw.shape[0]), recovery


def _recovered(spec, recovery):
    if spec.is_hlda:
        return recovery["effective_paths"] >= spec.eff_paths_bar
    return (recovery["block_purity"] >= spec.purity_bar
            and recovery["blocks_covered"] >= spec.coverage_bar)


def run(spec, verbose: bool = True) -> dict:
    arrays, meta = load_gold(spec.name)
    gold_tw = arrays["topic_word"]
    gold_vocab = list(arrays["vocab"])
    cosine_bar = float(meta.get("cosine_bar", spec.cosine_bar))

    model = spec._fit_model()
    refit_tw = topic_word_on(model, gold_vocab)
    _, _, theta, n_topics, recovery = _measure(spec, model)

    cosine, _ = align_cosine(gold_tw, refit_tw)
    jaccard = top_word_jaccard(gold_tw, refit_tw, n=spec.top_n)
    recovered = _recovered(spec, recovery)

    assert_finite(theta, model=spec.name)
    if n_topics > 1:
        assert_healthy_theta(theta, n_topics, model=spec.name)

    result = {
        "cosine": cosine,
        "jaccard": jaccard,
        "cosine_bar": cosine_bar,
        "margin_over_bar": cosine - cosine_bar,
        "recovery": recovery,
        "recovered": bool(recovered),
        "passes": bool(cosine >= cosine_bar and recovered),
    }
    if verbose:
        print(f"gold: {meta.get('reference')}")
        print(f"  refit-vs-gold cosine : {cosine:.4f} (bar {cosine_bar:.2f}, "
              f"jaccard {jaccard:.3f})")
        print(f"  recovery             : {recovery} -> {'OK' if recovered else 'FAIL'}")
        print(f"  verdict: {'PASS' if result['passes'] else 'FAIL'} "
              f"(margin {result['margin_over_bar']:+.4f})")
    return result


# --- stm ---
def _load_stm():
    """Build the runner namespace for stm."""


    import csv
    import datetime
    import io
    import sys

    import numpy as np


    NAME = "stm"
    K = 20
    ITERS = 200
    CONV_TOL = 1e-5
    SPLINE_DF = 10
    PREVALENCE = "~ rating + s(day)"
    # Multimodality margin: tbci may land in a neighboring basin no further from R's
    # Spectral solution than R's own Spectral-vs-Random basins differ, plus this slack.
    # On well-identified poliblog the absolute cosine clears the bar comfortably.
    MARGIN = 0.15

    # R driver: reads space-joined docs + a numeric design matrix (intercept already
    # included) and fits stm with that matrix as `prevalence`, Spectral plus two
    # Random seeds. Exports each K x V topic-word matrix (vocab-named columns), plus,
    # for the Spectral fit, the posterior-mean theta (N x K), the topic-correlation
    # matrix (K x K), and the per-topic prevalence effect: the coefficient on the
    # rating covariate (design column 2) from regressing each topic's theta on the
    # SAME design X (a matched-design point regression, so any gap is the fit, not a
    # spline-basis or formula-coding difference).
    _R_DRIVER = r"""
    suppressMessages(library(stm))
    lines <- readLines(file.path(dir, "vdocs.txt"))
    toks  <- strsplit(lines, " ")
    vocab <- sort(unique(unlist(toks)))
    vmap  <- setNames(seq_along(vocab), vocab)
    documents <- lapply(toks, function(d) {
      tb <- table(d); idx <- as.integer(vmap[names(tb)]); o <- order(idx)
      matrix(as.integer(rbind(idx[o], as.integer(tb)[o])), nrow = 2)
    })
    X <- as.matrix(read.csv(file.path(dir, "design.csv")))  # intercept + covariates
    fit_of <- function(seed, init) {
      set.seed(seed)
      stm(documents, vocab, K = KVAL, prevalence = X, init.type = init, verbose = FALSE)
    }
    beta_mat <- function(f) { b <- exp(f$beta$logbeta[[1]]); colnames(b) <- vocab; b }
    fs <- fit_of(1, "Spectral")
    write.csv(beta_mat(fs), file.path(dir, "r_spectral.csv"), row.names = FALSE)
    write.csv(fs$theta,     file.path(dir, "r_theta.csv"),    row.names = FALSE)
    write.csv(topicCorr(fs)$cor, file.path(dir, "r_topiccorr.csv"), row.names = FALSE)
    rating_coef <- sapply(seq_len(KVAL),
                          function(k) lm.fit(X, fs$theta[, k])$coefficients[2])
    write.csv(data.frame(topic = seq_len(KVAL), rating_coef = rating_coef),
              file.path(dir, "r_effect.csv"), row.names = FALSE)
    write.csv(beta_mat(fit_of(11, "Random")), file.path(dir, "r_rand1.csv"), row.names = FALSE)
    write.csv(beta_mat(fit_of(22, "Random")), file.path(dir, "r_rand2.csv"), row.names = FALSE)
    write(vocab, file.path(dir, "r_vocab.txt"))
    cat("ok\n")
    """


    def _r_version() -> str:
        import subprocess

        try:
            out = subprocess.run(
                ["Rscript", "-e",
                 'cat(as.character(getRversion()), as.character(packageVersion("stm")))'],
                capture_output=True, text=True, timeout=60,
            )
            rv, sv = out.stdout.strip().split()
            return f"R {rv} / stm {sv}"
        except Exception:
            return "R / stm (version unknown)"


    def _design(rating_lib, day):
        """The ONE design matrix shared by both engines and its feature names.

        tbci auto-prepends an intercept and takes the bare covariates; R's
        matrix-prevalence path takes the intercept column explicitly. Returns
        ``(X_bare, feat_names, design_with_intercept)``.
        """
        from tbci.shared.design import spline

        spline_basis, _ = spline(day, df=SPLINE_DF)
        X = np.column_stack([rating_lib, spline_basis])
        feat_names = ["ratingLiberal"] + [f"day_s{j}" for j in range(spline_basis.shape[1])]
        design_with_intercept = np.column_stack([np.ones(len(rating_lib)), X])
        return X, feat_names, design_with_intercept


    def regenerate() -> None:
        if not r_available("stm"):
            print("Rscript with the 'stm' package not available; cannot regenerate.")
            sys.exit(1)

        docs, rating_lib, day, _ = poliblog_corpus()
        X, feat_names, design = _design(rating_lib, day)

        vdocs = docs_to_lines(docs)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["intercept"] + feat_names)
        for row in design:
            w.writerow(list(row))
        design_csv = buf.getvalue()

        out = run_rscript(
            _R_DRIVER.replace("KVAL", str(K)),
            files={"vdocs.txt": vdocs, "design.csv": design_csv},
            reads=["r_spectral.csv", "r_rand1.csv", "r_rand2.csv", "r_vocab.txt",
                   "r_theta.csv", "r_topiccorr.csv", "r_effect.csv"],
            timeout=1800,
        )
        r_vocab = out["r_vocab.txt"].split()
        r_spectral = read_r_beta_csv(out["r_spectral.csv"], r_vocab)
        r_rand1 = read_r_beta_csv(out["r_rand1.csv"], r_vocab)
        r_rand2 = read_r_beta_csv(out["r_rand2.csv"], r_vocab)
        r_theta = _read_float_csv(out["r_theta.csv"])                 # (N, K)
        r_corr = _read_float_csv(out["r_topiccorr.csv"])              # (K, K)
        r_effect = _read_float_csv(out["r_effect.csv"])[:, 1]         # rating_coef column

        # R's own seed-to-seed noise floor (Random-vs-Random) and the fair Spectral
        # basin yardstick (Spectral-vs-Random).
        noise_floor, _ = align_cosine(r_rand1, r_rand2)
        spec_vs_rand = 0.5 * (
            align_cosine(r_spectral, r_rand1)[0]
            + align_cosine(r_spectral, r_rand2)[0]
        )

        # tbci fit + the full aligned parity (theta / topic-corr / rating effect),
        # captured at regenerate time for the provenance log.
        model = _fit_tbci(docs, X, feat_names)
        parity = _aligned_parity(
            model, r_vocab, r_spectral, r_theta, r_corr, r_effect, X, feat_names
        )

        save_gold(
            NAME,
            # Only r_spectral is needed offline for the beta bar (and the non-vacuous
            # shuffle check); the Random betas fed the noise floor / Spectral-vs-Random
            # bar recorded in the JSON. r_theta/r_topiccorr/r_effect back the
            # whole-model parity (theta, Sigma-as-correlation, gamma-as-effect).
            # Floats stored as float32 to keep the fixture small.
            arrays={
                "r_spectral": r_spectral.astype(np.float32),
                "vocab": np.array(r_vocab, dtype=object),
                "corpus": np.array(docs_to_lines(docs), dtype=object),
                "design": design.astype(np.float64),
                "feat_names": np.array(feat_names, dtype=object),
                "r_theta": r_theta.astype(np.float32),
                "r_topiccorr": r_corr.astype(np.float32),
                "r_effect": r_effect.astype(np.float64),
            },
            meta={
                "reference": _r_version(),
                "model": "STM",
                "corpus": (
                    f"poliblog (examples/poliblog.csv), fixed-seed {POLIBLOG_N_DOCS}-doc "
                    f"subsample (seed {POLIBLOG_SEED}), vignette preprocessing"
                ),
                "num_docs": len(docs),
                "vocab_size": len(r_vocab),
                "K": K,
                "formula": PREVALENCE,
                "spline_df": SPLINE_DF,
                "init": "Spectral",
                "seeds": {"spectral": 1, "random_1": 11, "random_2": 22},
                "tbci_iters": ITERS,
                "convergence_tol": CONV_TOL,
                "date": datetime.date.today().isoformat(),
                "noise_floor_random_vs_random": noise_floor,
                "r_spectral_vs_random": spec_vs_rand,
                "margin": MARGIN,
                "tbci_vs_r_spectral_cosine": parity["beta_cosine"],
                "theta_cosine": parity["theta_cosine"],
                "topic_corr_cosine": parity["topic_corr_cosine"],
                "effect_corr": parity["effect_corr"],
                "effect_sign_agree": parity["effect_sign_agree"],
                "effect_sign_total": parity["effect_sign_total"],
                "pass_bar": "tbci cosine >= r_spectral_vs_random - margin",
            },
        )
        npz, js = gold_paths(NAME)
        print(f"wrote {npz.name} + {js.name}")
        print(f"  corpus: {len(docs)} docs, {len(r_vocab)} vocab, K={K}")
        print(f"  R noise floor (rand-vs-rand): {noise_floor:.4f}")
        print(f"  R Spectral-vs-Random:        {spec_vs_rand:.4f}")
        print(f"  tbci-vs-R Spectral cosine: {parity['beta_cosine']:.4f}")
        print(f"  theta cosine:                {parity['theta_cosine']:.4f}")
        print(f"  topic-correlation cosine:    {parity['topic_corr_cosine']:.4f}")
        print(f"  rating-effect correlation:   {parity['effect_corr']:.4f}")
        print(f"  effect sign agreement:       {parity['effect_sign_agree']}/{K}")


    def _read_float_csv(text: str) -> np.ndarray:
        """Parse a headered all-numeric CSV (R ``write.csv`` output) into a float array."""
        return np.genfromtxt(io.StringIO(text), delimiter=",", skip_header=1)


    def _fit_tbci(docs, X, feat_names):
        from tbci import STM

        model = STM(num_topics=K, init="spectral")
        model.fit(docs, X, prevalence_names=feat_names, iters=ITERS, convergence_tol=CONV_TOL)
        return model


    def _tbci_rating_effect(model, X, feat_names) -> np.ndarray:
        """Per-topic coefficient on the rating covariate from the matched-design point
        regression (tbci's estimate_effect on the point theta), for the effect gold."""
        from tbci.shared.effects import estimate_effect

        effs = estimate_effect(np.asarray(model.doc_topic), X, feature_names=feat_names)
        ri = effs[0].feature_names.index(feat_names[0])  # rating is the first covariate
        return np.array([e.coef[ri] for e in effs])


    def _aligned_parity(model, r_vocab, r_spectral, r_theta, r_corr, r_effect, X, feat_names):
        """Align tbci's topics onto R's (by beta cosine) and compare theta, the
        topic-correlation matrix, and the per-topic rating effect. gamma and Sigma
        live in the (K-1) reference space and are not simply permutable, so we validate
        their interpretable K-space forms: the composition effect (for gamma) and the
        topic correlation (for Sigma)."""
        t_beta = _to_r_vocab(np.asarray(model.topic_word), list(model.vocabulary), r_vocab)
        beta_cos, perm = align_cosine(r_spectral, t_beta)

        # theta: mean per-document cosine between R's and tbci's (aligned) doc-topic rows.
        t_theta = np.asarray(model.doc_topic)[:, perm]
        tn = t_theta / (np.linalg.norm(t_theta, axis=1, keepdims=True) + 1e-12)
        rn = r_theta / (np.linalg.norm(r_theta, axis=1, keepdims=True) + 1e-12)
        theta_cos = float(np.mean(np.sum(rn * tn, axis=1)))

        # topic correlation (Sigma's interpretable form): off-diagonal cosine.
        t_corr = np.asarray(model.topic_correlation)[np.ix_(perm, perm)]
        iu = np.triu_indices(K, k=1)
        a, b = r_corr[iu], t_corr[iu]
        corr_cos = float(a @ b / ((np.linalg.norm(a) + 1e-12) * (np.linalg.norm(b) + 1e-12)))

        # rating effect (gamma's interpretable form): correlation + sign agreement across topics.
        t_eff = _tbci_rating_effect(model, X, feat_names)[perm]
        if np.std(r_effect) > 0 and np.std(t_eff) > 0:
            eff_corr = float(np.corrcoef(r_effect, t_eff)[0, 1])
        else:
            eff_corr = float("nan")
        sign_agree = int(np.sum(np.sign(r_effect) == np.sign(t_eff)))

        return {
            "beta_cosine": beta_cos,
            "theta_cosine": theta_cos,
            "topic_corr_cosine": corr_cos,
            "effect_corr": eff_corr,
            "effect_sign_agree": sign_agree,
            "effect_sign_total": K,
        }


    def _to_r_vocab(raw: np.ndarray, vocab: list[str], r_vocab: list[str]) -> np.ndarray:
        idx = {w: i for i, w in enumerate(vocab)}
        out = np.zeros((raw.shape[0], len(r_vocab)))
        for j, w in enumerate(r_vocab):
            if w in idx:
                out[:, j] = raw[:, idx[w]]
        return out


    def run(verbose: bool = True) -> dict:
        """Offline compare: load committed gold, fit tbci, return metrics."""
        arrays, meta = load_gold(NAME)
        r_spectral = arrays["r_spectral"]
        r_vocab = list(arrays["vocab"])
        spec_vs_rand = float(meta.get("r_spectral_vs_random", 0.0))
        noise_floor = float(meta.get("noise_floor_random_vs_random", 0.0))

        # Refit on the EXACT corpus + design matrix frozen in the gold (offline; no R).
        docs = lines_to_docs(str(arrays["corpus"]))
        X = arrays["design"][:, 1:]  # drop the intercept column (tbci re-adds it)
        feat_names = list(arrays["feat_names"])

        model = _fit_tbci(docs, X, feat_names)
        t_beta = _to_r_vocab(np.asarray(model.topic_word), list(model.vocabulary), r_vocab)

        spectral_cosine, _ = align_cosine(r_spectral, t_beta)
        jaccard = top_word_jaccard(r_spectral, t_beta, n=10)
        bar = spec_vs_rand - MARGIN

        result = {
            "spectral_cosine": spectral_cosine,
            "top_word_jaccard": jaccard,
            "r_spectral_vs_random": spec_vs_rand,
            "noise_floor": noise_floor,
            "bar": bar,
            "margin_over_bar": spectral_cosine - bar,
            "passes": bool(spectral_cosine >= bar),
            "vocab_size": len(r_vocab),
            "n_docs": len(docs),
        }

        # Whole-model parity, gated when the extended gold is present (theta,
        # Sigma-as-topic-correlation, gamma-as-rating-effect). These back the doc
        # claims the beta-only gold used to leave unverified.
        if "r_theta" in arrays:
            parity = _aligned_parity(
                model, r_vocab, r_spectral,
                np.asarray(arrays["r_theta"], dtype=np.float64),
                np.asarray(arrays["r_topiccorr"], dtype=np.float64),
                np.asarray(arrays["r_effect"], dtype=np.float64),
                X, feat_names,
            )
            result.update(parity)
            # Bars: theta and topic-correlation are high-agreement K-space quantities;
            # the effect correlation is the substantive-conclusion bar. Set below the
            # regenerate-time values (theta 0.967, topic-corr 0.983, effect 0.977) with
            # generous headroom for cross-platform EM drift (the tbci refit can land
            # in a slightly different basin under a different BLAS).
            result["theta_passes"] = bool(parity["theta_cosine"] >= 0.85)
            result["corr_passes"] = bool(parity["topic_corr_cosine"] >= 0.85)
            result["effect_passes"] = bool(parity["effect_corr"] >= 0.80)
            result["passes"] = bool(
                result["passes"] and result["theta_passes"]
                and result["corr_passes"] and result["effect_passes"]
            )

        if verbose:
            print(f"corpus: {result['n_docs']} docs, {result['vocab_size']} vocab (gold: {meta.get('reference')})")
            print(f"  tbci-vs-R Spectral cosine : {spectral_cosine:.4f}")
            print(f"  top-10 Jaccard              : {jaccard:.4f}")
            if "theta_cosine" in result:
                print(f"  theta cosine                : {result['theta_cosine']:.4f} (bar 0.85)")
                print(f"  topic-correlation cosine    : {result['topic_corr_cosine']:.4f} (bar 0.85)")
                print(f"  rating-effect correlation   : {result['effect_corr']:.4f} (bar 0.80)")
                print(f"  effect sign agreement       : {result['effect_sign_agree']}/{result['effect_sign_total']}")
            print(f"  R Spectral-vs-Random        : {spec_vs_rand:.4f}")
            print(f"  R rand-vs-rand noise floor  : {noise_floor:.4f}")
            print(f"  bar (spec_vs_rand - {MARGIN}) : {bar:.4f}")
            print(f"  verdict: {'PASS' if result['passes'] else 'FAIL'} (margin {result['margin_over_bar']:+.4f})")
        return result

    return run


run_stm = _load_stm()



# --- ctm ---
def _load_ctm():
    """Build the runner namespace for ctm."""


    import datetime
    import sys

    import numpy as np


    NAME = "ctm"
    K = 20
    ITERS = 200
    MARGIN = 0.15

    # R driver: fits stm with prevalence=NULL (a CTM) Spectral + two Random seeds.
    _R_DRIVER = r"""
    suppressMessages(library(stm))
    lines <- readLines(file.path(dir, "vdocs.txt"))
    toks  <- strsplit(lines, " ")
    vocab <- sort(unique(unlist(toks)))
    vmap  <- setNames(seq_along(vocab), vocab)
    documents <- lapply(toks, function(d) {
      tb <- table(d); idx <- as.integer(vmap[names(tb)]); o <- order(idx)
      matrix(as.integer(rbind(idx[o], as.integer(tb)[o])), nrow = 2)
    })
    beta_of <- function(seed, init) {
      f <- stm(documents, vocab, K = KVAL, prevalence = NULL, init.type = init,
               seed = seed, verbose = FALSE)
      b <- exp(f$beta$logbeta[[1]]); colnames(b) <- vocab; b
    }
    write.csv(beta_of(1, "Spectral"), file.path(dir, "r_spectral.csv"), row.names = FALSE)
    write.csv(beta_of(11, "Random"),  file.path(dir, "r_rand1.csv"),    row.names = FALSE)
    write.csv(beta_of(22, "Random"),  file.path(dir, "r_rand2.csv"),    row.names = FALSE)
    write(vocab, file.path(dir, "r_vocab.txt"))
    cat("ok\n")
    """


    def _r_version() -> str:
        import subprocess

        try:
            out = subprocess.run(
                ["Rscript", "-e",
                 'cat(as.character(getRversion()), as.character(packageVersion("stm")))'],
                capture_output=True, text=True, timeout=60,
            )
            rv, sv = out.stdout.strip().split()
            return f"R {rv} / stm {sv}"
        except Exception:
            return "R / stm (version unknown)"


    def _to_r_vocab(raw: np.ndarray, vocab: list[str], r_vocab: list[str]) -> np.ndarray:
        idx = {w: i for i, w in enumerate(vocab)}
        out = np.zeros((raw.shape[0], len(r_vocab)))
        for j, w in enumerate(r_vocab):
            if w in idx:
                out[:, j] = raw[:, idx[w]]
        return out


    def _tbci_cosine(docs, r_vocab, r_spectral) -> float:
        from tbci import CTM

        model = CTM(num_topics=K, init="spectral")
        model.fit(docs, iters=ITERS)
        t_beta = _to_r_vocab(np.asarray(model.topic_word), list(model.vocabulary), r_vocab)
        return align_cosine(r_spectral, t_beta)[0]


    def regenerate() -> None:
        if not r_available("stm"):
            print("Rscript with the 'stm' package not available; cannot regenerate.")
            sys.exit(1)

        docs, _, _, _ = poliblog_corpus()
        vdocs = docs_to_lines(docs)

        out = run_rscript(
            _R_DRIVER.replace("KVAL", str(K)),
            files={"vdocs.txt": vdocs},
            reads=["r_spectral.csv", "r_rand1.csv", "r_rand2.csv", "r_vocab.txt"],
            timeout=1800,
        )
        r_vocab = out["r_vocab.txt"].split()
        r_spectral = read_r_beta_csv(out["r_spectral.csv"], r_vocab)
        r_rand1 = read_r_beta_csv(out["r_rand1.csv"], r_vocab)
        r_rand2 = read_r_beta_csv(out["r_rand2.csv"], r_vocab)

        noise_floor, _ = align_cosine(r_rand1, r_rand2)
        spec_vs_rand = 0.5 * (
            align_cosine(r_spectral, r_rand1)[0]
            + align_cosine(r_spectral, r_rand2)[0]
        )
        t_cos = _tbci_cosine(docs, r_vocab, r_spectral)

        save_gold(
            NAME,
            # Only r_spectral is needed offline (and for the non-vacuous shuffle
            # check); the Random betas were used here for the noise floor /
            # Spectral-vs-Random bar (recorded in the JSON), so they're not
            # committed. beta as float32 keeps the fixture small.
            arrays={
                "r_spectral": r_spectral.astype(np.float32),
                "vocab": np.array(r_vocab, dtype=object),
                "corpus": np.array(docs_to_lines(docs), dtype=object),
            },
            meta={
                "reference": _r_version(),
                "model": "CTM (R stm with prevalence=NULL)",
                "corpus": (
                    f"poliblog (examples/poliblog.csv), fixed-seed {POLIBLOG_N_DOCS}-doc "
                    f"subsample (seed {POLIBLOG_SEED}), vignette preprocessing"
                ),
                "num_docs": len(docs),
                "vocab_size": len(r_vocab),
                "K": K,
                "formula": None,
                "init": "Spectral",
                "seeds": {"spectral": 1, "random_1": 11, "random_2": 22},
                "tbci_iters": ITERS,
                "date": datetime.date.today().isoformat(),
                "noise_floor_random_vs_random": noise_floor,
                "r_spectral_vs_random": spec_vs_rand,
                "margin": MARGIN,
                "tbci_vs_r_spectral_cosine": t_cos,
                "pass_bar": "tbci cosine >= r_spectral_vs_random - margin",
            },
        )
        npz, js = gold_paths(NAME)
        print(f"wrote {npz.name} + {js.name}")
        print(f"  corpus: {len(docs)} docs, {len(r_vocab)} vocab, K={K}")
        print(f"  R noise floor (rand-vs-rand): {noise_floor:.4f}")
        print(f"  R Spectral-vs-Random:        {spec_vs_rand:.4f}")
        print(f"  tbci-vs-R Spectral cosine: {t_cos:.4f}")


    def run(verbose: bool = True) -> dict:
        arrays, meta = load_gold(NAME)
        r_spectral = arrays["r_spectral"]
        r_vocab = list(arrays["vocab"])
        spec_vs_rand = float(meta.get("r_spectral_vs_random", 0.0))
        noise_floor = float(meta.get("noise_floor_random_vs_random", 0.0))

        # Refit on the EXACT corpus frozen in the gold (offline; no R).
        docs = lines_to_docs(str(arrays["corpus"]))
        from tbci import CTM

        model = CTM(num_topics=K, init="spectral")
        model.fit(docs, iters=ITERS)
        t_beta = _to_r_vocab(np.asarray(model.topic_word), list(model.vocabulary), r_vocab)

        spectral_cosine, _ = align_cosine(r_spectral, t_beta)
        jaccard = top_word_jaccard(r_spectral, t_beta, n=10)
        bar = spec_vs_rand - MARGIN

        result = {
            "spectral_cosine": spectral_cosine,
            "top_word_jaccard": jaccard,
            "r_spectral_vs_random": spec_vs_rand,
            "noise_floor": noise_floor,
            "bar": bar,
            "margin_over_bar": spectral_cosine - bar,
            "passes": bool(spectral_cosine >= bar),
            "vocab_size": len(r_vocab),
            "n_docs": len(docs),
        }
        if verbose:
            print(f"corpus: {result['n_docs']} docs, {result['vocab_size']} vocab (gold: {meta.get('reference')})")
            print(f"  tbci-vs-R Spectral cosine : {spectral_cosine:.4f}")
            print(f"  top-10 Jaccard              : {jaccard:.4f}")
            print(f"  R Spectral-vs-Random        : {spec_vs_rand:.4f}")
            print(f"  R rand-vs-rand noise floor  : {noise_floor:.4f}")
            print(f"  bar (spec_vs_rand - {MARGIN}) : {bar:.4f}")
            print(f"  verdict: {'PASS' if result['passes'] else 'FAIL'} (margin {result['margin_over_bar']:+.4f})")
        return result

    return run


run_ctm = _load_ctm()



# --- lda ---
def _load_lda():
    """Build the runner namespace for lda."""


    import datetime
    import sys

    import numpy as np


    NAME = "lda"

    ITERS = 800
    # Optimize-on case (#713-#4): hyperparameter optimization on in both engines and a
    # terminal tbci estimator, so the Wallach alpha/beta optimizer is actually
    # exercised rather than the optimize-off, snapshot-averaged path above.
    ITERS_OPT = 1000
    OPT_INTERVAL = 50
    TOP_N = 6
    # tbci clears MALLET's own seed-to-seed floor by a comfortable margin on this
    # well-identified planted corpus; the slack absorbs RNG basin differences.
    MARGIN = 0.10


    def _corpus():
        """The planted five-topic corpus from the live script (deterministic)."""
        return mallet_parity.planted_corpus(seed=0)


    def _tbci_phi(docs, k, vocab):
        """Fit tbci LDA and return its topic-word matrix aligned to ``vocab``."""
        from tbci import LDA

        model = LDA(num_topics=k, seed=1, optimize_interval=0)
        model.fit(docs, iters=ITERS, num_samples=5, sample_interval=25)
        oi = {w: i for i, w in enumerate(model.vocabulary)}
        phi = np.zeros((k, len(vocab)))
        for j, w in enumerate(vocab):
            if w in oi:
                phi[:, j] = np.asarray(model.topic_word)[:, oi[w]]
        return phi


    def _tbci_phi_optimized(docs, k, vocab):
        """Fit tbci LDA with hyperparameter optimization ON and a terminal estimator
        (num_samples=1), aligned to ``vocab``; also return (alpha_sum, beta)."""
        from tbci import LDA

        model = LDA(num_topics=k, seed=1, optimize_interval=OPT_INTERVAL, burn_in=200)
        model.fit(docs, iters=ITERS_OPT, num_samples=1)
        oi = {w: i for i, w in enumerate(model.vocabulary)}
        phi = np.zeros((k, len(vocab)))
        for j, w in enumerate(vocab):
            if w in oi:
                phi[:, j] = np.asarray(model.topic_word)[:, oi[w]]
        return phi, float(np.sum(model.alpha)), float(model.beta)


    def regenerate() -> None:
        if not mallet_parity.mallet_available():
            print("mallet CLI not available; cannot regenerate.")
            sys.exit(1)

        docs, k = _corpus()

        # Two MALLET seeds: one frozen as gold, the pair for the seed-to-seed floor.
        mal_phi, vocab = mallet_parity._mallet_phi(docs, k, ITERS, seed=1)
        mal_phi2, vocab2 = mallet_parity._mallet_phi(docs, k, ITERS, seed=2)

        # Align the second run onto the gold run over the shared vocab.
        vi = {w: j for j, w in enumerate(vocab)}
        mal_phi2_aligned = np.zeros_like(mal_phi)
        for j, w in enumerate(vocab2):
            if w in vi:
                mal_phi2_aligned[:, vi[w]] = mal_phi2[:, j]
        mallet_self_cos, _ = align_cosine(mal_phi, mal_phi2_aligned)
        mallet_self_jacc = top_word_jaccard(mal_phi, mal_phi2_aligned, n=TOP_N)

        # tbci fit summary captured at regenerate time for the provenance log.
        t_phi = _tbci_phi(docs, k, vocab)
        tbci_cos, _ = align_cosine(mal_phi, t_phi)
        tbci_jacc = top_word_jaccard(mal_phi, t_phi, n=TOP_N)

        # Optimize-on gold (#713-#4): MALLET with --optimize-interval 50, two seeds for
        # its own optimize-on floor, plus tbci's terminal optimize-on fit.
        mal_phi_opt, vocab_opt = mallet_parity._mallet_phi(
            docs, k, ITERS_OPT, seed=1, optimize_interval=OPT_INTERVAL)
        mal_phi_opt2, vocab_opt2 = mallet_parity._mallet_phi(
            docs, k, ITERS_OPT, seed=2, optimize_interval=OPT_INTERVAL)
        vi_opt = {w: j for j, w in enumerate(vocab_opt)}
        mal_phi_opt2_aligned = np.zeros_like(mal_phi_opt)
        for j, w in enumerate(vocab_opt2):
            if w in vi_opt:
                mal_phi_opt2_aligned[:, vi_opt[w]] = mal_phi_opt2[:, j]
        mallet_opt_self_cos, _ = align_cosine(mal_phi_opt, mal_phi_opt2_aligned)
        mallet_opt_self_jacc = top_word_jaccard(mal_phi_opt, mal_phi_opt2_aligned, n=TOP_N)
        t_phi_opt, t_alpha_sum, t_beta = _tbci_phi_optimized(docs, k, vocab_opt)
        tbci_opt_cos, _ = align_cosine(mal_phi_opt, t_phi_opt)
        tbci_opt_jacc = top_word_jaccard(mal_phi_opt, t_phi_opt, n=TOP_N)

        save_gold(
            NAME,
            arrays={
                "mallet_phi": mal_phi.astype(np.float32),
                "vocab": np.array(vocab, dtype=object),
                "corpus": np.array(docs_to_lines(docs), dtype=object),
                "k": np.array(k),
                "mallet_phi_opt": mal_phi_opt.astype(np.float32),
                "vocab_opt": np.array(vocab_opt, dtype=object),
            },
            meta={
                "reference": f"Java MALLET {mallet_parity.mallet_home()}",
                "model": "LDA (collapsed Gibbs / SparseLDA)",
                "corpus": ("planted five-topic fixture, 250 docs x 12 tokens, disjoint "
                           "six-word vocabularies (from parity/mallet_parity.py "
                           "planted_corpus)"),
                "num_docs": len(docs),
                "vocab_size": len(vocab),
                "K": int(k),
                "iters": ITERS,
                "top_n": TOP_N,
                "seeds": {"gold": 1, "noise_floor": 2},
                "margin": MARGIN,
                "mallet_self_cosine": mallet_self_cos,
                "mallet_self_jaccard": mallet_self_jacc,
                "tbci_cosine": tbci_cos,
                "tbci_jaccard": tbci_jacc,
                "optimize_interval": OPT_INTERVAL,
                "iters_opt": ITERS_OPT,
                "mallet_opt_self_cosine": mallet_opt_self_cos,
                "mallet_opt_self_jaccard": mallet_opt_self_jacc,
                "tbci_opt_cosine": tbci_opt_cos,
                "tbci_opt_jaccard": tbci_opt_jacc,
                "tbci_opt_alpha_sum": t_alpha_sum,
                "tbci_opt_beta": t_beta,
                "date": datetime.date.today().isoformat(),
                "pass_bar": ("aligned topic-word cosine AND top-word jaccard vs MALLET "
                             ">= MALLET's own seed-to-seed floor - margin"),
                "kind": "cross-implementation (Java MALLET SparseLDA)",
            },
        )
        npz, js = gold_paths(NAME)
        print(f"wrote {npz.name} + {js.name} ({npz.stat().st_size} bytes)")
        print(f"  MALLET self cosine  : {mallet_self_cos:.4f}   jaccard: {mallet_self_jacc:.4f}")
        print(f"  tbci vs MALLET cos: {tbci_cos:.4f}   jaccard: {tbci_jacc:.4f}")
        print(f"  [optimize on] MALLET self cos: {mallet_opt_self_cos:.4f} "
              f"jacc: {mallet_opt_self_jacc:.4f}")
        print(f"  [optimize on] tbci vs MALLET cos: {tbci_opt_cos:.4f} "
              f"jacc: {tbci_opt_jacc:.4f}  (alpha_sum {t_alpha_sum:.4f}, beta {t_beta:.4f})")


    def run(verbose: bool = True) -> dict:
        arrays, meta = load_gold(NAME)
        mal_phi = arrays["mallet_phi"].astype(np.float64)
        vocab = list(arrays["vocab"])
        docs = lines_to_docs(str(arrays["corpus"]))
        k = int(arrays["k"])
        margin = float(meta.get("margin", MARGIN))
        self_cos = float(meta.get("mallet_self_cosine", 0.0))
        self_jacc = float(meta.get("mallet_self_jaccard", 0.0))

        t_phi = _tbci_phi(docs, k, vocab)
        cos, _ = align_cosine(mal_phi, t_phi)
        jacc = top_word_jaccard(mal_phi, t_phi, n=TOP_N)

        cos_bar = self_cos - margin
        jacc_bar = self_jacc - margin
        result = {
            "cosine": cos,
            "jaccard": jacc,
            "mallet_self_cosine": self_cos,
            "mallet_self_jaccard": self_jacc,
            "cosine_bar": cos_bar,
            "jaccard_bar": jacc_bar,
            "cosine_margin": cos - cos_bar,
            "jaccard_margin": jacc - jacc_bar,
            "passes": bool(cos >= cos_bar and jacc >= jacc_bar),
        }

        # Optimize-on gold (#713-#4), present in golds regenerated after the Wallach
        # optimizer landed. Exercises tbci's terminal optimize-on fit against MALLET
        # with --optimize-interval 50.
        if "mallet_phi_opt" in arrays:
            mal_phi_opt = arrays["mallet_phi_opt"].astype(np.float64)
            vocab_opt = list(arrays["vocab_opt"])
            opt_self_cos = float(meta.get("mallet_opt_self_cosine", 0.0))
            opt_self_jacc = float(meta.get("mallet_opt_self_jaccard", 0.0))
            t_phi_opt, t_alpha_sum, t_beta = _tbci_phi_optimized(docs, k, vocab_opt)
            opt_cos, _ = align_cosine(mal_phi_opt, t_phi_opt)
            opt_jacc = top_word_jaccard(mal_phi_opt, t_phi_opt, n=TOP_N)
            opt_cos_bar = opt_self_cos - margin
            opt_jacc_bar = opt_self_jacc - margin
            opt_passes = bool(opt_cos >= opt_cos_bar and opt_jacc >= opt_jacc_bar)
            result.update({
                "opt_cosine": opt_cos,
                "opt_jaccard": opt_jacc,
                "opt_cosine_bar": opt_cos_bar,
                "opt_jaccard_bar": opt_jacc_bar,
                "opt_alpha_sum": t_alpha_sum,
                "opt_beta": t_beta,
                "opt_passes": opt_passes,
            })
            result["passes"] = result["passes"] and opt_passes

        if verbose:
            print(f"gold: {meta.get('reference')}")
            print(f"  tbci cosine vs MALLET  : {cos:.4f} "
                  f"(MALLET self {self_cos:.4f}, bar {cos_bar:.4f})")
            print(f"  tbci jaccard vs MALLET : {jacc:.4f} "
                  f"(MALLET self {self_jacc:.4f}, bar {jacc_bar:.4f})")
            if "opt_cosine" in result:
                print(f"  [optimize on] tbci cosine : {result['opt_cosine']:.4f} "
                      f"(bar {result['opt_cosine_bar']:.4f}), jaccard "
                      f"{result['opt_jaccard']:.4f} (bar {result['opt_jaccard_bar']:.4f}); "
                      f"alpha_sum {result['opt_alpha_sum']:.4f}, beta {result['opt_beta']:.4f}")
            print(f"  verdict: {'PASS' if result['passes'] else 'FAIL'} "
                  f"(cos margin {result['cosine_margin']:+.4f}, "
                  f"jacc margin {result['jaccard_margin']:+.4f})")
        return result

    return run


run_lda = _load_lda()



# --- dmr ---
def _load_dmr():
    """Build the runner namespace for dmr."""


    import collections
    import datetime
    import os
    import shutil
    import subprocess
    import sys
    import tempfile

    import numpy as np


    NAME = "dmr"

    K = 2
    ITERS = 800
    NUM_DOCS = 160
    # tbci clears MALLET's own seed-to-seed topic floor by a comfortable margin on
    # this well-identified corpus.
    MARGIN = 0.10

    _ANIMAL = "cat dog fish bird horse cow".split()
    _SPACE = "planet star moon rocket comet galaxy".split()


    def _corpus(seed: int = 0):
        """Synthetic two-cluster corpus + binary covariate (deterministic)."""
        rng = np.random.default_rng(seed)
        docs, cov = [], []
        for _ in range(NUM_DOCS):
            x = int(rng.integers(0, 2))
            docs.append(list(rng.choice(_SPACE if x else _ANIMAL, 8)))
            cov.append(x)
        return docs, cov


    def _mallet_dmr(docs, cov, iters, seed):
        """Run the Java DMRDriver; return (phi (K,W), lambda (K,2 icpt+is_space), words)."""
        if not mallet_parity._ensure_compiled("DMRDriver"):
            raise RuntimeError("could not compile DMRDriver")
        cp = mallet_parity._classpath()
        here = mallet_parity.HERE

        d = tempfile.mkdtemp()
        try:
            inp = os.path.join(d, "in.txt")
            oc, op = os.path.join(d, "c.txt"), os.path.join(d, "p.txt")
            with open(inp, "w") as f:
                for toks, x in zip(docs, cov):
                    f.write(f"is_space={x}\t{' '.join(toks)}\n")
            subprocess.run(
                ["java", "-cp", f"{cp}:{here}", "DMRDriver", inp, str(K), str(iters),
                 str(seed), oc, op],
                check=True, capture_output=True, text=True,
            )
            tw = collections.defaultdict(dict)
            wset = set()
            for ln in open(oc):
                p = ln.split("\t")
                if len(p) >= 3:
                    tw[int(p[0])][p[1]] = float(p[2])
                    wset.add(p[1])
            plines = open(op).read().splitlines()
            lam = np.array([[float(x) for x in ln.split()] for ln in plines[1:]])
        finally:
            shutil.rmtree(d, ignore_errors=True)

        words = sorted(wset)
        W = len(words)
        phi = np.zeros((K, W))
        for t in range(K):
            for j, w in enumerate(words):
                phi[t, j] = tw[t].get(w, 0.0)
            s = phi[t].sum()
            if s:
                phi[t] /= s
        return phi, lam, words


    def _space_topic(phi, words):
        sc = [sum(phi[t, words.index(w)] for w in _SPACE if w in words) for t in range(K)]
        return int(np.argmax(sc))


    def _tbci_fit(docs, cov, words):
        """Fit tbci DMR; return (phi (K,W) aligned to words, feature_effects)."""
        from tbci import DMR

        model = DMR(num_topics=K, seed=1, optimize_interval=25, burn_in=50)
        model.fit(docs, np.array(cov, float)[:, None], feature_names=["is_space"],
                  iters=ITERS, num_samples=5, sample_interval=25)
        oi = {w: i for i, w in enumerate(model.vocabulary)}
        phi = np.zeros((K, len(words)))
        for j, w in enumerate(words):
            if w in oi:
                phi[:, j] = np.asarray(model.topic_word)[:, oi[w]]
        s = phi.sum(axis=1, keepdims=True)
        phi = phi / np.where(s == 0, 1, s)
        return phi, np.asarray(model.feature_effects)


    def regenerate() -> None:
        if not mallet_parity.java_drivers_available():
            print("mallet jars / javac not available; cannot regenerate.")
            sys.exit(1)

        docs, cov = _corpus()

        mal_phi, mal_lam, words = _mallet_dmr(docs, cov, ITERS, seed=1)
        mal_phi2, _, words2 = _mallet_dmr(docs, cov, ITERS, seed=2)

        # Align run 2 onto run 1 over the shared word set.
        wi = {w: j for j, w in enumerate(words)}
        mal_phi2_aligned = np.zeros_like(mal_phi)
        for j, w in enumerate(words2):
            if w in wi:
                mal_phi2_aligned[:, wi[w]] = mal_phi2[:, j]
        mallet_self_cos = float(
            (_row_normalize(mal_phi) @ _row_normalize(mal_phi2_aligned).T)
            .max(axis=1).mean()
        )

        ms = _space_topic(mal_phi, words)
        mallet_effect = float(mal_lam[ms, 1] - mal_lam[1 - ms, 1])

        # tbci fit summary captured at regenerate time for the provenance log.
        t_phi, t_fe = _tbci_fit(docs, cov, words)
        tbci_cos = float(
            (_row_normalize(mal_phi) @ _row_normalize(t_phi).T)
            .max(axis=1).mean()
        )
        os_ = _space_topic(t_phi, words)
        tbci_effect = float(t_fe[os_, 1] - t_fe[1 - os_, 1])

        save_gold(
            NAME,
            arrays={
                "mallet_phi": mal_phi.astype(np.float32),
                "mallet_lambda": mal_lam.astype(np.float64),
                "words": np.array(words, dtype=object),
                "corpus": np.array(docs_to_lines(docs), dtype=object),
                "covariate": np.array(cov, dtype=np.int64),
            },
            meta={
                "reference": f"Java MALLET {mallet_parity.mallet_home()} (DMRDriver.java)",
                "model": "DMR (Dirichlet-Multinomial Regression LDA)",
                "corpus": ("synthetic two-cluster fixture, 160 docs x 8 tokens, binary "
                           "is_space covariate switching animal/space vocab (from "
                           "parity/mallet_parity.py dmr_parity)"),
                "num_docs": len(docs),
                "vocab_size": len(words),
                "K": K,
                "iters": ITERS,
                "seeds": {"gold": 1, "noise_floor": 2},
                "margin": MARGIN,
                "mallet_self_cosine": mallet_self_cos,
                "mallet_effect": mallet_effect,
                "tbci_cosine": tbci_cos,
                "tbci_effect": tbci_effect,
                "date": datetime.date.today().isoformat(),
                "pass_bar": ("aligned topic cosine vs MALLET >= MALLET's own "
                             "seed-to-seed floor - margin, AND both effects "
                             "(space-minus-animal is_space weight) > 1.0"),
                "kind": "cross-implementation (Java MALLET DMRTopicModel)",
            },
        )
        npz, js = gold_paths(NAME)
        print(f"wrote {npz.name} + {js.name} ({npz.stat().st_size} bytes)")
        print(f"  MALLET self cosine  : {mallet_self_cos:.4f}")
        print(f"  tbci vs MALLET cos: {tbci_cos:.4f}")
        print(f"  effect MALLET={mallet_effect:+.2f}  tbci={tbci_effect:+.2f}")


    def run(verbose: bool = True) -> dict:
        arrays, meta = load_gold(NAME)
        mal_phi = arrays["mallet_phi"].astype(np.float64)
        words = list(arrays["words"])
        docs = lines_to_docs(str(arrays["corpus"]))
        cov = list(arrays["covariate"])
        margin = float(meta.get("margin", MARGIN))
        self_cos = float(meta.get("mallet_self_cosine", 0.0))
        mallet_effect = float(meta.get("mallet_effect", 0.0))

        t_phi, t_fe = _tbci_fit(docs, cov, words)
        cos = float(
            (_row_normalize(mal_phi) @ _row_normalize(t_phi).T)
            .max(axis=1).mean()
        )
        os_ = _space_topic(t_phi, words)
        tbci_effect = float(t_fe[os_, 1] - t_fe[1 - os_, 1])

        cos_bar = self_cos - margin
        result = {
            "cosine": cos,
            "cosine_bar": cos_bar,
            "cosine_margin": cos - cos_bar,
            "mallet_self_cosine": self_cos,
            "mallet_effect": mallet_effect,
            "tbci_effect": tbci_effect,
            "passes": bool(cos >= cos_bar and mallet_effect > 1.0 and tbci_effect > 1.0),
        }
        if verbose:
            print(f"gold: {meta.get('reference')}")
            print(f"  tbci cosine vs MALLET : {cos:.4f} "
                  f"(MALLET self {self_cos:.4f}, bar {cos_bar:.4f})")
            print(f"  effect MALLET={mallet_effect:+.2f}  tbci={tbci_effect:+.2f} "
                  "(both must be > 1.0)")
            print(f"  verdict: {'PASS' if result['passes'] else 'FAIL'} "
                  f"(cos margin {result['cosine_margin']:+.4f})")
        return result

    return run


run_dmr = _load_dmr()



# --- gdmr ---
def _load_gdmr():
    """Build the runner namespace for gdmr."""


    import datetime
    import sys

    import numpy as np


    NAME = "gdmr"

    # --------------------------------------------------------------------------- #
    # Corpus + config (taken verbatim from parity/test_gdmr_tomotopy.py)
    # --------------------------------------------------------------------------- #
    _VOCAB_A = ["planet", "star", "moon", "rocket", "orbit"]   # space words
    _VOCAB_B = ["cat", "dog", "fish", "bird", "mouse"]         # animal words

    NUM_TOPICS = 2
    SEED = 0
    N = 300
    DOC_LEN = 10
    DEGREES = [2]   # 1-D metadata, Legendre degree 2
    ITERS = 500
    SIGMA = 1.0
    SIGMA0 = 3.0
    # decay > 0 exercises the per-dimension higher-order shrinkage (#426): with sigma
    # != sigma0 AND decay > 0 this parity distinguishes the corrected prior from the
    # old sigma/sigma0-swapped, geometric-decay one, which a decay=0 config could not.
    DECAY = 0.5
    BURN_IN = 100

    # tdf evaluation grid (verbatim from the live script).
    EVAL_XS = np.linspace(0.05, 0.95, 20)

    # Pearson-correlation pass margin below tomotopy's own seed-to-seed tdf floor.
    MARGIN = 0.15


    def _make_corpus(n=N, doc_length=DOC_LEN, seed=SEED):
        """Synthetic two-cluster corpus; metadata > 0.5 draws space words."""
        rng = np.random.default_rng(seed)
        xs = rng.uniform(0.0, 1.0, size=n)
        docs = []
        for x in xs:
            vocab = _VOCAB_A if x > 0.5 else _VOCAB_B
            docs.append(rng.choice(vocab, size=doc_length).tolist())
        return docs, xs.reshape(-1, 1)


    # --------------------------------------------------------------------------- #
    # tomotopy reference
    # --------------------------------------------------------------------------- #
    def _tomotopy_available() -> bool:
        try:
            import tomotopy  # noqa: F401
            return True
        except Exception:
            return False


    def _tomotopy_version() -> str:
        try:
            import tomotopy
            return f"tomotopy {tomotopy.__version__}"
        except Exception:
            return "tomotopy (version unknown)"


    def _fit_tomotopy(docs, metadata, seed):
        import tomotopy as tp

        mdl = tp.GDMRModel(
            tw=tp.TermWeight.ONE, k=NUM_TOPICS, degrees=DEGREES,
            sigma=SIGMA, sigma0=SIGMA0, decay=DECAY, seed=seed, min_cf=0, min_df=0,
        )
        for doc, x in zip(docs, metadata[:, 0].tolist()):
            mdl.add_doc(doc, numeric_metadata=[float(x)])
        mdl.burn_in = BURN_IN
        mdl.train(ITERS, show_progress=False)
        return mdl


    def _tomotopy_tdf(mdl, xs):
        """tdf curve over the grid; returns (len(xs), K), row-normalized."""
        curves = []
        for x in xs:
            probs = np.array(mdl.tdf([float(x)]))
            probs = probs / probs.sum()
            curves.append(probs)
        return np.stack(curves, axis=0)


    def _tomotopy_space_topic(mdl):
        vocab = list(mdl.used_vocabs)
        tw = np.array([mdl.get_topic_word_dist(k) for k in range(NUM_TOPICS)])
        mass = [sum(tw[t, vocab.index(w)] for w in _VOCAB_A if w in vocab)
                for t in range(NUM_TOPICS)]
        return int(np.argmax(mass))


    def _tomotopy_space_word_dist(mdl, space_idx):
        """Space-topic word distribution aligned to ``_VOCAB_A + _VOCAB_B`` order."""
        vocab = list(mdl.used_vocabs)
        row = np.array(mdl.get_topic_word_dist(space_idx))
        full = _VOCAB_A + _VOCAB_B
        out = np.zeros(len(full))
        for j, w in enumerate(full):
            if w in vocab:
                out[j] = row[vocab.index(w)]
        return out


    # --------------------------------------------------------------------------- #
    # tbci fit (shared by regenerate + offline compare)
    # --------------------------------------------------------------------------- #
    def _fit_tbci(docs, metadata):
        import tbci

        m = tbci.GDMR(
            num_topics=NUM_TOPICS, degrees=DEGREES, sigma=SIGMA, sigma0=SIGMA0,
            decay=DECAY, seed=SEED, optimize_interval=25, burn_in=BURN_IN,
        )
        m.fit(docs, metadata, iters=ITERS, num_samples=5, sample_interval=20)
        return m


    def _tbci_tdf(model, xs):
        pts = np.asarray(xs).reshape(-1, 1)
        return model.tdf(pts, normalize=True)


    def _tbci_space_topic(model):
        vocab = model.vocabulary
        tw = model.topic_word
        mass = [sum(tw[t, vocab.index(w)] for w in _VOCAB_A if w in vocab)
                for t in range(model.num_topics)]
        return int(np.argmax(mass))


    def _tbci_space_word_dist(model, space_idx):
        vocab = model.vocabulary
        row = np.asarray(model.topic_word)[space_idx]
        full = _VOCAB_A + _VOCAB_B
        out = np.zeros(len(full))
        for j, w in enumerate(full):
            if w in vocab:
                out[j] = row[vocab.index(w)]
        return out


    # --------------------------------------------------------------------------- #
    # regenerate
    # --------------------------------------------------------------------------- #
    def regenerate() -> None:
        if not _tomotopy_available():
            print("tomotopy not available; cannot regenerate.")
            sys.exit(1)

        docs, metadata = _make_corpus()

        # Two tomotopy seeds: one frozen as gold, the pair for the noise floor.
        m1 = _fit_tomotopy(docs, metadata, seed=SEED)
        m2 = _fit_tomotopy(docs, metadata, seed=SEED + 100)

        s1 = _tomotopy_space_topic(m1)
        s2 = _tomotopy_space_topic(m2)
        tdf1 = _tomotopy_tdf(m1, EVAL_XS)[:, s1]
        tdf2 = _tomotopy_tdf(m2, EVAL_XS)[:, s2]
        tomotopy_self_r = float(np.corrcoef(tdf1, tdf2)[0, 1])
        word1 = _tomotopy_space_word_dist(m1, s1)

        # tbci fit summary captured at regenerate time for the provenance log.
        tm = _fit_tbci(docs, metadata)
        t_space = _tbci_space_topic(tm)
        t_tdf = _tbci_tdf(tm, EVAL_XS)[:, t_space]
        t_word = _tbci_space_word_dist(tm, t_space)
        tbci_r = float(np.corrcoef(tdf1, t_tdf)[0, 1])
        word_cos = float(
            np.dot(word1, t_word)
            / ((np.linalg.norm(word1) * np.linalg.norm(t_word)) + 1e-12)
        )

        save_gold(
            NAME,
            arrays={
                "space_tdf": tdf1.astype(np.float64),
                "space_word": word1.astype(np.float64),
                "eval_xs": EVAL_XS.astype(np.float64),
                "full_vocab": np.array(_VOCAB_A + _VOCAB_B, dtype=object),
            },
            meta={
                "reference": _tomotopy_version(),
                "model": "GDMR (g-DMR, Lee & Song 2020)",
                "corpus": ("synthetic two-cluster, 300 docs x 10 tokens, 1-D metadata "
                           "in [0,1] switching space/animal vocab (from "
                           "parity/test_gdmr_tomotopy.py)"),
                "num_docs": len(docs),
                "num_topics": NUM_TOPICS,
                "degrees": DEGREES,
                "sigma": SIGMA,
                "sigma0": SIGMA0,
                "iters": ITERS,
                "burn_in": BURN_IN,
                "seeds": {"gold": SEED, "noise_floor": SEED + 100},
                "margin": MARGIN,
                "tomotopy_tdf_self_r": tomotopy_self_r,
                "tbci_tdf_r": tbci_r,
                "tbci_word_cosine": word_cos,
                "date": datetime.date.today().isoformat(),
                "pass_bar": ("tbci space-topic tdf Pearson r vs tomotopy >= "
                             "tomotopy_tdf_self_r - margin, AND space-word cosine >= 0.9"),
                "kind": "cross-implementation (tomotopy GDMRModel)",
            },
        )
        npz, js = gold_paths(NAME)
        print(f"wrote {npz.name} + {js.name} ({npz.stat().st_size} bytes)")
        print(f"  tomotopy tdf self-r : {tomotopy_self_r:.4f}")
        print(f"  tbci  tdf r       : {tbci_r:.4f}")
        print(f"  tbci  word cosine : {word_cos:.4f}")


    # --------------------------------------------------------------------------- #
    # offline compare
    # --------------------------------------------------------------------------- #
    def run(verbose: bool = True) -> dict:
        arrays, meta = load_gold(NAME)
        gold_tdf = arrays["space_tdf"]
        gold_word = arrays["space_word"]
        xs = arrays["eval_xs"]
        margin = float(meta.get("margin", MARGIN))
        self_r = float(meta.get("tomotopy_tdf_self_r", 0.0))

        docs, metadata = _make_corpus()
        tm = _fit_tbci(docs, metadata)
        t_space = _tbci_space_topic(tm)
        t_tdf = _tbci_tdf(tm, xs)[:, t_space]
        t_word = _tbci_space_word_dist(tm, t_space)

        tdf_r = float(np.corrcoef(gold_tdf, t_tdf)[0, 1])
        word_cos = float(
            np.dot(gold_word, t_word)
            / ((np.linalg.norm(gold_word) * np.linalg.norm(t_word)) + 1e-12)
        )
        bar = self_r - margin
        result = {
            "tdf_r": tdf_r,
            "word_cosine": word_cos,
            "tomotopy_tdf_self_r": self_r,
            "bar": bar,
            "margin_over_bar": tdf_r - bar,
            "passes": bool(tdf_r >= bar and word_cos >= 0.9),
        }
        if verbose:
            print(f"gold: {meta.get('reference')}")
            print(f"  tbci tdf r vs tomotopy : {tdf_r:.4f} "
                  f"(tomotopy self {self_r:.4f}, bar {bar:.4f})")
            print(f"  space-word cosine        : {word_cos:.4f} (bar 0.9)")
            print(f"  verdict: {'PASS' if result['passes'] else 'FAIL'} "
                  f"(tdf margin {result['margin_over_bar']:+.4f})")
        return result

    return run


run_gdmr = _load_gdmr()



# --- sage ---
def _load_sage():
    """Build the runner namespace for sage."""


    import datetime
    import sys

    import numpy as np


    NAME = "sage"

    # --------------------------------------------------------------------------- #
    # Corpus + config (taken verbatim from tests/test_sage.py)
    # --------------------------------------------------------------------------- #
    _EN_WEATHER = ["rain", "sun", "cloud", "wind", "storm"]
    _DE_WEATHER = ["regen", "sonne", "wolke", "sturm", "nebel"]
    _EN_FOOD = ["bread", "cheese", "wine", "apple", "meat"]
    _DE_FOOD = ["brot", "kaese", "wein", "apfel", "fleisch"]

    _EN_VOCAB = set(_EN_WEATHER) | set(_EN_FOOD)
    _DE_VOCAB = set(_DE_WEATHER) | set(_DE_FOOD)

    NUM_TOPICS = 2
    N_PER_CELL = 50
    CORPUS_SEED = 42
    FIT_SEED = 1
    ITERS = 300
    NUM_SAMPLES = 3
    SAMPLE_INTERVAL = 10
    OPTIMIZE_INTERVAL = 25
    BURN_IN = 50

    # Self-consistency cosine bar (refit vs frozen): SAGE's Gibbs fit is deterministic
    # under a fixed seed, so the refit should match the gold essentially bit-for-bit;
    # the bar leaves a small margin for platform float noise. The shuffled-matrix
    # non-vacuous check shows a wrong matrix falls far below this.
    COSINE_BAR = 0.99


    def _make_bilingual_corpus(n_per_cell=N_PER_CELL, seed=CORPUS_SEED):
        """Bilingual 2-topic x 2-group corpus with disjoint per-group vocab."""
        rng = np.random.default_rng(seed)
        docs, groups = [], []
        for _ in range(n_per_cell):
            docs.append(rng.choice(_EN_WEATHER, size=10).tolist()
                        + rng.choice(_EN_FOOD, size=2).tolist())
            groups.append("en")
        for _ in range(n_per_cell):
            docs.append(rng.choice(_EN_FOOD, size=10).tolist()
                        + rng.choice(_EN_WEATHER, size=2).tolist())
            groups.append("en")
        for _ in range(n_per_cell):
            docs.append(rng.choice(_DE_WEATHER, size=10).tolist()
                        + rng.choice(_DE_FOOD, size=2).tolist())
            groups.append("de")
        for _ in range(n_per_cell):
            docs.append(rng.choice(_DE_FOOD, size=10).tolist()
                        + rng.choice(_DE_WEATHER, size=2).tolist())
            groups.append("de")
        return docs, groups


    def _fit_tbci(docs, groups):
        from tbci import SAGE

        model = SAGE(num_topics=NUM_TOPICS, seed=FIT_SEED,
                     optimize_interval=OPTIMIZE_INTERVAL, burn_in=BURN_IN)
        model.fit(docs, groups, iters=ITERS, num_samples=NUM_SAMPLES,
                  sample_interval=SAMPLE_INTERVAL)
        return model


    def _group_topic_word(model, vocab_order):
        """tbci SAGE topic_word is (K, G, V); reorder V columns onto ``vocab_order``
        and return (K, G, len(vocab_order))."""
        vocab = list(model.vocabulary)
        idx = {w: i for i, w in enumerate(vocab)}
        tw = np.asarray(model.topic_word)  # (K, G, V)
        K, G, _ = tw.shape
        out = np.zeros((K, G, len(vocab_order)))
        for j, w in enumerate(vocab_order):
            if w in idx:
                out[:, :, j] = tw[:, :, idx[w]]
        return out


    def _flatten_kg(tw_kg):
        """(K, G, V) -> (K*G, V) so the Hungarian alignment treats each (topic, group)
        distribution as one row to match across two fits."""
        K, G, V = tw_kg.shape
        return tw_kg.reshape(K * G, V)


    def _recovery_invariants(model):
        """Planted structure: each topic's en top-words are English, de top-words are
        German, and the two sets are near-disjoint. Returns a dict of booleans/scores."""
        en_ok = de_ok = disjoint_ok = True
        for t in range(NUM_TOPICS):
            en = {w for w in model.top_words(7, topic=t, group="en")}
            de = {w for w in model.top_words(7, topic=t, group="de")}
            en_ok &= en <= _EN_VOCAB
            de_ok &= de <= _DE_VOCAB
            disjoint_ok &= len(en & de) <= 1
        return {"en_words_english": bool(en_ok),
                "de_words_german": bool(de_ok),
                "groups_disjoint": bool(disjoint_ok)}


    # --------------------------------------------------------------------------- #
    # regenerate
    # --------------------------------------------------------------------------- #
    def regenerate() -> None:
        docs, groups = _make_bilingual_corpus()
        vocab_order = sorted(_EN_VOCAB | _DE_VOCAB)

        model = _fit_tbci(docs, groups)
        tw_kg = _group_topic_word(model, vocab_order)
        inv = _recovery_invariants(model)
        # groups property is sorted -> ['de', 'en']
        group_order = list(model.groups)

        save_gold(
            NAME,
            arrays={
                "topic_word_kg": tw_kg.astype(np.float64),  # (K, G, V)
                "vocab": np.array(vocab_order, dtype=object),
                "groups": np.array(group_order, dtype=object),
            },
            meta={
                "reference": "tbci SAGE (self-consistency / planted-recovery gold)",
                "model": "SAGE (Eisenstein, Ahmed & Xing 2011)",
                "corpus": ("synthetic bilingual 2-topic x 2-group, disjoint per-group "
                           "vocab, 200 docs (from tests/test_sage.py)"),
                "num_docs": len(docs),
                "num_topics": NUM_TOPICS,
                "num_groups": len(group_order),
                "groups": group_order,
                "corpus_seed": CORPUS_SEED,
                "fit_seed": FIT_SEED,
                "iters": ITERS,
                "num_samples": NUM_SAMPLES,
                "sample_interval": SAMPLE_INTERVAL,
                "optimize_interval": OPTIMIZE_INTERVAL,
                "burn_in": BURN_IN,
                "cosine_bar": COSINE_BAR,
                "recovery_invariants": inv,
                "date": datetime.date.today().isoformat(),
                "kind": ("PLANTED self-consistency gold (NO external reference exists "
                         "for SAGE). Validates reproducibility + planted bilingual "
                         "structure recovery; non-vacuous via the shuffle check."),
                "pass_bar": ("refit-vs-gold aligned (topic,group) cosine >= cosine_bar "
                             "AND all recovery invariants true"),
            },
        )
        npz, js = gold_paths(NAME)
        print(f"wrote {npz.name} + {js.name} ({npz.stat().st_size} bytes)")
        print(f"  recovery invariants: {inv}")


    # --------------------------------------------------------------------------- #
    # offline compare
    # --------------------------------------------------------------------------- #
    def run(verbose: bool = True) -> dict:
        arrays, meta = load_gold(NAME)
        gold_kg = arrays["topic_word_kg"]
        vocab_order = list(arrays["vocab"])
        bar = float(meta.get("cosine_bar", COSINE_BAR))

        docs, groups = _make_bilingual_corpus()
        model = _fit_tbci(docs, groups)
        refit_kg = _group_topic_word(model, vocab_order)

        cosine, _ = align_cosine(_flatten_kg(gold_kg), _flatten_kg(refit_kg))
        inv = _recovery_invariants(model)
        recovered = all(inv.values())

        result = {
            "cosine": cosine,
            "bar": bar,
            "margin_over_bar": cosine - bar,
            "recovery_invariants": inv,
            "passes": bool(cosine >= bar and recovered),
        }
        if verbose:
            print(f"gold: {meta.get('reference')}")
            print(f"  refit-vs-gold (topic,group) cosine : {cosine:.4f} (bar {bar:.2f})")
            print(f"  recovery invariants                : {inv}")
            print(f"  verdict: {'PASS' if result['passes'] else 'FAIL'} "
                  f"(margin {result['margin_over_bar']:+.4f})")
        return result

    return run


run_sage = _load_sage()



# --- dtm ---
def _load_dtm():
    """Build the runner namespace for dtm."""


    import datetime
    import sys

    import numpy as np


    NAME = "dtm"

    NUM_TOPICS = 2
    NUM_TIMES = 4
    N_PER_CELL = 150
    DOC_LEN = 12
    CORPUS_SEED = 0
    CHAIN_VARIANCE = 0.1
    TOPICA_ITERS = 40
    GENSIM_PASSES = 15
    GENSIM_SEED = 1
    # Stable topic anchor and drift band (word ids in the vocab w0..w19).
    _DRIFT_BAND = list(range(10))      # w0..w9
    _STABLE_WORDS = [10, 11, 12, 13]   # w10..w13
    VOCAB = [f"w{i}" for i in range(20)]

    # Per-slice, per-topic cosine pass bar. On the smooth-drift design both engines
    # agree at ~0.999, so a 0.90 bar is cleared by a wide margin while still failing
    # a shuffled / wrong matrix (shown by the non-vacuous test).
    COSINE_BAR = 0.90


    def _make_corpus(seed=CORPUS_SEED):
        """Smooth-drift corpus: drift topic mass slides along w0..w9 across slices,
        stable topic anchored on w10..w13. Returns (docs, times)."""
        rng = np.random.default_rng(seed)
        docs, times = [], []
        for s in range(NUM_TIMES):
            center = 1.5 + 6.0 * s / (NUM_TIMES - 1)  # 1.5 -> 7.5
            for _ in range(N_PER_CELL):
                idx = np.clip(np.round(rng.normal(center, 1.0, size=DOC_LEN)).astype(int),
                              0, len(_DRIFT_BAND) - 1)
                docs.append([VOCAB[i] for i in idx])
                times.append(s)
                docs.append([VOCAB[i] for i in rng.choice(_STABLE_WORDS, size=DOC_LEN)])
                times.append(s)
        return docs, times


    # --------------------------------------------------------------------------- #
    # gensim reference
    # --------------------------------------------------------------------------- #
    def _gensim_available() -> bool:
        try:
            import gensim.corpora  # noqa: F401
            import gensim.models   # noqa: F401
            return True
        except Exception:
            return False


    def _gensim_version() -> str:
        try:
            import gensim
            return f"gensim {gensim.__version__}"
        except Exception:
            return "gensim (version unknown)"


    def _fit_gensim(docs, times):
        """Fit gensim LdaSeqModel; return a (K, T, V) topic-word array aligned to VOCAB."""
        from gensim.corpora import Dictionary
        from gensim.models import LdaSeqModel

        order = sorted(range(len(times)), key=lambda i: times[i])
        docs_sorted = [docs[i] for i in order]
        time_slice = [sum(1 for t in times if t == s) for s in range(NUM_TIMES)]
        dct = Dictionary(docs_sorted)
        corpus = [dct.doc2bow(d) for d in docs_sorted]
        m = LdaSeqModel(corpus=corpus, id2word=dct, time_slice=time_slice,
                        num_topics=NUM_TOPICS, chain_variance=CHAIN_VARIANCE,
                        passes=GENSIM_PASSES, random_state=GENSIM_SEED)

        out = np.zeros((NUM_TOPICS, NUM_TIMES, len(VOCAB)))
        for k in range(NUM_TOPICS):
            for t in range(NUM_TIMES):
                p = np.exp(m.topic_chains[k].e_log_prob[:, t])
                p = p / p.sum()
                for wid, w in enumerate(VOCAB):
                    if w in dct.token2id:
                        out[k, t, wid] = p[dct.token2id[w]]
        return out


    # --------------------------------------------------------------------------- #
    # tbci fit (shared by regenerate + offline compare)
    # --------------------------------------------------------------------------- #
    def _fit_tbci(docs, times):
        """Fit tbci DTM; return a (K, T, V) topic-word array aligned to VOCAB."""
        import tbci

        m = tbci.DTM(num_topics=NUM_TOPICS, chain_variance=CHAIN_VARIANCE,
                       seed=GENSIM_SEED)
        m.fit(docs, times, iters=TOPICA_ITERS)
        tv = list(m.vocabulary)
        idx = {w: i for i, w in enumerate(tv)}
        out = np.zeros((NUM_TOPICS, m.num_times, len(VOCAB)))
        for t in range(m.num_times):
            row = np.asarray(m.topic_word(t))  # (K, V_tbci)
            for wid, w in enumerate(VOCAB):
                if w in idx:
                    out[:, t, wid] = row[:, idx[w]]
        return out


    def _aligned_per_slice_cosine(gold_ktv, refit_ktv):
        """Align topics by their first-slice rows, then mean per-slice/per-topic cosine.
        Returns (mean_cosine, min_cosine, perm)."""
        g0 = gold_ktv[:, 0, :]
        r0 = refit_ktv[:, 0, :]
        _, perm = align_cosine(g0, r0)
        refit = refit_ktv[perm]
        cos = []
        for k in range(gold_ktv.shape[0]):
            for t in range(gold_ktv.shape[1]):
                a, b = gold_ktv[k, t], refit[k, t]
                cos.append(float(np.dot(a, b)
                                 / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        return float(np.mean(cos)), float(np.min(cos)), perm


    # --------------------------------------------------------------------------- #
    # regenerate
    # --------------------------------------------------------------------------- #
    def regenerate() -> None:
        if not _gensim_available():
            print("gensim not available; cannot regenerate.")
            sys.exit(1)

        docs, times = _make_corpus()
        gold_ktv = _fit_gensim(docs, times)

        # tbci fit summary captured at regenerate time for the provenance log.
        refit_ktv = _fit_tbci(docs, times)
        mean_cos, min_cos, _ = _aligned_per_slice_cosine(gold_ktv, refit_ktv)

        save_gold(
            NAME,
            arrays={
                "topic_word_ktv": gold_ktv.astype(np.float32),  # (K, T, V)
                "vocab": np.array(VOCAB, dtype=object),
                "corpus": np.array(docs_to_lines(docs), dtype=object),
                "times": np.array(times, dtype=np.int32),
            },
            meta={
                "reference": _gensim_version(),
                "model": "DTM (Blei & Lafferty 2006)",
                "corpus": ("synthetic smooth-drift, 4 time slices x 300 docs, drift "
                           "topic mass sliding along w0..w9, stable topic on w10..w13"),
                "num_docs": len(docs),
                "num_topics": NUM_TOPICS,
                "num_times": NUM_TIMES,
                "vocab_size": len(VOCAB),
                "chain_variance": CHAIN_VARIANCE,
                "tbci_iters": TOPICA_ITERS,
                "gensim_passes": GENSIM_PASSES,
                "seeds": {"corpus": CORPUS_SEED, "gensim": GENSIM_SEED,
                          "tbci": GENSIM_SEED},
                "cosine_bar": COSINE_BAR,
                "tbci_mean_cosine": mean_cos,
                "tbci_min_cosine": min_cos,
                "date": datetime.date.today().isoformat(),
                "kind": "cross-implementation (gensim LdaSeqModel)",
                "pass_bar": ("tbci per-slice/per-topic topic-word cosine vs gensim, "
                             "minimum across all (topic, slice) >= cosine_bar"),
                "note": ("Uses a SMOOTH Gaussian-random-walk drift, the regime DTM "
                         "models. An abrupt planted drift is not well-identified "
                         "across implementations (the drifting chain disagrees)."),
            },
        )
        npz, js = gold_paths(NAME)
        print(f"wrote {npz.name} + {js.name} ({npz.stat().st_size} bytes)")
        print(f"  tbci vs gensim mean cosine {mean_cos:.4f}  min {min_cos:.4f}")


    # --------------------------------------------------------------------------- #
    # offline compare
    # --------------------------------------------------------------------------- #
    def run(verbose: bool = True) -> dict:
        arrays, meta = load_gold(NAME)
        gold_ktv = arrays["topic_word_ktv"].astype(np.float64)
        bar = float(meta.get("cosine_bar", COSINE_BAR))

        docs = lines_to_docs(str(arrays["corpus"]))
        times = arrays["times"].tolist()
        refit_ktv = _fit_tbci(docs, times)

        mean_cos, min_cos, _ = _aligned_per_slice_cosine(gold_ktv, refit_ktv)
        result = {
            "mean_cosine": mean_cos,
            "min_cosine": min_cos,
            "bar": bar,
            "margin_over_bar": min_cos - bar,
            "passes": bool(min_cos >= bar),
        }
        if verbose:
            print(f"gold: {meta.get('reference')}")
            print(f"  tbci vs gensim mean cosine : {mean_cos:.4f}")
            print(f"  minimum (topic, slice) cosine: {min_cos:.4f} (bar {bar:.2f})")
            print(f"  verdict: {'PASS' if result['passes'] else 'FAIL'} "
                  f"(margin {result['margin_over_bar']:+.4f})")
        return result

    return run


run_dtm = _load_dtm()



# --- detm ---
def _load_detm():
    """Build the runner namespace for detm."""


    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


    SPEC = Spec(
        "detm",
        "DETM (Dieng, Ruiz & Blei 2019, dynamic embedded)",
        fit_detm,
        block_fn=block_of_bw, top_n=5, purity_bar=0.6, coverage_bar=4,
        embeddings=emb_detm,
        corpus_desc="planted K=4 block corpus (block=6, 240 docs, 4 time slices) + planted block-axis word embeddings (frozen in npz)",
    )


    def regenerate() -> None:
        regenerate(SPEC)


    def runner(verbose: bool = True) -> dict:
        return run(SPEC, verbose=verbose)

    return runner


run_detm = _load_detm()



# --- tot ---
def _load_tot():
    """Build the runner namespace for tot."""


    import datetime
    import os
    import sys

    import numpy as np

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


    NAME = "tot"

    # --- planted synthetic corpus -------------------------------------------------
    K = 3                    # topics
    BLOCK = 6                # words per topic block
    V = K * BLOCK            # vocabulary size
    DOCS_PER_TOPIC = 60
    DOC_LEN = 20
    CORPUS_SEED = 694
    TOPIC_SPREAD = 0.12      # P(a topic-t token comes from another block) -> phi overlap
    # Planted per-topic Beta over normalized [0,1] time: early, middle, late.
    PLANTED_PSI = np.array([[2.0, 5.0], [5.0, 5.0], [5.0, 2.0]])
    ALPHA = 50.0 / K         # paper default
    BETA = 0.1               # paper default


    def _words_for_topic(t: int) -> list[str]:
        return [f"w{t * BLOCK + i}" for i in range(BLOCK)]


    def build_corpus():
        """Return (docs, times, vocab, planted_block, planted_psi) deterministically."""
        rng = np.random.default_rng(CORPUS_SEED)
        docs: list[list[str]] = []
        times: list[float] = []
        planted_block: list[int] = []
        for t in range(K):
            a, b = PLANTED_PSI[t]
            for _ in range(DOCS_PER_TOPIC):
                toks = []
                for _ in range(DOC_LEN):
                    wt = t if rng.random() >= TOPIC_SPREAD else int(rng.integers(0, K))
                    toks.append(_words_for_topic(wt)[int(rng.integers(0, BLOCK))])
                docs.append(toks)
                # timestamp drawn from the topic's planted Beta, then mapped to a wide
                # arbitrary numeric range (years) to exercise min-max normalization.
                u = float(rng.beta(a, b))
                times.append(1900.0 + 100.0 * u)
                planted_block.append(t)
        vocab = sorted({w for d in docs for w in d}, key=lambda w: int(w[1:]))
        return docs, times, vocab, np.array(planted_block), PLANTED_PSI.copy()


    def regenerate():
        docs, times, vocab, planted_block, planted_psi = build_corpus()
        # planted phi as one-hot blocks (uniform within a block), for a cosine target.
        phi = np.zeros((K, V))
        for t in range(K):
            for i in range(BLOCK):
                phi[t, t * BLOCK + i] = 1.0 / BLOCK
        meta = {
            "model": "topics_over_time",
            "reference": "planted continuous-time + scipy.stats.beta numerical check",
            "generated": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "K": K, "V": V, "n_docs": len(docs),
            "alpha": ALPHA, "beta": BETA,
            "corpus_seed": CORPUS_SEED, "topic_spread": TOPIC_SPREAD,
            "vocab": vocab,
            "docs": docs,
            "times": times,
        }
        save_gold(
            NAME,
            {"phi": phi, "planted_block": planted_block, "planted_psi": planted_psi},
            meta,
        )
        print(f"[{NAME}] wrote gold: planted K={K} V={V} docs={len(docs)}; "
              f"planted psi (early/mid/late)=\n{planted_psi}")


    def _beta_mode(a: float, b: float) -> float:
        """Mode of Beta(a,b) on [0,1] (mirrors src/topics_over_time.rs::beta_peak): interior
        when a>1,b>1; boundary for a monotone density; NaN for U-shaped (a<1,b<1) or uniform.
        A unit shape with the other <1 is still monotone (Beta(1,b<1) increases -> mode 1)."""
        if a > 1 and b > 1:
            return (a - 1.0) / (a + b - 2.0)
        if (a < 1 and b < 1) or (a == 1 and b == 1):
            return float("nan")
        if a <= 1 and b >= 1:
            return 0.0
        return 1.0


    def run():
        """Offline: fit tbci ToT on the SAME corpus and check recovery + Beta numerics."""
        arrays, meta = load_gold(NAME)
        phi_g = arrays["phi"]
        planted_block = arrays["planted_block"]
        planted_psi = arrays["planted_psi"]
        docs = meta["docs"]
        times = meta["times"]
        vocab = meta["vocab"]

        try:
            import tbci
        except ImportError:
            print(f"[{NAME}] tbci not importable; skipping compare.")
            return
        if not hasattr(tbci, "TopicsOverTime"):
            print(f"[{NAME}] tbci.TopicsOverTime not built yet; gold is ready. Skipping.")
            return

        m = tbci.TopicsOverTime(K, alpha=meta["alpha"], beta=meta["beta"], seed=13).fit(
            docs, times=times, iters=1000
        )

        # tbci phi mapped into gold `vocab` column order.
        tv_idx = {w: i for i, w in enumerate(m.vocabulary)}
        tw = np.asarray(m.topic_word)
        phi_t = np.zeros((K, len(vocab)))
        for j, w in enumerate(vocab):
            if w in tv_idx:
                phi_t[:, j] = tw[:, tv_idx[w]]
        phi_t = phi_t / phi_t.sum(axis=1, keepdims=True)

        # Align recovered topics to the planted blocks by phi, reuse the permutation for time.
        cos, perm = align_cosine(phi_t, phi_g)

        psi = np.asarray(m.topic_time)          # (K, 2) in normalized time
        mean_norm = psi[:, 0] / psi.sum(axis=1)
        # planted time centers (Beta mean) in normalized units, ordered early<mid<late.
        planted_mean = planted_psi[:, 0] / planted_psi.sum(axis=1)

        # aligned recovered means vs planted centers. align_cosine returns perm with
        # perm[tbci_topic] = planted_topic, so scatter (not gather) into planted order.
        aligned_mean = np.empty(K)
        aligned_mean[perm] = mean_norm
        center_corr = float(np.corrcoef(aligned_mean, planted_mean)[0, 1])
        order_ok = bool(np.array_equal(np.argsort(aligned_mean), np.argsort(planted_mean)))

        print(f"[{NAME}] phi aligned cosine     = {cos:.3f}")
        print(f"[{NAME}] time center corr        = {center_corr:.3f}")
        print(f"[{NAME}] temporal order recovered = {order_ok}  "
              f"(planted mean {np.round(planted_mean,3)} -> recovered {np.round(aligned_mean,3)})")

        # Independent recompute of psi by numpy method-of-moments. tbci estimates psi from
        # per-token assignment counts n_dk; those are exactly recoverable from the reported
        # (smoothed) doc_topic via n_dk = doc_topic*(len_d + alpha_sum) - alpha, so numpy can
        # reconstruct the token counts and redo the MoM from scratch. This checks tbci's
        # Rust MoM arithmetic against an independent implementation on the same weighting,
        # rather than against tbci itself. (A hard argmax grouping would NOT match, because
        # each topic's token-time distribution is softly contaminated by the corpus's
        # cross-block spread — the reconstruction captures that; argmax does not.)
        tn = (np.asarray(times) - min(times)) / (max(times) - min(times))
        dt = np.asarray(m.doc_topic)
        lens = np.array([len(d) for d in docs], dtype=float)
        alpha_k = meta["alpha"]
        alpha_sum = alpha_k * K
        n_dk = np.clip(dt * (lens[:, None] + alpha_sum) - alpha_k, 0.0, None)  # ~integer counts
        mom_ok = True
        for kk in range(K):
            w = n_dk[:, kk]
            tot = w.sum()
            a_t, b_t = psi[kk]
            if tot < 5:
                continue
            mu = float((w * tn).sum() / tot)
            var = float((w * tn * tn).sum() / tot - mu * mu)
            span = mu * (1.0 - mu)
            if var <= 0 or var >= span:
                continue  # both would fall back to uniform; not a numeric comparison
            c = span / var - 1.0
            a_np, b_np = mu * c, (1.0 - mu) * c
            if abs(a_np - a_t) / max(a_t, 1.0) > 0.05 or abs(b_np - b_t) / max(b_t, 1.0) > 0.05:
                mom_ok = False
        print(f"[{NAME}] independent numpy-MoM psi match = {mom_ok}")

        # Independent numerical Beta reference (scipy): (1) psi are proper Beta densities
        # (grid pdf integrates to 1); (2) scipy's analytic mean equals tbci's mean_norm;
        # (3) tbci's reported peak equals the analytic mode mapped to original units. If
        # scipy is absent the check is SKIPPED (it does NOT count toward PARITY OK).
        beta_ok = None
        try:
            from scipy.stats import beta as _beta

            beta_ok = True
            tmin, tmax = m.time_range
            peak = np.asarray(m.topic_time_peak)
            grid = np.linspace(1e-6, 1 - 1e-6, 20001)
            for kk in range(K):
                a, b = psi[kk]
                # (1) proper density
                _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
                integral = _trapz(_beta.pdf(grid, a, b), grid)
                if abs(integral - 1.0) > 1e-3:
                    beta_ok = False
                # (2) independent mean
                if abs(_beta.mean(a, b) - mean_norm[kk]) > 1e-9:
                    beta_ok = False
                # (3) peak == analytic mode mapped to original units (NaN <-> NaN)
                mode_norm = _beta_mode(a, b)
                if np.isnan(mode_norm):
                    if not np.isnan(peak[kk]):
                        beta_ok = False
                else:
                    expected = tmin + mode_norm * (tmax - tmin)
                    if abs(expected - peak[kk]) > 1e-6:
                        beta_ok = False
            print(f"[{NAME}] scipy Beta pdf/mean/peak match = {beta_ok}")
        except ImportError:
            print(f"[{NAME}] scipy absent; numerical Beta cross-check SKIPPED (not counted).")

        # Bars: block recovery cosine >= 0.95, temporal ordering exact, center corr >= 0.95,
        # independent numpy-MoM agreement, and (when scipy is present) the scipy Beta numerics.
        ok = cos >= 0.95 and order_ok and center_corr >= 0.95 and mom_ok and (beta_ok is not False)
        print(f"[{NAME}] PARITY {'OK' if ok else 'CHECK'}")
        return {"cosine": float(cos), "center_corr": float(center_corr), "order_ok": bool(order_ok), "mom_ok": bool(mom_ok), "beta_ok": beta_ok, "passes": bool(ok)}

    return run


run_tot = _load_tot()



# --- keyatm ---
def _load_keyatm():
    """Build the runner namespace for keyatm."""


    import datetime
    import json
    import os
    import subprocess
    import sys
    import tempfile

    import numpy as np


    # The live scripts hold the corpora, keyword sets, R drivers, and the alignment
    # metric; reuse them so the gold reproduces their coverage rather than forking it.

    NAME = "keyatm"

    # Iterations for the gold. Fewer than the live default keeps regeneration quick;
    # the keyword topics stabilize early (the live test runs 400). Both engines use
    # the same count, so the comparison stays fair.
    ITERS = 600

    # Multimodality margin, taken from the live scripts' pass-bar (keyword_cosine >=
    # keyword_r_self_cosine - 0.15).
    MARGIN = 0.15

    # The magnitude / state-path cases (covariate rating-slope λ, keyword-switch π,
    # dynamic HMM state-path) compare tbci (MAP / Gibbs) to R (MCMC), so they are
    # correlations / a label-invariant ARI rather than exact matches. Their bars are
    # R's own seed-to-seed floor minus MARGIN — the same "at least as good as R agrees
    # with itself" standard as the phi bar — computed in run() from the stored floors.
    # NOTE: only 4 keyword topics anchor the covariate corpus, so the λ/π correlation
    # gates are coarse (a lucky topic permutation can align a wrong fit); the state ARI
    # has 8 periods. See test_keyatm_magnitude_and_state_gates_are_non_vacuous.

    NUM_REGULAR_BASE = 6
    NUM_REGULAR_COV = 4


    # --------------------------------------------------------------------------- #
    # R version string
    # --------------------------------------------------------------------------- #
    def _r_version() -> str:
        try:
            out = subprocess.run(
                ["Rscript", "-e",
                 'cat(as.character(getRversion()), as.character(packageVersion("keyATM")))'],
                capture_output=True, text=True, timeout=60,
            )
            rv, sv = out.stdout.strip().split()
            return f"R {rv} / keyATM {sv}"
        except Exception:
            return "R / keyATM (version unknown)"


    # --------------------------------------------------------------------------- #
    # vocab alignment helper
    # --------------------------------------------------------------------------- #
    def _to_r_vocab(raw: np.ndarray, vocab: list[str], r_vocab: list[str]) -> np.ndarray:
        idx = {w: i for i, w in enumerate(vocab)}
        out = np.zeros((raw.shape[0], len(r_vocab)))
        for j, w in enumerate(r_vocab):
            if w in idx:
                out[:, j] = raw[:, idx[w]]
        return out


    # --------------------------------------------------------------------------- #
    # R drivers (kept here, model-specific, per the harness convention)
    # --------------------------------------------------------------------------- #
    _R_BASE_DRIVER = r"""
    suppressMessages(library(keyATM)); suppressMessages(library(quanteda))
    if (!requireNamespace("jsonlite", quietly=TRUE)) stop("need jsonlite")
    lines <- readLines(file.path(dir, "vdocs.txt"))
    toks  <- quanteda::as.tokens(strsplit(lines, " ", fixed = TRUE))
    dfmat <- quanteda::dfm(toks)
    docs  <- keyATM_read(texts = dfmat)
    keywords <- lapply(jsonlite::fromJSON(file.path(dir, "keywords.json"), simplifyVector = FALSE), unlist)
    phi_of <- function(seed) {
      out <- keyATM(docs = docs, model = "base", no_keyword_topics = NREG, keywords = keywords,
                    options = list(seed = seed, iterations = ITERS, verbose = FALSE))
      out$phi
    }
    write.csv(phi_of(1), file.path(dir, "r_phi1.csv"))
    write.csv(phi_of(2), file.path(dir, "r_phi2.csv"))
    cat("ok\n")
    """

    _R_COV_DRIVER = r"""
    suppressMessages(library(keyATM)); suppressMessages(library(quanteda))
    if (!requireNamespace("jsonlite", quietly=TRUE)) stop("need jsonlite")
    lines <- readLines(file.path(dir, "vdocs.txt"))
    toks  <- quanteda::as.tokens(strsplit(lines, " ", fixed = TRUE))
    dfmat <- quanteda::dfm(toks)
    docs  <- keyATM_read(texts = dfmat)
    keywords <- lapply(jsonlite::fromJSON(file.path(dir, "keywords.json"), simplifyVector = FALSE), unlist)
    rating <- scan(file.path(dir, "rating.txt"), quiet = TRUE)
    fit_cov <- function(seed) {
      keyATM(docs = docs, model = "covariates", no_keyword_topics = NREG, keywords = keywords,
             model_settings = list(covariates_data = data.frame(rating = rating),
                                   covariates_formula = ~ rating),
             options = list(seed = seed, iterations = ITERS, verbose = FALSE))
    }
    c1 <- fit_cov(1); c2 <- fit_cov(2)
    write.csv(c1$phi, file.path(dir, "cov_phi1.csv"))
    write.csv(c2$phi, file.path(dir, "cov_phi2.csv"))
    write.csv(c1$theta, file.path(dir, "cov_theta1.csv"), row.names = FALSE)
    write.csv(c2$theta, file.path(dir, "cov_theta2.csv"), row.names = FALSE)
    # Posterior-mean covariate coefficients lambda (K x (F+1)) and the keyword-switch
    # proportion pi per topic — the magnitude quantities the sign-only gold missed.
    lam_mean <- function(f) Reduce(`+`, f$values_iter$Lambda_iter) / length(f$values_iter$Lambda_iter)
    write.csv(lam_mean(c1), file.path(dir, "cov_lambda1.csv"), row.names = FALSE)
    write.csv(lam_mean(c2), file.path(dir, "cov_lambda2.csv"), row.names = FALSE)
    write.csv(c1$pi, file.path(dir, "cov_pi1.csv"), row.names = FALSE)
    write.csv(c2$pi, file.path(dir, "cov_pi2.csv"), row.names = FALSE)
    cat("ok\n")
    """

    _R_DYNAMIC_DRIVER = r"""
    suppressMessages(library(keyATM)); suppressMessages(library(quanteda))
    if (!requireNamespace("jsonlite", quietly=TRUE)) stop("need jsonlite")
    lines <- readLines(file.path(dir, "vdocs.txt"))
    toks  <- quanteda::as.tokens(strsplit(lines, " ", fixed = TRUE))
    dfmat <- quanteda::dfm(toks)
    docs  <- keyATM_read(texts = dfmat)
    keywords <- lapply(jsonlite::fromJSON(file.path(dir, "keywords.json"), simplifyVector = FALSE), unlist)
    tindex <- as.integer(scan(file.path(dir, "time.txt"), quiet = TRUE))
    fit_dyn <- function(seed) {
      keyATM(docs = docs, model = "dynamic", no_keyword_topics = NREG, keywords = keywords,
             model_settings = list(time_index = tindex, num_states = NSTATES),
             options = list(seed = seed, iterations = ITERS, verbose = FALSE))
    }
    d1 <- fit_dyn(1); d2 <- fit_dyn(2)
    write.csv(d1$phi, file.path(dir, "dyn_phi1.csv"))
    write.csv(d2$phi, file.path(dir, "dyn_phi2.csv"))
    write.csv(d1$theta, file.path(dir, "dyn_theta1.csv"), row.names = FALSE)
    write.csv(d2$theta, file.path(dir, "dyn_theta2.csv"), row.names = FALSE)
    # HMM state path: the latent state assigned to each time period (R_iter_last).
    # States are label-arbitrary, so the gold compares change-point structure (ARI).
    write.csv(data.frame(state = d1$values_iter$R_iter_last), file.path(dir, "dyn_state1.csv"), row.names = FALSE)
    write.csv(data.frame(state = d2$values_iter$R_iter_last), file.path(dir, "dyn_state2.csv"), row.names = FALSE)
    cat("ok\n")
    """


    def _read_phi_csv(path, r_vocab):
        return _read_r_phi(path, r_vocab)


    def _read_theta_csv(path):
        return _read_theta(path)


    def _read_float_csv(path):
        """Parse a headered all-numeric R ``write.csv`` (row.names=FALSE) into a 2-D array."""
        import csv as _csv

        with open(path, newline="") as f:
            r = _csv.reader(f)
            next(r)  # header
            return np.array([[float(x) for x in row] for row in r])


    def _read_pi_csv(path):
        """Read keyATM's `pi` tibble; return the per-topic keyword-switch Proportion."""
        import csv as _csv

        with open(path, newline="") as f:
            r = _csv.reader(f)
            header = [h.strip('"') for h in next(r)]
            col = header.index("Proportion")
            # Regular (no-keyword) topics have NA proportion; they are sliced away
            # (only keyword topics are compared), so map NA -> nan rather than fail.
            def _f(x):
                return float("nan") if x.strip('"') in ("NA", "") else float(x)
            return np.array([_f(row[col]) for row in r])


    def _corr(a, b):
        """Pearson correlation of two flattened vectors; NaN-safe (0-variance -> nan)."""
        a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
        if a.std() == 0 or b.std() == 0:
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])


    def _orient_lambda(lam, k):
        """Return the covariate-coefficient matrix oriented as (num_topics, F+1),
        transposing R's export if it came out (F+1, num_topics)."""
        lam = np.asarray(lam, float)
        if lam.ndim == 1:
            lam = lam.reshape(k, -1) if lam.size % k == 0 else lam.reshape(1, -1)
        if lam.shape[0] != k and lam.shape[1] == k:
            lam = lam.T
        return lam


    # --------------------------------------------------------------------------- #
    # regenerate
    # --------------------------------------------------------------------------- #
    def regenerate() -> None:
        if not r_keyatm_available():
            print("Rscript with the 'keyATM' package not available; cannot regenerate.")
            sys.exit(1)

        arrays: dict = {}
        meta_models: dict = {}

        # ----- base model ----- #
        docs, keywords = load_and_prep()
        num_keyword = len(keywords)
        K = num_keyword + NUM_REGULAR_BASE

        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "vdocs.txt"), "w") as f:
                f.write("\n".join(" ".join(doc) for doc in docs) + "\n")
            with open(os.path.join(d, "keywords.json"), "w") as f:
                json.dump(keywords, f)
            script = (f'dir <- "{d}"\nNREG <- {NUM_REGULAR_BASE}\nITERS <- {ITERS}\n'
                      + _R_BASE_DRIVER)
            proc = subprocess.run(["Rscript", "-e", script], capture_output=True,
                                  text=True, timeout=3600)
            if "ok" not in proc.stdout:
                raise RuntimeError(f"R base driver failed:\n{proc.stdout}\n{proc.stderr}")
            import csv as _csv
            with open(os.path.join(d, "r_phi1.csv"), newline="") as f:
                r_vocab = [h.strip('"') for h in next(_csv.reader(f))[1:]]
            base_phi1 = _read_phi_csv(os.path.join(d, "r_phi1.csv"), r_vocab)
            base_phi2 = _read_phi_csv(os.path.join(d, "r_phi2.csv"), r_vocab)

        kw = slice(0, num_keyword)
        base_r_self = _best_alignment_cosine(base_phi1[kw], base_phi2[kw])
        base_tt = _fit_tbci_base(docs, keywords, K, r_vocab)
        base_tt_cos = _best_alignment_cosine(base_phi1[kw], base_tt[kw])

        arrays["base_phi1"] = base_phi1
        arrays["base_vocab"] = np.array(r_vocab, dtype=object)
        meta_models["base"] = {
            "num_topics": K,
            "num_keyword": num_keyword,
            "num_regular": NUM_REGULAR_BASE,
            "keywords": keywords,
            "num_docs": len(docs),
            "vocab_size": len(r_vocab),
            "seeds": {"phi1": 1, "phi2": 2},
            "keyword_r_self_cosine": base_r_self,
            "tbci_keyword_cosine": base_tt_cos,
        }

        # ----- covariate model ----- #
        cdocs, ckeywords, rating, _time = load_with_covariates()
        cnum_keyword = len(ckeywords)
        cK = cnum_keyword + NUM_REGULAR_COV

        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "vdocs.txt"), "w") as f:
                f.write("\n".join(" ".join(doc) for doc in cdocs) + "\n")
            with open(os.path.join(d, "keywords.json"), "w") as f:
                json.dump(ckeywords, f)
            np.savetxt(os.path.join(d, "rating.txt"), rating)
            script = (f'dir <- "{d}"\nNREG <- {NUM_REGULAR_COV}\nITERS <- {ITERS}\n'
                      + _R_COV_DRIVER)
            proc = subprocess.run(["Rscript", "-e", script], capture_output=True,
                                  text=True, timeout=3600)
            if "ok" not in proc.stdout:
                raise RuntimeError(f"R covariate driver failed:\n{proc.stdout}\n{proc.stderr}")
            import csv as _csv
            with open(os.path.join(d, "cov_phi1.csv"), newline="") as f:
                cr_vocab = [h.strip('"') for h in next(_csv.reader(f))[1:]]
            cov_phi1 = _read_phi_csv(os.path.join(d, "cov_phi1.csv"), cr_vocab)
            cov_phi2 = _read_phi_csv(os.path.join(d, "cov_phi2.csv"), cr_vocab)
            cov_th1 = _read_theta_csv(os.path.join(d, "cov_theta1.csv"))
            cov_th2 = _read_theta_csv(os.path.join(d, "cov_theta2.csv"))
            cov_lam1 = _orient_lambda(_read_float_csv(os.path.join(d, "cov_lambda1.csv")), cK)
            cov_lam2 = _orient_lambda(_read_float_csv(os.path.join(d, "cov_lambda2.csv")), cK)
            cov_pi1 = _read_pi_csv(os.path.join(d, "cov_pi1.csv"))
            cov_pi2 = _read_pi_csv(os.path.join(d, "cov_pi2.csv"))

        ckw = slice(0, cnum_keyword)
        cov_r_self = _best_alignment_cosine(cov_phi1[ckw], cov_phi2[ckw])
        # R's own rating-effect sign reproducibility on the keyword topics.
        sgn_r1 = _group_sign(cov_th1, rating)[ckw]
        sgn_r2 = _group_sign(cov_th2, rating)[ckw]
        cov_sign_r_self = float((sgn_r1 == sgn_r2).mean())
        # R's own lambda-slope / pi reproducibility (seed-to-seed floor) on the keyword
        # topics — the yardstick the tbci gap is measured against. Compare the
        # NON-INTERCEPT columns only: the intercept is the topic's baseline prevalence
        # (tied to the well-recovered phi, so it correlates ~1.0 and would flatter the
        # result); the substantive covariate effect is the slope on rating.
        cov_lam_r_self = _corr(cov_lam1[ckw, 1:], cov_lam2[ckw, 1:])
        cov_pi_r_self = _corr(cov_pi1[ckw], cov_pi2[ckw])

        cov_tt, cov_th_tt, cov_lam_tt, cov_pi_tt = _fit_tbci_cov(
            cdocs, ckeywords, cK, rating, cr_vocab)
        cov_tt_cos = _best_alignment_cosine(cov_phi1[ckw], cov_tt[ckw])
        sgn_tt = _group_sign(cov_th_tt, rating)[ckw]
        cov_sign_tt = float((sgn_r1 == sgn_tt).mean())
        # Magnitude parity (keyword topics): tbci's MAP rating-slope lambda vs R's
        # posterior-mean slope (intercept excluded, see above), and tbci's
        # keyword-switch pi vs R's — beyond the sign-only check.
        cov_lam_tt_corr = _corr(cov_lam1[ckw, 1:], cov_lam_tt[ckw, 1:])
        cov_pi_tt_corr = _corr(cov_pi1[ckw], cov_pi_tt[ckw])

        arrays["cov_phi1"] = cov_phi1
        arrays["cov_vocab"] = np.array(cr_vocab, dtype=object)
        arrays["cov_rating_sign_r"] = sgn_r1.astype(float)
        arrays["cov_lambda_r"] = cov_lam1.astype(np.float64)
        arrays["cov_pi_r"] = cov_pi1.astype(np.float64)
        meta_models["covariate"] = {
            "num_topics": cK,
            "num_keyword": cnum_keyword,
            "num_regular": NUM_REGULAR_COV,
            "keywords": ckeywords,
            "covariate_formula": "~ rating",
            "covariate": "rating (Conservative=1, Liberal=0)",
            "num_docs": len(cdocs),
            "vocab_size": len(cr_vocab),
            "seeds": {"phi1": 1, "phi2": 2},
            "keyword_r_self_cosine": cov_r_self,
            "tbci_keyword_cosine": cov_tt_cos,
            "rating_sign_r_self": cov_sign_r_self,
            "tbci_rating_sign_agree": cov_sign_tt,
            "lambda_r_self_corr": cov_lam_r_self,
            "tbci_lambda_corr": cov_lam_tt_corr,
            "pi_r_self_corr": cov_pi_r_self,
            "tbci_pi_corr": cov_pi_tt_corr,
            "note": "model fixed in #270 (covariate standardization + lambda bounds); "
                    "lambda is tbci MAP vs R posterior-mean, compared by rating-slope "
                    "magnitude correlation on the keyword topics (intercept excluded)",
        }

        # ----- dynamic model ----- #
        # Reuse the covariate corpus because it supplies the shared, sorted time
        # index used by the live dynamic parity check.  Two R seeds give both a
        # keyword-phi noise floor and a trend-sign reproducibility floor.
        ddocs, dkeywords, _rating, time = load_with_covariates()
        dnum_keyword = len(dkeywords)
        dK = dnum_keyword + NUM_REGULAR_COV
        num_states = 5

        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "vdocs.txt"), "w") as f:
                f.write("\n".join(" ".join(doc) for doc in ddocs) + "\n")
            with open(os.path.join(d, "keywords.json"), "w") as f:
                json.dump(dkeywords, f)
            np.savetxt(os.path.join(d, "time.txt"), time, fmt="%d")
            script = (f'dir <- "{d}"\nNREG <- {NUM_REGULAR_COV}\nITERS <- {ITERS}\n'
                      f"NSTATES <- {num_states}\n" + _R_DYNAMIC_DRIVER)
            proc = subprocess.run(["Rscript", "-e", script], capture_output=True,
                                  text=True, timeout=3600)
            if "ok" not in proc.stdout:
                raise RuntimeError(f"R dynamic driver failed:\n{proc.stdout}\n{proc.stderr}")
            import csv as _csv
            with open(os.path.join(d, "dyn_phi1.csv"), newline="") as f:
                dr_vocab = [h.strip('\"') for h in next(_csv.reader(f))[1:]]
            dyn_phi1 = _read_phi_csv(os.path.join(d, "dyn_phi1.csv"), dr_vocab)
            dyn_phi2 = _read_phi_csv(os.path.join(d, "dyn_phi2.csv"), dr_vocab)
            dyn_th1 = _read_theta_csv(os.path.join(d, "dyn_theta1.csv"))
            dyn_th2 = _read_theta_csv(os.path.join(d, "dyn_theta2.csv"))
            dyn_state1 = _read_float_csv(os.path.join(d, "dyn_state1.csv")).ravel().astype(int)
            dyn_state2 = _read_float_csv(os.path.join(d, "dyn_state2.csv")).ravel().astype(int)

        dkw = slice(0, dnum_keyword)
        dyn_r_self = _best_alignment_cosine(dyn_phi1[dkw], dyn_phi2[dkw])
        trend_r1 = _trend_sign(dyn_th1, time)[dkw]
        trend_r2 = _trend_sign(dyn_th2, time)[dkw]
        dyn_trend_r_self = float((trend_r1 == trend_r2).mean())
        # R's own HMM state-path reproducibility (label-invariant, by ARI) — the floor.
        dyn_state_r_self = adjusted_rand_index(dyn_state1, dyn_state2)
        dyn_tt, dyn_th_tt, dyn_state_tt = _fit_tbci_dynamic(
            ddocs, dkeywords, dK, time, num_states, dr_vocab,
        )
        dyn_tt_cos = _best_alignment_cosine(dyn_phi1[dkw], dyn_tt[dkw])
        dyn_trend_tt = _trend_sign(dyn_th_tt, time)[dkw]
        dyn_trend_tt_agree = float((trend_r1 == dyn_trend_tt).mean())
        # tbci's state path vs R's, label-invariant (states are arbitrary labels):
        # the change-point structure over periods, scored by adjusted Rand index.
        dyn_state_tt_ari = adjusted_rand_index(dyn_state1, dyn_state_tt)

        arrays["dyn_phi1"] = dyn_phi1
        arrays["dyn_vocab"] = np.array(dr_vocab, dtype=object)
        arrays["dyn_trend_sign_r"] = trend_r1.astype(float)
        arrays["dyn_state_r"] = dyn_state1.astype(np.float64)
        meta_models["dynamic"] = {
            "num_topics": dK,
            "num_keyword": dnum_keyword,
            "num_regular": NUM_REGULAR_COV,
            "num_states": num_states,
            "num_time_bins": NUM_TIME_BINS,
            "keywords": dkeywords,
            "time_index": "poliblog day rank, sorted and binned",
            "num_docs": len(ddocs),
            "vocab_size": len(dr_vocab),
            "seeds": {"phi1": 1, "phi2": 2},
            "keyword_r_self_cosine": dyn_r_self,
            "tbci_keyword_cosine": dyn_tt_cos,
            "trend_sign_r_self": dyn_trend_r_self,
            "tbci_trend_sign_agree": dyn_trend_tt_agree,
            "state_r_self_ari": dyn_state_r_self,
            "tbci_state_ari": dyn_state_tt_ari,
        }

        save_gold(
            NAME,
            arrays=arrays,
            meta={
                "reference": _r_version(),
                "model": "KeyATM (base + covariate + dynamic)",
                "corpus": "poliblog (examples/poliblog.csv), already stemmed",
                "tbci_iters": ITERS,
                "margin": MARGIN,
                "date": datetime.date.today().isoformat(),
                "pass_bar": "tbci keyword-phi cosine >= keyword_r_self_cosine - margin",
                "models": meta_models,
            },
        )
        npz, js = gold_paths(NAME)
        print(f"wrote {npz.name} + {js.name} ({npz.stat().st_size} bytes)")
        print(f"  base      — R self {base_r_self:.4f}  tbci {base_tt_cos:.4f}")
        print(f"  covariate — R self {cov_r_self:.4f}  tbci {cov_tt_cos:.4f}  "
              f"sign {cov_sign_tt:.2f}  λ-corr {cov_lam_tt_corr:.3f}  π-corr {cov_pi_tt_corr:.3f}")
        print(f"  dynamic   — R self {dyn_r_self:.4f}  tbci {dyn_tt_cos:.4f}  "
              f"trend {dyn_trend_tt_agree:.2f}  state-ARI {dyn_state_tt_ari:.3f} "
              f"(R self {dyn_state_r_self:.3f})")


    # --------------------------------------------------------------------------- #
    # tbci fits (shared by regenerate + offline compare)
    # --------------------------------------------------------------------------- #
    def _fit_tbci_base(docs, keywords, K, r_vocab):
        from tbci import KeyATM

        model = KeyATM(keywords, num_topics=K, seed=1)
        model.fit(docs, iters=ITERS)
        return _to_r_vocab(np.asarray(model.topic_word), list(model.vocabulary), r_vocab)


    def _fit_tbci_cov(docs, keywords, K, rating, r_vocab):
        from tbci import KeyATM

        model = KeyATM(keywords, num_topics=K, seed=1)
        model.fit(docs, iters=ITERS, covariates=rating.reshape(-1, 1),
                  feature_names=["rating"])
        phi = _to_r_vocab(np.asarray(model.topic_word), list(model.vocabulary), r_vocab)
        # feature_effects = lambda (K, F+1); keyword_rate = pi (K,) keyword-switch rate.
        return (phi, np.asarray(model.doc_topic),
                np.asarray(model.feature_effects), np.asarray(model.keyword_rate))


    def _fit_tbci_dynamic(docs, keywords, K, time, num_states, r_vocab):
        from tbci import KeyATM

        model = KeyATM(keywords, num_topics=K, seed=1)
        model.fit(docs, iters=ITERS, timestamps=time.tolist(), num_states=num_states)
        phi = _to_r_vocab(np.asarray(model.topic_word), list(model.vocabulary), r_vocab)
        # time_state = the HMM regime of each period (label-arbitrary; compared by ARI).
        return phi, np.asarray(model.doc_topic), np.asarray(model.time_state)


    # --------------------------------------------------------------------------- #
    # offline compare
    # --------------------------------------------------------------------------- #
    def run(verbose: bool = True) -> dict:
        arrays, meta = load_gold(NAME)
        models = meta.get("models", {})
        margin = float(meta.get("margin", MARGIN))
        result: dict = {}

        # ----- base ----- #
        bm = models["base"]
        base_phi1 = arrays["base_phi1"]
        base_vocab = list(arrays["base_vocab"])
        num_keyword = int(bm["num_keyword"])
        kw = slice(0, num_keyword)

        docs, keywords = load_and_prep()
        base_tt = _fit_tbci_base(docs, keywords, int(bm["num_topics"]), base_vocab)
        base_cos = _best_alignment_cosine(base_phi1[kw], base_tt[kw])
        base_r_self = float(bm["keyword_r_self_cosine"])
        base_bar = base_r_self - margin
        result["base"] = {
            "keyword_cosine": base_cos,
            "keyword_r_self_cosine": base_r_self,
            "bar": base_bar,
            "margin_over_bar": base_cos - base_bar,
            "passes": bool(base_cos >= base_bar),
        }

        # ----- covariate ----- #
        cm = models["covariate"]
        cov_phi1 = arrays["cov_phi1"]
        cov_vocab = list(arrays["cov_vocab"])
        cnum_keyword = int(cm["num_keyword"])
        ckw = slice(0, cnum_keyword)
        sgn_r = arrays["cov_rating_sign_r"]

        cdocs, ckeywords, rating, _time = load_with_covariates()
        cov_tt, cov_th_tt, cov_lam_tt, cov_pi_tt = _fit_tbci_cov(
            cdocs, ckeywords, int(cm["num_topics"]), rating, cov_vocab)
        cov_cos = _best_alignment_cosine(cov_phi1[ckw], cov_tt[ckw])
        cov_r_self = float(cm["keyword_r_self_cosine"])
        cov_bar = cov_r_self - margin
        sgn_tt = _group_sign(cov_th_tt, rating)[ckw]
        cov_sign_agree = float((sgn_r == sgn_tt).mean())
        cov_sign_r_self = float(cm.get("rating_sign_r_self", 1.0))
        cov_dict = {
            "keyword_cosine": cov_cos,
            "keyword_r_self_cosine": cov_r_self,
            "bar": cov_bar,
            "margin_over_bar": cov_cos - cov_bar,
            "rating_sign_agree": cov_sign_agree,
            "rating_sign_r_self": cov_sign_r_self,
            # The #270 fix means theta no longer collapses; the rating effect must
            # agree in sign with R at least as often as R agrees with itself.
            "passes": bool(cov_cos >= cov_bar
                           and cov_sign_agree >= cov_sign_r_self - 1e-9),
        }
        # Magnitude parity (keyword topics): tbci MAP lambda vs R posterior-mean
        # lambda, and tbci pi vs R pi — gated when the extended gold is present.
        if "cov_lambda_r" in arrays:
            # Rating-slope columns only (drop the intercept baseline, which correlates
            # ~1.0 and would flatter the covariate-effect magnitude claim). Bars are
            # R's own seed-to-seed floor minus the margin, exactly like the phi bar —
            # tbci must agree with R at least as well as R agrees with itself.
            lam_corr = _corr(arrays["cov_lambda_r"][ckw, 1:], cov_lam_tt[ckw, 1:])
            pi_corr = _corr(arrays["cov_pi_r"][ckw], cov_pi_tt[ckw])
            lam_bar = float(cm["lambda_r_self_corr"]) - margin
            pi_bar = float(cm["pi_r_self_corr"]) - margin
            cov_dict.update({
                "lambda_corr": lam_corr,
                "lambda_bar": lam_bar,
                "pi_corr": pi_corr,
                "pi_bar": pi_bar,
            })
            cov_dict["passes"] = bool(
                cov_dict["passes"] and lam_corr >= lam_bar and pi_corr >= pi_bar)
        result["covariate"] = cov_dict

        # ----- dynamic ----- #
        dm = models["dynamic"]
        dyn_phi1 = arrays["dyn_phi1"]
        dyn_vocab = list(arrays["dyn_vocab"])
        dnum_keyword = int(dm["num_keyword"])
        dkw = slice(0, dnum_keyword)
        trend_r = arrays["dyn_trend_sign_r"]
        ddocs, dkeywords, _rating, time = load_with_covariates()
        dyn_tt, dyn_th_tt, dyn_state_tt = _fit_tbci_dynamic(
            ddocs, dkeywords, int(dm["num_topics"]), time,
            int(dm["num_states"]), dyn_vocab,
        )
        dyn_cos = _best_alignment_cosine(dyn_phi1[dkw], dyn_tt[dkw])
        dyn_r_self = float(dm["keyword_r_self_cosine"])
        dyn_bar = dyn_r_self - margin
        dyn_trend = _trend_sign(dyn_th_tt, time)[dkw]
        dyn_trend_agree = float((trend_r == dyn_trend).mean())
        dyn_trend_r_self = float(dm["trend_sign_r_self"])
        dyn_dict = {
            "keyword_cosine": dyn_cos,
            "keyword_r_self_cosine": dyn_r_self,
            "bar": dyn_bar,
            "margin_over_bar": dyn_cos - dyn_bar,
            "trend_sign_agree": dyn_trend_agree,
            "trend_sign_r_self": dyn_trend_r_self,
            "passes": bool(dyn_cos >= dyn_bar
                           and dyn_trend_agree >= dyn_trend_r_self - 1e-9),
        }
        # HMM state-path parity (label-invariant ARI), gated when the extended gold
        # is present.
        if "dyn_state_r" in arrays:
            state_ari = adjusted_rand_index(
                arrays["dyn_state_r"].astype(int), dyn_state_tt)
            state_bar = float(dm["state_r_self_ari"]) - margin  # R-self floor - margin
            dyn_dict.update({"state_ari": state_ari, "state_ari_bar": state_bar})
            dyn_dict["passes"] = bool(dyn_dict["passes"] and state_ari >= state_bar)
        result["dynamic"] = dyn_dict

        result["passes"] = (result["base"]["passes"]
                            and result["covariate"]["passes"]
                            and result["dynamic"]["passes"])

        if verbose:
            print(f"gold: {meta.get('reference')}")
            b = result["base"]
            print("base model:")
            print(f"  keyword phi  — tbci {b['keyword_cosine']:.4f}  "
                  f"(R self {b['keyword_r_self_cosine']:.4f}, bar {b['bar']:.4f})")
            print(f"  verdict: {'PASS' if b['passes'] else 'FAIL'} "
                  f"(margin {b['margin_over_bar']:+.4f})")
            c = result["covariate"]
            print("covariate model (#270 fix):")
            print(f"  keyword phi  — tbci {c['keyword_cosine']:.4f}  "
                  f"(R self {c['keyword_r_self_cosine']:.4f}, bar {c['bar']:.4f})")
            print(f"  rating sign  — agree {c['rating_sign_agree']:.2f}  "
                  f"(R self {c['rating_sign_r_self']:.2f})")
            if "lambda_corr" in c:
                print(f"  λ rating slope — corr {c['lambda_corr']:.3f} (bar {c['lambda_bar']:.2f})")
                print(f"  π switch     — corr {c['pi_corr']:.3f} (bar {c['pi_bar']:.2f})")
            print(f"  verdict: {'PASS' if c['passes'] else 'FAIL'} "
                  f"(margin {c['margin_over_bar']:+.4f})")
            d = result["dynamic"]
            print("dynamic model:")
            print(f"  keyword phi  — tbci {d['keyword_cosine']:.4f}  "
                  f"(R self {d['keyword_r_self_cosine']:.4f}, bar {d['bar']:.4f})")
            print(f"  trend sign   — agree {d['trend_sign_agree']:.2f}  "
                  f"(R self {d['trend_sign_r_self']:.2f})")
            if "state_ari" in d:
                print(f"  state path   — ARI {d['state_ari']:.3f} (bar {d['state_ari_bar']:.2f})")
            print(f"  verdict: {'PASS' if d['passes'] else 'FAIL'} "
                  f"(margin {d['margin_over_bar']:+.4f})")
        return result

    return run


run_keyatm = _load_keyatm()



# --- sts ---
def _load_sts():
    """Build the runner namespace for sts."""


    import datetime
    import sys

    import numpy as np


    NAME = "sts"
    K = 5
    STS_ITERS = 50
    STM_ITERS = 80
    CONV_TOL = 1e-5
    # STS reads its recognizable topic at the mean sentiment (the reference's "Avg
    # alpha" print.topWords view), not at neutral. Margin: tbci-STS may sit no
    # further from R-stm than R-stm's own Spectral-vs-Random basins differ, plus slack.
    MARGIN = 0.15
    # tbci-STS should agree with tbci's OWN STM at least this well (STS extends STM).
    STS_VS_STM_MIN = 0.85

    # R driver: read space-joined docs + the 0/1 rating dummy, fit stm with rating as a
    # single-column prevalence design (Spectral + two Random seeds), export each K x V
    # topic-word matrix (vocab-named columns) plus the vocab.
    _R_DRIVER = r"""
    suppressMessages(library(stm))
    lines <- readLines(file.path(dir, "vdocs.txt"))
    toks  <- strsplit(lines, " ")
    vocab <- sort(unique(unlist(toks)))
    vmap  <- setNames(seq_along(vocab), vocab)
    documents <- lapply(toks, function(d) {
      tb <- table(d); idx <- as.integer(vmap[names(tb)]); o <- order(idx)
      matrix(as.integer(rbind(idx[o], as.integer(tb)[o])), nrow = 2)
    })
    rating <- read.csv(file.path(dir, "rating.csv"))$rating
    meta <- data.frame(rating = rating)
    beta_of <- function(seed, init) {
      set.seed(seed)
      f <- stm(documents, vocab, K = KVAL, prevalence = ~rating,
               data = meta, init.type = init, verbose = FALSE)
      b <- exp(f$beta$logbeta[[1]]); colnames(b) <- vocab; b
    }
    write.csv(beta_of(1, "Spectral"), file.path(dir, "r_spectral.csv"), row.names = FALSE)
    write.csv(beta_of(11, "Random"),  file.path(dir, "r_rand1.csv"),    row.names = FALSE)
    write.csv(beta_of(22, "Random"),  file.path(dir, "r_rand2.csv"),    row.names = FALSE)
    write(vocab, file.path(dir, "r_vocab.txt"))
    cat("ok\n")
    """


    def _r_version() -> str:
        import subprocess

        try:
            out = subprocess.run(
                ["Rscript", "-e",
                 'cat(as.character(getRversion()), as.character(packageVersion("stm")))'],
                capture_output=True, text=True, timeout=60,
            )
            rv, sv = out.stdout.strip().split()
            return f"R {rv} / stm {sv}"
        except Exception:
            return "R / stm (version unknown)"


    def _to_r_vocab(raw: np.ndarray, vocab: list[str], r_vocab: list[str]) -> np.ndarray:
        raw = np.asarray(raw)
        idx = {w: i for i, w in enumerate(vocab)}
        out = np.zeros((raw.shape[0], len(r_vocab)))
        for j, w in enumerate(r_vocab):
            if w in idx:
                out[:, j] = raw[:, idx[w]]
        return out


    def _beta_at_mean_sentiment(sts) -> np.ndarray:
        """tbci STS topic-word read at each topic's mean sentiment-discourse alpha^(s),
        (K, V) on the model's own vocabulary — the reference's representative-topic view.
        The topic signal lives in the sentiment direction, so the recognizable topic is
        beta_k evaluated at mean_d alpha^(s)_{d,k}, not at neutral sentiment."""
        mean_s = np.asarray(sts.sentiment).mean(axis=0)
        return np.vstack([
            np.asarray(sts.topic_word_at(float(mean_s[k])))[k]
            for k in range(len(mean_s))
        ])


    def _fit_tbci(docs, rating, r_vocab):
        """Fit tbci STS + STM on the slim corpus; return their R-vocab-aligned betas."""
        from tbci import STM, STS

        X = rating.reshape(-1, 1)
        sts = STS(num_topics=K, init="spectral")
        sts.fit(docs, sentiment_seed=rating.tolist(), prevalence=X,
                prevalence_names=["rating"], iters=STS_ITERS,
                convergence_tol=CONV_TOL, kappa_estimation="lasso")
        stm = STM(num_topics=K, init="spectral")
        stm.fit(docs, X, prevalence_names=["rating"], iters=STM_ITERS,
                convergence_tol=CONV_TOL)

        t_sts = _to_r_vocab(_beta_at_mean_sentiment(sts), list(sts.vocabulary), r_vocab)
        t_stm = _to_r_vocab(np.asarray(stm.topic_word), list(stm.vocabulary), r_vocab)
        return t_sts, t_stm


    # --------------------------------------------------------------------------- #
    # regenerate
    # --------------------------------------------------------------------------- #
    def regenerate() -> None:
        if not r_available("stm"):
            print("Rscript with the 'stm' package not available; cannot regenerate.")
            sys.exit(1)

        docs, rating_lib, _day, _ = poliblog_corpus()

        vdocs = docs_to_lines(docs)
        rating_csv = "rating\n" + "\n".join(str(int(v)) for v in rating_lib) + "\n"

        out = run_rscript(
            _R_DRIVER.replace("KVAL", str(K)),
            files={"vdocs.txt": vdocs, "rating.csv": rating_csv},
            reads=["r_spectral.csv", "r_rand1.csv", "r_rand2.csv", "r_vocab.txt"],
            timeout=1800,
        )
        r_vocab = out["r_vocab.txt"].split()
        r_spectral = read_r_beta_csv(out["r_spectral.csv"], r_vocab)
        r_rand1 = read_r_beta_csv(out["r_rand1.csv"], r_vocab)
        r_rand2 = read_r_beta_csv(out["r_rand2.csv"], r_vocab)

        # R's own seed-to-seed noise floor + the fair Spectral basin yardstick.
        noise_floor, _ = align_cosine(r_rand1, r_rand2)
        spec_vs_rand = 0.5 * (
            align_cosine(r_spectral, r_rand1)[0]
            + align_cosine(r_spectral, r_rand2)[0]
        )

        # tbci fit summary captured at regenerate time for the provenance log.
        t_sts, t_stm = _fit_tbci(docs, rating_lib, r_vocab)
        sts_vs_r, _ = align_cosine(r_spectral, t_sts)
        stm_vs_r, _ = align_cosine(r_spectral, t_stm)
        sts_vs_stm, _ = align_cosine(t_stm, t_sts)

        save_gold(
            NAME,
            # Only r_spectral is needed offline (+ the non-vacuous shuffle check); the
            # Random betas only fed the noise floor / Spectral-vs-Random bar (recorded
            # in the JSON), so they are not committed. beta as float32 keeps the fixture
            # small without affecting the cosine alignment.
            arrays={
                "r_spectral": r_spectral.astype(np.float32),
                "vocab": np.array(r_vocab, dtype=object),
                "corpus": np.array(docs_to_lines(docs), dtype=object),
                "rating": rating_lib.astype(np.float64),
            },
            meta={
                "reference": _r_version(),
                "model": "STS (Chen & Mankad 2024) vs R stm-on-slim",
                "reference_path": (
                    "R stm baseline on the slim subsample (the authors' poliblog STS "
                    "RDS is a full-corpus pre-fit that cannot be re-fit on a subsample; "
                    "STS reduces to STM structurally, so R-stm-on-slim is the slim-corpus "
                    "cross-impl reference. The authors'-RDS full-corpus comparison stays "
                    "in parity/sts_r_compare.py)"
                ),
                "corpus": (
                    f"poliblog (examples/poliblog.csv), fixed-seed {POLIBLOG_N_DOCS}-doc "
                    f"subsample (seed {POLIBLOG_SEED}), vignette preprocessing — the "
                    "same slim corpus as the STM gold"
                ),
                "num_docs": len(docs),
                "vocab_size": len(r_vocab),
                "K": K,
                "design": "~rating (Liberal dummy) drives both prevalence and the sentiment seed",
                "kappa_estimation": "lasso (matches the reference glmnet estimator)",
                "init": "Spectral",
                "seeds": {"spectral": 1, "random_1": 11, "random_2": 22},
                "sts_iters": STS_ITERS,
                "stm_iters": STM_ITERS,
                "convergence_tol": CONV_TOL,
                "topic_word_view": "mean sentiment-discourse alpha^(s) (the reference print.topWords 'Avg alpha' view)",
                "date": datetime.date.today().isoformat(),
                "noise_floor_random_vs_random": noise_floor,
                "r_spectral_vs_random": spec_vs_rand,
                "margin": MARGIN,
                "sts_vs_stm_min": STS_VS_STM_MIN,
                "tbci_sts_vs_r_cosine": sts_vs_r,
                "tbci_stm_vs_r_cosine": stm_vs_r,
                "tbci_sts_vs_stm_cosine": sts_vs_stm,
                "pass_bar": (
                    "tbci-STS cosine vs R-stm >= max(tbci-STM cosine vs R-stm, "
                    "r_spectral_vs_random) - margin; AND tbci-STS vs tbci-STM "
                    ">= sts_vs_stm_min (STS extends STM)"
                ),
            },
        )
        npz, js = gold_paths(NAME)
        print(f"wrote {npz.name} + {js.name} ({npz.stat().st_size} bytes)")
        print(f"  corpus: {len(docs)} docs, {len(r_vocab)} vocab, K={K}")
        print(f"  R noise floor (rand-vs-rand): {noise_floor:.4f}")
        print(f"  R Spectral-vs-Random:        {spec_vs_rand:.4f}")
        print(f"  tbci-STS vs R-stm:         {sts_vs_r:.4f}")
        print(f"  tbci-STM vs R-stm:         {stm_vs_r:.4f}  <- cross-impl baseline")
        print(f"  tbci-STS vs tbci-STM:    {sts_vs_stm:.4f}  <- STS extends STM")


    # --------------------------------------------------------------------------- #
    # offline compare
    # --------------------------------------------------------------------------- #
    def run(verbose: bool = True) -> dict:
        arrays, meta = load_gold(NAME)
        r_spectral = np.asarray(arrays["r_spectral"], dtype=np.float64)
        r_vocab = [str(w) for w in arrays["vocab"]]
        spec_vs_rand = float(meta.get("r_spectral_vs_random", 0.0))
        noise_floor = float(meta.get("noise_floor_random_vs_random", 0.0))

        docs = lines_to_docs(str(arrays["corpus"]))
        rating = np.asarray(arrays["rating"], dtype=np.float64)

        t_sts, t_stm = _fit_tbci(docs, rating, r_vocab)

        sts_vs_r, _ = align_cosine(r_spectral, t_sts)
        stm_vs_r, _ = align_cosine(r_spectral, t_stm)
        sts_vs_stm, _ = align_cosine(t_stm, t_sts)
        jaccard = top_word_jaccard(r_spectral, t_sts, n=10)

        # Bar: STS should sit as close to R-stm as tbci's own (already validated) STM
        # does — accounting for the irreducible cross-impl gap — within the Spectral
        # basin slack. AND STS must agree with tbci's STM (it structurally extends it).
        cross_impl_bar = max(stm_vs_r, spec_vs_rand) - MARGIN
        passes = (
            sts_vs_r >= cross_impl_bar
            and sts_vs_stm >= STS_VS_STM_MIN
        )
        result = {
            "sts_vs_r_cosine": sts_vs_r,
            "stm_vs_r_cosine": stm_vs_r,
            "sts_vs_stm_cosine": sts_vs_stm,
            "top_word_jaccard": jaccard,
            "r_spectral_vs_random": spec_vs_rand,
            "noise_floor": noise_floor,
            "cross_impl_bar": cross_impl_bar,
            "sts_vs_stm_min": STS_VS_STM_MIN,
            "margin_over_bar": sts_vs_r - cross_impl_bar,
            "passes": bool(passes),
            "vocab_size": len(r_vocab),
            "n_docs": len(docs),
        }
        if verbose:
            print(f"corpus: {result['n_docs']} docs, {result['vocab_size']} vocab (gold: {meta.get('reference')})")
            print(f"  reference path: {meta.get('reference_path', '?')[:70]}...")
            print(f"  tbci-STS vs R-stm  : {sts_vs_r:.4f}  (top-10 Jaccard {jaccard:.4f})")
            print(f"  tbci-STM vs R-stm  : {stm_vs_r:.4f}  <- cross-impl baseline")
            print(f"  tbci-STS vs -STM   : {sts_vs_stm:.4f}  (>= {STS_VS_STM_MIN}; STS extends STM)")
            print(f"  R Spectral-vs-Random : {spec_vs_rand:.4f}  (noise floor {noise_floor:.4f})")
            print(f"  cross-impl bar       : {cross_impl_bar:.4f}")
            print(f"  verdict: {'PASS' if result['passes'] else 'FAIL'} (margin {result['margin_over_bar']:+.4f})")
        return result

    return run


run_sts = _load_sts()



# --- sts_cran ---
def _load_sts_cran():
    """Build the runner namespace for sts_cran."""


    import datetime
    import io
    import os
    import sys

    import numpy as np

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


    NAME = "sts_cran"

    N_DOCS = 300
    K = 5
    MAXITER = 8
    SEEDS = (1, 2)  # two R fits -> the self-consistency (noise) floor
    # R's adjusted-profile fit is near-identical across seeds (self cosine ~0.998), so
    # the margin here is really absorbing the tbci-vs-R cross-implementation gap
    # (different initializations). 0.20 puts the bar at ~0.80 — the same pre-registered
    # floor the live `sts_r_package_compare.py` uses and has validated — giving tbci's
    # ~0.89 a platform-robust headroom while the shuffle check keeps the gate honest.
    MARGIN = 0.20
    # Relative gate: the adjusted ("cran") profile must beat the tbci-native ridge
    # default ("none") on the SAME frozen corpus, both scored against R's gold beta1,
    # by at least this margin. The measured gap is ~0.062 (cran ~0.887 vs ridge ~0.825);
    # 0.02 stays well clear while directly protecting the adjusted phi-mass-weighted
    # aggregation + half-step kappa damping. Both fits are pure tbci (no R at test
    # time) and drift together across platforms, so the gap — unlike the absolute bar —
    # is platform-robust and specific to the estimator this gold is named for.
    REL_MARGIN = 0.02
    TOPICA_SEED = 1


    def _driver() -> str:
        """R driver: prep the corpus once, fit R `sts` (adjusted profile) at two
        seeds, and emit both topic-word-at-mean-sentiment matrices plus the exact
        corpus/sentiment/rating so tbci can refit the identical data."""
        return f"""
    suppressMessages({{library(sts); library(stm)}})
    data(poliblog5k)
    idx  <- seq_len(min({N_DOCS}, length(poliblog5k.docs)))
    meta <- poliblog5k.meta[idx, ]
    meta$sent <- ifelse(meta$rating == "Liberal", 1, -1)
    out  <- prepDocuments(poliblog5k.docs[idx], poliblog5k.voc, meta, verbose = FALSE)

    fit_beta <- function(s) {{
      fit <- sts(prevalence_sentiment = ~rating, initializationVar = ~sent,
                 corpus = out, K = {K}, maxIter = {MAXITER}, initialization = "anchor",
                 kappaEstimation = "adjusted", verbose = FALSE, stmSeed = s)
      # Topic-word at mean sentiment (alpha^(s)=0): softmax(mv + kappa_t[,k]).  V x K.
      apply(fit$kappa$kappa_t, 2, function(kt) {{ e <- exp(fit$mv + kt); e / sum(e) }})
    }}
    bw1 <- fit_beta({SEEDS[0]}); bw2 <- fit_beta({SEEDS[1]})
    write.table(t(bw1), file.path(dir, "beta1.csv"), sep = ",",
                row.names = FALSE, col.names = FALSE)                  # K x V
    write.table(t(bw2), file.path(dir, "beta2.csv"), sep = ",",
                row.names = FALSE, col.names = FALSE)
    writeLines(out$vocab, file.path(dir, "vocab.txt"))                # V

    # The exact tokenized corpus + sentiment/rating R fit on.
    con <- file(file.path(dir, "docs.txt"), "w")
    for (d in out$documents) {{
        toks <- rep(out$vocab[d[1, ]], d[2, ])
        writeLines(paste(toks, collapse = " "), con)
    }}
    close(con)
    writeLines(as.character(out$meta$sent), file.path(dir, "sent.txt"))
    writeLines(as.character(ifelse(out$meta$rating == "Liberal", 1L, 0L)),
               file.path(dir, "rating.txt"))
    cat("ok\\n")
    """


    def _fit_tbci(docs, sent, rating, K, seed, reference="cran"):
        """Fit tbci STS under the given reference profile; return its
        topic-word-at-mean-sentiment matrix and vocabulary. ``reference="cran"`` is
        the adjusted profile this gold pins; ``reference="none"`` is the tbci-native
        ridge default, used as the relative baseline the adjusted profile must beat."""
        import tbci

        model = tbci.STS(num_topics=K, seed=seed)
        model.fit(
            docs,
            sentiment_seed=sent,
            prevalence=[[r] for r in rating],
            iters=MAXITER,
            reference=reference,
        )
        return np.asarray(model.topic_word), list(model.vocabulary)


    def _shared_cosine(r_beta, r_vocab, t_beta, t_vocab):
        """Align R and tbci topic-word matrices onto the shared vocabulary and
        return the mean cosine over the best one-to-one topic alignment."""
        t_set = set(t_vocab)
        shared = [w for w in r_vocab if w in t_set]
        r_idx = {w: i for i, w in enumerate(r_vocab)}
        t_idx = {w: i for i, w in enumerate(t_vocab)}
        r_aligned = r_beta[:, [r_idx[w] for w in shared]]
        t_aligned = t_beta[:, [t_idx[w] for w in shared]]
        cos, _ = align_cosine(r_aligned, t_aligned)
        return cos, len(shared)


    def _r_version() -> str:
        try:
            import subprocess

            out = subprocess.run(
                ["Rscript", "-e", 'cat(as.character(packageVersion("sts")))'],
                capture_output=True, text=True, timeout=60,
            )
            return f"R sts {out.stdout.strip()}"
        except Exception:
            return "R sts (version unknown)"


    def regenerate() -> None:
        if not r_available("sts") or not r_available("stm"):
            raise SystemExit("regenerate needs Rscript with the sts + stm packages")

        out = run_rscript(
            _driver(), {}, ["beta1.csv", "beta2.csv", "vocab.txt", "docs.txt", "sent.txt", "rating.txt"],
            timeout=3600,
        )
        vocab = [w.strip() for w in out["vocab.txt"].splitlines() if w.strip()]
        beta1 = np.loadtxt(io.StringIO(out["beta1.csv"]), delimiter=",")
        beta2 = np.loadtxt(io.StringIO(out["beta2.csv"]), delimiter=",")
        docs = lines_to_docs(out["docs.txt"])
        sent = [float(x) for x in out["sent.txt"].split()]
        rating = [float(x) for x in out["rating.txt"].split()]

        # R's own two-seed floor, then tbci (adjusted + ridge) against seed-1's fit.
        r_self, _ = _shared_cosine(beta1, vocab, beta2, vocab)
        t_beta, t_vocab = _fit_tbci(docs, sent, rating, K, TOPICA_SEED, reference="cran")
        tbci_cos, n_shared = _shared_cosine(beta1, vocab, t_beta, t_vocab)
        r_beta, r_voc = _fit_tbci(docs, sent, rating, K, TOPICA_SEED, reference="none")
        tbci_ridge_cos, _ = _shared_cosine(beta1, vocab, r_beta, r_voc)

        save_gold(
            NAME,
            arrays={
                "beta1": beta1,
                "vocab": np.array(vocab, dtype=object),
                "docs": np.array([" ".join(d) for d in docs], dtype=object),
                "sent": np.array(sent, dtype=float),
                "rating": np.array(rating, dtype=float),
            },
            meta={
                "reference": _r_version(),
                "model": "STS reference profile (CRAN sts, kappaEstimation='adjusted')",
                "tbci_profile": "reference='cran'",
                "corpus": f"stm poliblog5k first {N_DOCS} docs, prepDocuments",
                "num_topics": K,
                "maxiter": MAXITER,
                "r_seeds": list(SEEDS),
                "tbci_seed": TOPICA_SEED,
                "num_docs": len(docs),
                "vocab_size": len(vocab),
                "vocab_shared": n_shared,
                "margin": MARGIN,
                "rel_margin": REL_MARGIN,
                "r_self_cosine": r_self,
                "tbci_cosine": tbci_cos,
                "tbci_ridge_cosine": tbci_ridge_cos,
                "date": datetime.date.today().isoformat(),
                "pass_bar": "tbci reference='cran' cosine (at mean sentiment) "
                ">= r_self_cosine - margin AND >= tbci reference='none' (ridge) "
                "cosine + rel_margin",
            },
        )
        print(f"regenerated {NAME} gold:")
        print(f"  R self cosine {r_self:.4f}  tbci cran {tbci_cos:.4f}  "
              f"ridge {tbci_ridge_cos:.4f}  (bar {r_self - MARGIN:.4f}, "
              f"cran-ridge {tbci_cos - tbci_ridge_cos:+.4f}, shared vocab {n_shared})")


    def run(verbose: bool = True) -> dict:
        arrays, meta = load_gold(NAME)
        beta1 = arrays["beta1"]
        vocab = [str(w) for w in arrays["vocab"]]
        docs = [str(s).split() for s in arrays["docs"]]
        sent = [float(x) for x in arrays["sent"]]
        rating = [float(x) for x in arrays["rating"]]
        r_self = float(meta["r_self_cosine"])
        margin = float(meta["margin"])
        bar = r_self - margin

        K = int(meta["num_topics"])
        t_beta, t_vocab = _fit_tbci(docs, sent, rating, K, TOPICA_SEED, reference="cran")
        cos, n_shared = _shared_cosine(beta1, vocab, t_beta, t_vocab)

        # Relative gate: the adjusted profile must beat the tbci-native ridge default
        # against the same R gold. This is what makes the gate SPECIFIC to the adjusted
        # estimator — the absolute bar alone also passes ridge (see #493). Both fits are
        # pure tbci, so no R is touched.
        r_beta, r_voc = _fit_tbci(docs, sent, rating, K, TOPICA_SEED, reference="none")
        cos_ridge, _ = _shared_cosine(beta1, vocab, r_beta, r_voc)
        rel_gap = cos - cos_ridge

        result = {
            "cosine": cos,
            "cosine_ridge": cos_ridge,
            "r_self_cosine": r_self,
            "bar": bar,
            "margin_over_bar": cos - bar,
            "rel_gap": rel_gap,
            "rel_margin": REL_MARGIN,
            "vocab_shared": n_shared,
            "passes_absolute": bool(cos >= bar),
            "passes_relative": bool(rel_gap >= REL_MARGIN),
            "passes": bool(cos >= bar and rel_gap >= REL_MARGIN),
        }
        if verbose:
            print(f"gold: {meta.get('reference')}  ({meta.get('model')})")
            print("STS reference='cran' topic-word at mean sentiment vs R sts:")
            print(f"  tbci cran {cos:.4f}  ridge {cos_ridge:.4f}  "
                  f"(R self {r_self:.4f}, bar {bar:.4f}, shared vocab {n_shared})")
            print(f"  absolute: {'PASS' if result['passes_absolute'] else 'FAIL'} "
                  f"(margin {result['margin_over_bar']:+.4f})")
            print(f"  relative: {'PASS' if result['passes_relative'] else 'FAIL'} "
                  f"(cran - ridge = {rel_gap:+.4f}, need >= {REL_MARGIN})")
        return result

    return run


run_sts_cran = _load_sts_cran()



# --- supervisedlda ---
def _load_supervisedlda():
    """Build the runner namespace for supervisedlda."""


    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


    SPEC = Spec(
        "supervisedlda",
        "SupervisedLDA (Blei & McAuliffe 2007)",
        fit_supervisedlda,
        block_fn=block_of_supervised, top_n=6, purity_bar=0.9, coverage_bar=2,
        corpus_desc="supervised 2-block corpus, 200 docs, continuous response driven by block-0 prevalence (tests/test_model_invariants _supervised_corpus)",
    )


    def regenerate() -> None:
        regenerate(SPEC)


    def runner(verbose: bool = True) -> dict:
        return run(SPEC, verbose=verbose)

    return runner


run_supervisedlda = _load_supervisedlda()





_RUNNERS = {
    "stm": run_stm,
    "ctm": run_ctm,
    "lda": run_lda,
    "dmr": run_dmr,
    "gdmr": run_gdmr,
    "sage": run_sage,
    "dtm": run_dtm,
    "detm": run_detm,
    "tot": run_tot,
    "keyatm": run_keyatm,
    "sts": run_sts,
    "sts_cran": run_sts_cran,
    "supervisedlda": run_supervisedlda,
}


def run_case(name):
    """Run the offline gold comparison for one model name."""
    if name not in _RUNNERS:
        raise KeyError(
            f"unknown gold case {name!r}; expected one of {GOLD_NAMES}"
        )
    return _RUNNERS[name]()


def regenerate(name):
    """Regeneration is not included offline; gold fixtures ship in parity/."""
    raise NotImplementedError(
        "regenerate() is not available offline; committed fixtures live in parity/"
    )

