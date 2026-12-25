"""Build parity/run_all.py by merging the offline gold drivers into one module."""
import ast
import os

SRC = r"F:\topica-main"
PAR = os.path.join(SRC, "parity")
TESTS = os.path.join(SRC, "tests")
OUT = r"F:\pytbci\parity\run_all.py"

GOLD_NAMES = ["stm", "ctm", "lda", "dmr", "gdmr", "sage", "dtm", "detm",
              "tot", "keyatm", "sts", "sts_cran", "supervisedlda"]
FILES = {n: n + "_gold.py" for n in GOLD_NAMES}


def source(path):
    return open(path, encoding="utf-8").read()


def get_defs(path, names):
    src = source(path)
    lines = src.splitlines()
    tree = ast.parse(src)
    found = {}
    for node in tree.body:
        nm = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nm = node.name
        if nm in names and nm not in found:
            start = node.lineno
            if getattr(node, "decorator_list", None):
                start = min(d.lineno for d in node.decorator_list)
            found[nm] = "\n".join(lines[start - 1: node.end_lineno])
    missing = [n for n in names if n not in found]
    if missing:
        raise SystemExit(f"missing in {path}: {missing}")
    return "\n\n\n".join(found[n] for n in names)


HEADER = '''"""Offline committed-gold parity runner for the 13 retained tbci models."""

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
    json_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\\n")


def load_gold(name):
    npz_path, json_path = gold_paths(name)
    if not npz_path.exists():
        raise FileNotFoundError(
            f"gold fixture {npz_path} not found; regenerate it with the matching "
            "source driver"
        )
    with np.load(npz_path, allow_pickle=True) as g:
        arrays = {k: g[k] for k in g.files}
    meta = json.loads(json_path.read_text()) if json_path.exists() else {}
    return arrays, meta


def docs_to_lines(docs):
    return "\\n".join(" ".join(doc) for doc in docs) + "\\n"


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


'''

inv_txt = get_defs(os.path.join(TESTS, "invariants.py"),
                   ["effective_topics", "assert_finite", "assert_simplex", "assert_healthy_theta"])
ari_txt = get_defs(os.path.join(PAR, "harness.py"), ["adjusted_rand_index"])

KEYATM_SUPPORT = r'''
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
'''
tmi_txt = get_defs(os.path.join(TESTS, "test_model_invariants.py"),
                   ["_planted_blocks", "_planted_embeddings", "_supervised_corpus"])
wave_names = [
    "topic_word_on", "block_of_bw", "block_of_supervised", "block_purity",
    "fit_detm", "fit_supervisedlda", "emb_detm",
]
wave_txt = get_defs(os.path.join(PAR, "wave2.py"), wave_names)
wave_txt = wave_txt.replace("tmi.", "")
wave_spec = get_defs(os.path.join(PAR, "wave2.py"), ["Spec", "_measure", "_recovered"])
wave_txt = wave_txt + "\n\n\n" + wave_spec
wave_txt = wave_txt.replace("import topica", "import tbci")
wave_txt = wave_txt.replace("topica.", "tbci.")


def clean_body(src, name=""):
    # drop module docstring
    lines = src.splitlines()
    tree = ast.parse(src)
    start = 0
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(getattr(tree.body[0], "value", None), ast.Constant):
        start = tree.body[0].end_lineno
    body = "\n".join(lines[start:])
    # strip main block
    body = body.split('\nif __name__ == "__main__":')[0]
    # strip forbidden imports
    body = body.replace("from __future__ import annotations\n", "")
    body = body.replace("import harness  # noqa: E402\n", "")
    body = body.replace("import harness\n", "")
    body = body.replace("import wave2  # noqa: E402\n", "")
    body = body.replace("import wave2\n", "")
    for extra in ("mallet_parity", "keyatm_r_compare as base_live",
                  "keyatm_models_r_compare as cov_live"):
        body = body.replace("import " + extra + "\n", "")
        body = body.replace("import " + extra + "  # noqa: E402\n", "")
    body = body.replace("import test_model_invariants as tmi  # noqa: E402\n", "")
    body = body.replace("from invariants import (  # noqa: E402\n    assert_finite,\n    assert_healthy_theta,\n    effective_topics,\n)\n", "")
    # nested import of tbci
    body = body.replace("from topica.stm import spline", "from tbci.shared.design import spline")
    body = body.replace("from topica.stm import estimate_effect", "from tbci.shared.effects import estimate_effect")
    body = body.replace("from topica import", "from tbci import")
    body = body.replace("import topica.viz as viz", "import tbci.viz as viz")
    body = body.replace("import topica\n", "import tbci\n")
    body = body.replace("topica.", "tbci.")
    body = body.replace("harness.", "")
    body = body.replace("wave2.", "")
    body = body.replace("tmi.", "")
    if name == "keyatm":
        body = body.replace("base_live.NUM_REGULAR", "NUM_REGULAR_BASE")
        body = body.replace("cov_live.NUM_REGULAR", "NUM_REGULAR_COV")
        body = body.replace("cov_live.NUM_TIME_BINS", "NUM_TIME_BINS")
        body = body.replace("base_live.", "")
        body = body.replace("cov_live.", "")
        import re
        body = re.sub(r"NUM_REGULAR_BASE = NUM_REGULAR_BASE[^\n]*", "NUM_REGULAR_BASE = 6", body)
        body = re.sub(r"NUM_REGULAR_COV = NUM_REGULAR_COV[^\n]*", "NUM_REGULAR_COV = 4", body)
    body = body.replace("topica", "tbci")
    if "def run(" not in body and "def compare(" in body:
        body = body.replace("def compare(", "def run(", 1)
    if name == "tot":
        marker = "    print(f\"[{NAME}] PARITY {'OK' if ok else 'CHECK'}\")"
        if marker not in body:
            raise SystemExit("tot marker not found")
        body = body.replace(
            marker,
            marker
            + "\n    return {\"cosine\": float(cos), \"center_corr\": float(center_corr),"
            " \"order_ok\": bool(order_ok), \"mom_ok\": bool(mom_ok),"
            " \"beta_ok\": beta_ok, \"passes\": bool(ok)}",
        )
    if "def run(" not in body:
        raise SystemExit("no run/compare in module")
    return body


def wrap(name):
    body = clean_body(source(os.path.join(PAR, FILES[name])), name)
    lines = ["def _load_" + name + "():", '    """Build the runner namespace for ' + name + '."""']
    for ln in body.splitlines():
        lines.append("    " + ln if ln.strip() else "")
    lines.append("    return run")
    return "\n".join(lines) + "\n\n\nrun_" + name + " = _load_" + name + "()\n"


pieces = [HEADER]
pieces.append("# --- validity invariants and planted corpora ---\n" + inv_txt + "\n\n\n" + ari_txt + "\n\n\nK = 4\n\n\n" + tmi_txt)
pieces.append("# --- keyatm corpus helpers ---\n" + KEYATM_SUPPORT)
pieces.append("# --- wave-2 shared scaffolding ---\n" + wave_txt)
for n in GOLD_NAMES:
    pieces.append("# --- " + n + " ---\n" + wrap(n))

DISPATCH = '''

_RUNNERS = {
''' + "".join(f'    "{n}": run_{n},\n' for n in GOLD_NAMES) + '''}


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
'''
pieces.append(DISPATCH)

text = "\n\n\n".join(pieces) + "\n"
os.makedirs(os.path.dirname(OUT), exist_ok=True)
open(OUT, "w", encoding="utf-8", newline="\n").write(text)
import py_compile
py_compile.compile(OUT, doraise=True)
print("wrote run_all.py", len(text.splitlines()), "lines")