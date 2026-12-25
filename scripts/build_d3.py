"""Trim datasets to the offline Gadarian loader and tidy shared modules."""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from dutil import DST, SRC, text, write

DATASETS = '''"""Datasets bundled with tbci for tutorials and parity checks."""

from __future__ import annotations

import hashlib
from pathlib import Path

__all__ = [
    "load_gadarian",
    "Bunch",
    "_REGISTRY",
    "_sha256",
    "_vendored_path",
]


class Bunch(dict):
    """A dict whose keys are also accessible as attributes."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    __setattr__ = dict.__setitem__

    def __delattr__(self, key):
        try:
            del self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __dir__(self):
        return list(self.keys()) + list(super().__dir__())

    def __repr__(self):
        return f"Bunch({', '.join(self.keys())})"


_REGISTRY = {
    "gadarian": {
        "vendored": "gadarian.csv",
        "filename": "gadarian.csv",
        "sha256": "de30697c6f42a8d32fca4bb6798679e4004afe16e9f3dbd06e7409afedb474d2",
        "text_col": "open.ended.response",
        "n_docs": 341,
        "summary": (
            "Gadarian & Albertson (2014) immigration open-ended responses; the "
            "canonical stm prevalence example. Raw text in 'open.ended.response'; "
            "covariates 'treatment' (anxiety prime) and 'pid_rep' (Republican id)."
        ),
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _vendored_path(record: dict) -> Path:
    from importlib.resources import as_file, files

    resource = files(__name__).joinpath("_data", record["vendored"])
    with as_file(resource) as p:
        path = Path(p)
    if not path.exists():
        raise FileNotFoundError(
            f"vendored dataset {record['vendored']!r} is missing from the install"
        )
    return path


def _resolve(name: str) -> Path:
    record = _REGISTRY[name]
    if "vendored" in record:
        return _vendored_path(record)
    raise ValueError(f"dataset {name!r} is not vendored")


def _read_csv(path: Path):
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "loading a dataset as a DataFrame needs pandas (pip install pandas). "
            "Pass return_path=True to get the CSV path without pandas."
        ) from exc
    return pd.read_csv(path)


def _load(name: str, return_path: bool, as_bunch: bool = False):
    path = _resolve(name)
    if return_path:
        return path
    df = _read_csv(path)
    if as_bunch:
        return Bunch(df=df)
    return df


def load_gadarian(*, return_path: bool = False, as_bunch: bool = False):
    """Load the Gadarian & Albertson immigration experiment (341 documents)."""
    return _load("gadarian", return_path, as_bunch)
'''
write("shared/datasets/__init__.py", DATASETS)

# ---- move _hungarian from inspect to effects and lazy-import in align_topics
eff_path = os.path.join(DST, "shared", "effects.py")
insp_path = os.path.join(DST, "shared", "inspect.py")
eff = open(eff_path, encoding="utf-8").read()
insp = open(insp_path, encoding="utf-8").read()

if "def _hungarian(cost):" not in eff:
    hung = text("evaluate.py", ["_hungarian"])
    eff = eff.replace(
        "from .inspect import TopicEffect, EffectList, _coerce_design, _hungarian",
        "from .inspect import TopicEffect, EffectList, _coerce_design",
    )
    # insert hungarian before _normal_ppf
    marker = "def _normal_ppf("
    pos = eff.index(marker)
    eff = eff[:pos] + hung + "\n\n\n" + eff[pos:]
    open(eff_path, "w", encoding="utf-8", newline="\n").write(eff)

# remove _hungarian from inspect if defined there
lines = insp.splitlines()
tree = ast.parse(insp)
start = end = None
for node in tree.body:
    if isinstance(node, ast.FunctionDef) and node.name == "_hungarian":
        start, end = node.lineno, node.end_lineno
        break
if start:
    lines = lines[: start - 1] + lines[end:]
    insp = "\n".join(lines) + "\n"

# lazy import inside align_topics
anchor = "    if by == \"documents\":\n        return _align_topics_by_documents(a, b, threshold=threshold)"
if anchor in insp and "from .effects import _hungarian" not in insp:
    insp = insp.replace(
        anchor,
        "    from .effects import _hungarian\n\n" + anchor,
        1,
    )

# rewrite inspect __all__ to the D0.6 list
new_all = '''__all__ = [
    "PyLDAvisInputs",
    "TopicCorrelation",
    "TopicLabels",
    "TopicTable",
    "find_thoughts",
    "find_thoughts_html",
    "frex",
    "label_topics",
    "mmr",
    "prepare_pyldavis",
    "relevance",
    "topic_correlation",
    "topic_table",
    "topics_for_term",
    "check_residuals",
    "ResidualCheck",
    "align_topics",
    "AlignmentResult",
    "topic_stability",
    "topic_labels",
    "set_topic_labels",
    "topics_over_time",
    "representative_docs",
]'''
m = ast.parse(insp)
for node in m.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
        span = insp.splitlines()
        insp = "\n".join(span[: node.lineno - 1] + new_all.splitlines() + span[node.end_lineno:]) + "\n"
        break
open(insp_path, "w", encoding="utf-8", newline="\n").write(insp)

# ame alias in effects
if "\name = average_marginal_effects" not in eff:
    eff = open(eff_path, encoding="utf-8").read()
    marker = "def PredictedPrevalence"
    pass
eff = open(eff_path, encoding="utf-8").read()
if "\name = average_marginal_effects" not in eff:
    pos = eff.index("class PredictedPrevalence:")
    eff = eff[:pos] + "ame = average_marginal_effects\n\n\n" + eff[pos:]
    open(eff_path, "w", encoding="utf-8", newline="\n").write(eff)

# frames: drop _progress shim and progress branch in _build_reporter
fr_path = os.path.join(DST, "shared", "frames.py")
fr = open(fr_path, encoding="utf-8").read()
if "class _ProgressStub" in fr:
    s = fr.index("\n\nclass _ProgressStub")
    e = fr.index("\ndef ", s + 5)
    fr = fr[:s] + fr[e:]
m = ast.parse(fr)
lines = fr.splitlines()
for node in m.body:
    if isinstance(node, ast.FunctionDef) and node.name == "_build_reporter":
        body = [
            "def _build_reporter(verbose, total, *, label):",
            '    """Kept for signature compatibility; progress reporting is disabled."""',
            "    return None",
        ]
        lines = lines[: node.lineno - 1] + body + lines[node.end_lineno:]
        break
fr = "\n".join(lines) + "\n"
open(fr_path, "w", encoding="utf-8", newline="\n").write(fr)

import py_compile

for rel in ("shared/effects.py", "shared/inspect.py", "shared/frames.py", "shared/datasets/__init__.py"):
    py_compile.compile(os.path.join(DST, rel), doraise=True)
print("patched shared modules")