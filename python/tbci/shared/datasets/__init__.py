"""Datasets bundled with tbci for tutorials and parity checks."""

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
    try:
        from importlib.resources import as_file, files
    except ImportError:
        path = Path(__file__).resolve().parent / "_data" / record["vendored"]
    else:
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
