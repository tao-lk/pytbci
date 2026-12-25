"""Deterministic resampling helpers for cross-fitting estimators."""

from __future__ import annotations

from typing import Iterator, List, Optional, Tuple

import numpy as np


def _check_split_args(n_samples, n_splits):
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if n_samples < n_splits:
        raise ValueError("n_samples must be at least n_splits")


def make_folds(n_samples, n_splits=5, shuffle=True, random_state=None):
    """Return an integer fold id for every observation."""
    _check_split_args(n_samples, n_splits)
    if not shuffle:
        return np.arange(n_samples, dtype=np.int64) % int(n_splits)
    rng = np.random.RandomState(random_state)
    order = rng.permutation(n_samples)
    folds = np.empty(n_samples, dtype=np.int64)
    for fold, indices in enumerate(np.array_split(order, n_splits)):
        folds[indices] = fold
    return folds


class KFold(object):
    """Minimal deterministic K-fold splitter compatible with Python 3.8."""

    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        self.n_splits = int(n_splits)
        self.shuffle = bool(shuffle)
        self.random_state = random_state

    def split(self, n_samples):
        folds = make_folds(
            n_samples, self.n_splits, shuffle=self.shuffle,
            random_state=self.random_state,
        )
        all_indices = np.arange(n_samples, dtype=np.int64)
        for fold in range(self.n_splits):
            test_mask = folds == fold
            yield all_indices[~test_mask], all_indices[test_mask]

    def get_n_splits(self):
        return self.n_splits


def repeated_folds(n_samples, n_splits=5, n_repeats=1, random_state=None):
    """Return fold ids with shape n_repeats by n_samples."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    seeds = np.random.RandomState(random_state).randint(
        0, np.iinfo(np.int32).max, size=n_repeats
    )
    rows = [
        make_folds(n_samples, n_splits, shuffle=True, random_state=int(seed))
        for seed in seeds
    ]
    return np.vstack(rows)


def cross_fit_indices(n_samples, n_splits=5, n_repeats=1, random_state=None):
    """Yield tuples of repeat, fold, train indices and test indices."""
    folds = repeated_folds(n_samples, n_splits, n_repeats, random_state)
    all_indices = np.arange(n_samples, dtype=np.int64)
    for repeat in range(folds.shape[0]):
        for fold in range(n_splits):
            test = all_indices[folds[repeat] == fold]
            train = all_indices[folds[repeat] != fold]
            yield repeat, fold, train, test


def stratified_folds(y, n_splits=5, shuffle=True, random_state=None):
    """Return fold ids with approximate class balance for 1d class labels."""
    labels = np.asarray(y)
    if labels.ndim != 1:
        raise ValueError("y must be one-dimensional")
    _check_split_args(labels.shape[0], n_splits)
    rng = np.random.RandomState(random_state)
    folds = np.empty(labels.shape[0], dtype=np.int64)
    offset = 0
    for label in np.unique(labels):
        indices = np.nonzero(labels == label)[0]
        if shuffle:
            indices = rng.permutation(indices)
        folds[indices] = (np.arange(indices.shape[0]) + offset) % int(n_splits)
        offset = int((offset + indices.shape[0]) % n_splits)
    return folds


def repeated_stratified_folds(labels, n_splits=5, n_repeats=1, random_state=None):
    """Return stratified fold ids with shape n_repeats by n_samples."""
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    seeds = np.random.RandomState(random_state).randint(
        0, np.iinfo(np.int32).max, size=n_repeats
    )
    rows = [
        stratified_folds(labels, n_splits, shuffle=True, random_state=int(seed))
        for seed in seeds
    ]
    return np.vstack(rows)


def bootstrap_indices(n_samples, n_bootstrap=200, random_state=None):
    """Yield bootstrap index arrays without replacement across draws."""
    rng = np.random.RandomState(random_state)
    for _ in range(int(n_bootstrap)):
        yield rng.randint(0, n_samples, size=n_samples)