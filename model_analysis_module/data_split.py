"""Shared 60/20/20 split for all IMAT models."""
from typing import NamedTuple

import numpy as np
from sklearn.model_selection import train_test_split


class SplitError(ValueError):
    """The supplied data cannot form three nonempty partitions."""


class DataSplit(NamedTuple):
    train: tuple[np.ndarray, np.ndarray]
    validation: tuple[np.ndarray, np.ndarray]
    test: tuple[np.ndarray, np.ndarray]

    @property
    def counts(self):
        return {name: len(part[0]) for name, part in self._asdict().items()}


def split_data(X, y, *, seed=None, stratify=False, test_start=None, max_samples=None):
    """Return (features, labels) pairs, keeping compatible NPZ test sets intact.

    test_start marks the first supplied test row in a pre-split image file.
    An optional sample cap applies to the total before calculating the split.
    """
    X, y = np.asarray(X), np.asarray(y)
    if len(X) != len(y):
        raise SplitError("Features and labels must have the same number of samples.")
    n = len(y) if max_samples is None else min(len(y), max_samples)
    if n < 3:
        raise SplitError("At least 3 samples are required for training, validation and testing.")

    # Round training to the nearest row and give any odd remaining row to test.
    n_train = min(round(n * 0.60), n - 2)
    n_val = (n - n_train) // 2
    n_test = n - n_train - n_val

    def holdout(indices, size):
        labels = None
        if stratify:
            subset = y[indices]
            _, counts = np.unique(subset, return_counts=True)
            # Check each stage separately, including small or rare classes.
            if counts.min() >= 2 and len(counts) <= min(size, len(indices) - size):
                labels = subset
        return train_test_split(indices, test_size=size, random_state=seed, stratify=labels)

    def sample(indices, size):
        return indices if len(indices) == size else holdout(indices, size)[1]

    indices = np.arange(len(y))
    if (test_start is not None and test_start >= n_train + n_val
            and len(y) - test_start >= n_test):
        pool = sample(indices[:test_start], n_train + n_val)
        test = sample(indices[test_start:], n_test)
    else:
        pool, test = holdout(sample(indices, n), n_test)
    train, validation = holdout(pool, n_val)

    return DataSplit(
        train=(X[train], y[train]),
        validation=(X[validation], y[validation]),
        test=(X[test], y[test]),
    )
