"""Representation-comparison metrics."""
import numpy as np


def _center(x):
    return x - x.mean(axis=0, keepdims=True)


def linear_cka(x, y):
    """Linear CKA between two [n_samples, n_features] matrices.

    1.0 == identical representational geometry, 0.0 == unrelated.
    Invariant to isotropic scaling and orthogonal transforms, which is why
    it is the right tool for comparing two models' hidden spaces.
    """
    x, y = _center(np.asarray(x, dtype=np.float64)), _center(np.asarray(y, dtype=np.float64))
    num = np.linalg.norm(y.T @ x, ord="fro") ** 2
    den = np.linalg.norm(x.T @ x, ord="fro") * np.linalg.norm(y.T @ y, ord="fro")
    return float(num / den) if den > 0 else float("nan")


def mean_cosine(x, y):
    """Mean row-wise cosine similarity between paired [n_samples, n_features]."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    xn = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
    yn = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-12)
    return float((xn * yn).sum(axis=1).mean())
