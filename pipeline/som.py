"""A one-dimensional self-organising map (paper Sec. 3.2 / 3.4), batch variant.

The paper trains an online SOM for T = 100k steps (days of CPU time, Table 1).
The batch SOM below optimises the same objective -- a chain of k cells, a
neighbourhood radius shrinking from r = 0.1k towards zero, Euclidean distance
(equivalent to cosine on unit-length embeddings) -- but updates all cells from
all documents at once, which takes seconds.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from tqdm import trange

CHUNK = 8192


def best_matching(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Index of the closest cell for every row of X."""
    w2 = np.einsum("ij,ij->i", W, W)
    bmu = np.empty(X.shape[0], dtype=np.int32)
    for s in range(0, X.shape[0], CHUNK):
        # argmin ||x - w||^2 = argmin (||w||^2 - 2 x.w)
        bmu[s:s + CHUNK] = np.argmin(w2[None, :] - 2 * X[s:s + CHUNK] @ W.T, axis=1)
    return bmu


def linear_init(X: np.ndarray, k: int) -> np.ndarray:
    """Place the k cells evenly along the first principal axis."""
    mu = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X[:: max(1, len(X) // 20000)] - mu, full_matrices=False)
    proj = (X - mu) @ vt[0]
    lo, hi = np.percentile(proj, [2, 98])
    return (mu[None, :] + np.linspace(lo, hi, k)[:, None] * vt[0][None, :]).astype(np.float32)


def fit(X: np.ndarray, k: int | None = None, epochs: int = 40, radius: float | None = None,
        seed: int = 42) -> np.ndarray:
    """Train a chain of k cells. Defaults follow the paper: k = ceil(2 sqrt n), r = 0.1 k."""
    del seed  # deterministic: PCA initialisation, batch updates
    n = X.shape[0]
    k = k or math.ceil(2 * math.sqrt(n))
    radius = radius or 0.1 * k
    W = linear_init(X, k)
    idx = np.arange(k)
    dist = np.abs(idx[:, None] - idx[None, :]).astype(np.float32)
    for e in trange(epochs, desc=f"SOM k={k}"):
        # radius decays linearly to ~0 (one cell) as in the paper
        r = max(radius * (1 - e / (epochs - 1)), 0.5)
        H = np.exp(-(dist ** 2) / (2 * (r / 2) ** 2))  # Gaussian with ~0 weight beyond r
        H[dist > r] = 0
        H[idx, idx] = 1
        bmu = best_matching(X, W)
        A = sp.csr_matrix((np.ones(n, np.float32), (bmu, np.arange(n))), shape=(k, n))
        S = np.asarray(A @ X)                     # sum of documents per cell
        N = np.asarray(A.sum(axis=1)).ravel()     # documents per cell
        den = H @ N
        live = den > 0
        W[live] = (H @ S)[live] / den[live, None]
    return W


def positions(X: np.ndarray, W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalised position p in [0, 1] of each document along the chain (Sec. 3.4).

    The paper uses the arc length up to the best-matching cell.  We additionally
    interpolate towards the closer neighbouring cell, which turns the k discrete
    rows into a continuous axis.  Returns (p, bmu).
    """
    seg = np.linalg.norm(np.diff(W, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    bmu = best_matching(X, W)
    k = len(W)
    p = np.empty(X.shape[0], dtype=np.float32)
    for s in range(0, X.shape[0], CHUNK):
        b, xb = bmu[s:s + CHUNK], X[s:s + CHUNK]
        lo, hi = np.clip(b - 1, 0, k - 1), np.clip(b + 1, 0, k - 1)
        d_lo = np.einsum("ij,ij->i", xb - W[lo], xb - W[lo])
        d_hi = np.einsum("ij,ij->i", xb - W[hi], xb - W[hi])
        nb = np.where(d_lo < d_hi, lo, hi)
        direction = W[nb] - W[b]
        len2 = np.einsum("ij,ij->i", direction, direction)
        len2[len2 == 0] = 1
        t = np.einsum("ij,ij->i", xb - W[b], direction) / len2
        t = np.clip(t, 0, 0.5)  # stay in the Voronoi half of the segment
        p[s:s + CHUNK] = (arc[b] + t * (arc[nb] - arc[b])) / arc[-1]
    return p, bmu
