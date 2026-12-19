"""Step 5: project every document to one dimension (paper Sec. 3.2-3.4).

Two methods on the sentence embeddings: a 1D self-organising map and 1D UMAP.
Outputs data/<dataset>/pos_<method>.npy with p in [0, 1] per document, and the SOM cells.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

import som
from common import DATA, SEED

METHODS = ("som", "umap")


def run_som(X: np.ndarray) -> np.ndarray:
    W = som.fit(X, seed=SEED)
    p, bmu = som.positions(X, W)
    np.save(DATA / "som_cells.npy", W)
    np.save(DATA / "som_bmu.npy", bmu)
    return p


def run_umap(X: np.ndarray) -> np.ndarray:
    import umap  # heavy import, only when needed

    # As in the paper: one component, min_dist = 0, cosine metric, defaults otherwise.
    y = umap.UMAP(n_components=1, min_dist=0.0, metric="cosine", low_memory=True,
                  verbose=True).fit_transform(X).ravel()
    return ((y - y.min()) / (y.max() - y.min())).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", nargs="+", default=list(METHODS), choices=METHODS)
    args = ap.parse_args()
    X = np.load(DATA / "emb.npy")
    for method in args.method:
        t = time.time()
        p = run_som(X) if method == "som" else run_umap(X)
        np.save(DATA / f"pos_{method}.npy", p)
        print(f"{method}: {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
