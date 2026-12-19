"""Step 6: a quantitative check the paper leaves open.

There is no ground truth for 'thematic position', but each document carries an
independent label that none of the methods sees: arXiv's primary category (chosen
by the authors) or the Old Bailey's offence subcategory (assigned by the editors).  A
good 1D axis should place papers of the same category next to each other.

* neighbour agreement -- share of a document's 20 nearest 1D neighbours with
                         the same primary category (chance = sum_c share_c^2)
* NMI                 -- normalised mutual information between the category
                         and the position binned into 64 bands
* reference           -- the same agreement for the 20 nearest neighbours in
                         the full space before projection (upper bound-ish)

Output: data/<dataset>/metrics.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score

from common import DATA, SEED

K = 20


def agreement_1d(p: np.ndarray, cat: np.ndarray) -> float:
    order = np.argsort(p, kind="stable")
    c = cat[order]
    n = len(c)
    hits = np.zeros(n)
    for off in range(1, K // 2 + 1):
        hits[off:] += c[off:] == c[:-off]
        hits[:-off] += c[:-off] == c[off:]
    denom = np.minimum(np.arange(n), K // 2) + np.minimum(np.arange(n)[::-1], K // 2)
    return float(np.mean(hits / denom))


def agreement_full(X, cat: np.ndarray, n_queries: int = 5000) -> float:
    rng = np.random.default_rng(SEED)
    q = rng.choice(X.shape[0], n_queries, replace=False)
    hits = []
    for s in range(0, n_queries, 500):  # chunked: 500 x n similarities at a time
        qs = q[s:s + 500]
        sims = X[qs] @ X.T
        sims[np.arange(len(qs)), qs] = -np.inf
        nn = np.argpartition(-sims, K, axis=1)[:, :K]
        hits.append(cat[nn] == cat[qs][:, None])
    return float(np.mean(np.concatenate(hits)))


def main() -> None:
    df = pd.read_parquet(DATA / "sample.parquet")
    cat = pd.factorize(df["primary"])[0]
    share = np.bincount(cat) / len(cat)
    out = {"chance": float((share ** 2).sum()), "k": K, "variants": {}}
    X = np.load(DATA / "emb.npy")
    out["full_space"] = agreement_full(X, cat)
    for method in ("som", "umap"):
        path = DATA / f"pos_{method}.npy"
        if path.exists():
            p = np.load(path)
            bands = np.minimum((p * 64).astype(int), 63)
            out["variants"][method] = {
                "agreement": agreement_1d(p, cat),
                "nmi": float(normalized_mutual_info_score(cat, bands)),
            }
    (DATA / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
