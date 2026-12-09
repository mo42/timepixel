"""Term helpers shared by themes.py and export.py.

The paper reads terms directly off SOM cell vectors, which only works when the
vector dimensions *are* terms. Embeddings have no readable dimensions, so groups
of documents are described by class-based tf-idf (c-TF-IDF) of their lemmatised
uni- and bigrams, versus the whole collection.
"""
from __future__ import annotations


import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from common import DATA

N_TERMS = 8
METHODS = ("som", "umap")


def ctfidf_terms(C: sp.csr_matrix, vocab: np.ndarray, members: list[np.ndarray]) -> list[list[str]]:
    """BERTopic-style c-TF-IDF: tf of term in the row x log(1 + avg row size / global tf)."""
    k = len(members)
    rows = np.repeat(np.arange(k), [len(m) for m in members])
    A = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, np.concatenate(members))),
                      shape=(k, C.shape[0]))
    tf = (A @ C).toarray()
    tf /= np.maximum(tf.sum(axis=1, keepdims=True), 1)
    glob = np.asarray(C.sum(axis=0)).ravel()
    avg = C.sum() / k
    score = tf * np.log1p(avg / np.maximum(glob, 1))[None, :]
    out = []
    for s in score:
        picked: list[str] = []
        for j in np.argsort(-s)[: N_TERMS * 4]:
            t = vocab[j]
            # skip a unigram already covered by a chosen bigram, and vice versa
            if any(t in p.split() or p in t.split() or t.startswith(p) or p.startswith(t) for p in picked):
                continue
            picked.append(t)
            if len(picked) == N_TERMS:
                break
        out.append(picked)
    return out


def term_counts() -> tuple[sp.csr_matrix, np.ndarray]:
    """Document x uni-/bigram counts over the lemmatised texts (the label vocabulary)."""
    lemmas = pd.read_parquet(DATA / "lemmas.parquet")["lemmas"]
    cv = CountVectorizer(ngram_range=(1, 2), min_df=15, max_df=0.3, token_pattern=r"\S+")
    C = cv.fit_transform(lemmas).astype(np.float32).tocsr()
    return C, cv.get_feature_names_out()
