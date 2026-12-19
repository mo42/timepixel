"""Step 8: write compact files for the static website (web/data/<dataset>/).

meta.json      collection facts (size, months, categories and their names) and the
               page's wording and links (corpora.py)
docs.bin       per document: month u16, category u8 (+pad), position u16 on the SOM axis
titles.json    ids and titles (characteristic documents of an area)
themes.json    theme bands of the vertical axis (title, sentence, yearly share)
terms.bin      per document: its 12 most characteristic label terms (u16 ids, 0xFFFF = none)
terms.json     the term vocabulary for terms.bin

The site shows the SOM projection (the better one on the category-agreement check);
UMAP is still computed and evaluated by the pipeline.
"""
from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd

from terms import term_counts

from common import DATA, DATASET, EMBED_MODEL, WEB_DATA
from corpora import CONFIG

VARIANT = "som"
TERMS_PER_DOC = 12


def term_index() -> tuple[np.ndarray, list[str]]:
    """Per document, the ids of its most characteristic terms (tf-idf), for live region labels.

    The browser compares regions by how many of their papers carry a term, so a
    short, high-information term list per paper is enough.
    """
    C, vocab = term_counts()
    C = C.tocsc()
    df = np.diff(C.indptr)
    keep = np.argsort(-df)[:65535]                      # ids must fit in u16 (0xFFFF = padding)
    keep.sort()
    C = C[:, keep].tocsr()
    idf = np.log(C.shape[0] / np.maximum(df[keep], 1)).astype(np.float32)
    out = np.full((C.shape[0], TERMS_PER_DOC), 0xFFFF, dtype=np.uint16)
    for i in range(C.shape[0]):
        cols, vals = C.indices[C.indptr[i]:C.indptr[i + 1]], C.data[C.indptr[i]:C.indptr[i + 1]]
        top = cols[np.argsort(-(vals * idf[cols]))[:TERMS_PER_DOC]]
        out[i, :len(top)] = top
    return out, vocab[keep].tolist()


def main() -> None:
    if WEB_DATA.exists():
        shutil.rmtree(WEB_DATA)
    WEB_DATA.mkdir(parents=True)
    df = pd.read_parquet(DATA / "sample.parquet")
    n = len(df)
    cats, cat_idx = np.unique(df["primary"], return_inverse=True)
    p = np.load(DATA / f"pos_{VARIANT}.npy")
    (WEB_DATA / "docs.bin").write_bytes(b"".join([
        df["month"].to_numpy(np.uint16).tobytes(),
        cat_idx.astype(np.uint8).tobytes() + (b"\0" if n % 2 else b""),
        np.round(np.clip(p, 0, 1) * 65535).astype(np.uint16).tobytes()]))
    shutil.copy(DATA / f"themes_{VARIANT}.json", WEB_DATA / "themes.json")
    (WEB_DATA / "titles.json").write_text(json.dumps(
        {"ids": df["id"].tolist(), "titles": df["title"].tolist()}, ensure_ascii=False))
    tids, tvocab = term_index()
    (WEB_DATA / "terms.bin").write_bytes(tids.tobytes())
    (WEB_DATA / "terms.json").write_text(json.dumps(tvocab))
    start = df["date"].min()
    meta = {
        "n": n,
        "termsPerDoc": TERMS_PER_DOC,
        "start": {"year": int(start.year), "month": 1},
        "months": int(df["month"].max()) + 1,
        "categories": cats.tolist(),
        "categoryNames": {c: CONFIG.field_name(c) for c in cats},
        "dataset": DATASET,
        "page": CONFIG.page,
        "projection": VARIANT,
        "model": EMBED_MODEL,
    }
    (WEB_DATA / "meta.json").write_text(json.dumps(meta, indent=1))
    sizes = {f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in sorted(WEB_DATA.iterdir())}
    print(json.dumps(sizes, indent=1))


if __name__ == "__main__":
    main()
