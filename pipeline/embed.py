"""Step 4: dense sentence embeddings (bge-small-en-v1.5, CLS pooling).

Each document becomes a unit vector in R^384; cosine similarity of two
documents reflects similarity of meaning, not merely shared vocabulary.

Output: data/<dataset>/emb.npy (float32, n x 384, L2-normalised)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from common import DATA, EMBED_MODEL


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    torch.set_num_threads(torch.get_num_threads())
    df = pd.read_parquet(DATA / "sample.parquet")
    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    model.max_seq_length = args.max_tokens
    # Sorting by length minimises padding and roughly doubles CPU throughput.
    order = np.argsort(df["text"].str.len().to_numpy())
    emb = model.encode(df["text"].to_numpy()[order].tolist(), batch_size=args.batch,
                       normalize_embeddings=True, show_progress_bar=True, convert_to_numpy=True)
    out = np.empty_like(emb)
    out[order] = emb
    np.save(DATA / "emb.npy", out.astype(np.float32))
    print(f"embeddings: {out.shape}")


if __name__ == "__main__":
    main()
