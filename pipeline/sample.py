"""Step 2: draw the text collection C' = {(d_i, t_i)} used for all experiments.

arXiv CS grows ~100x between 2000 and 2026, so a uniform sample leaves only a
handful of papers per month in early years.  We stratify by year: every year
gets at least --floor papers (or all it has), the rest of the budget is split
proportionally.  The diagram's per-column rank normalisation (paper, Sec. 3.4)
makes it insensitive to this re-weighting; the true volume of the full
collection is exported separately for the line chart.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import DATA, SEED, clean, doc_text


def allocate(available: pd.Series, n: int, floor: int) -> pd.Series:
    """Per-year sample sizes: >= min(floor, available), proportional beyond that, sum ~ n."""
    base = np.minimum(available, floor)
    rest = available - base
    extra = np.floor(rest / rest.sum() * (n - base.sum())).astype(int)
    return (base + np.minimum(extra, rest)).astype(int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=100_000)
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--floor", type=int, default=1500)
    args = ap.parse_args()

    df = pd.read_parquet(DATA / "arxiv_cs.parquet")
    df = df[df["date"] >= args.start]
    df = df[df["abstract"].str.len() > 200]  # drop withdrawn / stub abstracts
    full_counts = (pd.DataFrame({"year": df["date"].dt.year, "month": df["date"].dt.month})
                   .value_counts().sort_index().rename("count").reset_index())
    year = df["date"].dt.year
    quota = allocate(year.value_counts().sort_index(), args.n, args.floor)
    df = pd.concat(g.sample(n=quota[y], random_state=SEED) for y, g in df.groupby(year))
    df = df.sort_values("date").reset_index(drop=True)
    # monthly volume of the *full* collection, for the line chart
    full_counts.to_parquet(DATA / "full_counts.parquet")
    df["text"] = [clean(doc_text(t, a)) for t, a in zip(df["title"], df["abstract"])]
    df["month"] = (df["date"].dt.year - df["date"].dt.year.min()) * 12 + df["date"].dt.month - 1
    df[["id", "title", "text", "primary", "categories", "date", "month"]].to_parquet(DATA / "sample.parquet")
    print(f"sample: {len(df):,} docs, {df['date'].min():%Y-%m} .. {df['date'].max():%Y-%m}, "
          f"{df['month'].max() + 1} months")
    print(df.groupby(df["date"].dt.year).size().to_string())


if __name__ == "__main__":
    main()
