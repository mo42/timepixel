"""Step 1: download the arXiv metadata snapshot and keep computer-science papers.

Output: data/arxiv_cs.parquet with columns
    id, title, abstract, primary (first listed category), categories, date (first version)
"""
from __future__ import annotations

import argparse
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from tqdm import tqdm

REPO = "librarian-bots/arxiv-metadata-snapshot"
DATA = Path(__file__).resolve().parent.parent / "data"
COLS = ["id", "title", "abstract", "categories", "versions"]


def first_version_date(versions) -> pd.Timestamp | None:
    if versions is None or len(versions) == 0:
        return None
    try:
        return pd.Timestamp(parsedate_to_datetime(versions[0]["created"])).tz_localize(None)
    except (TypeError, ValueError):
        return None


def keep(categories: str, prefixes: tuple[str, ...]) -> bool:
    # A paper belongs to the collection if its *primary* (first) category matches.
    return categories.split(" ", 1)[0].startswith(prefixes)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", nargs="+", default=["cs."])
    args = ap.parse_args()
    prefixes = tuple(args.prefix)

    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset") if f.endswith(".parquet"))
    frames = []
    for name in tqdm(files, desc="shards"):
        path = hf_hub_download(REPO, name, repo_type="dataset", cache_dir=DATA / "hf")
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=COLS).to_pandas()
            df = df[df["categories"].map(lambda c: keep(c, prefixes))]
            df["date"] = df["versions"].map(first_version_date)
            df["primary"] = df["categories"].str.split(" ").str[0]
            frames.append(df.drop(columns="versions"))

    out = pd.concat(frames, ignore_index=True).dropna(subset=["date", "abstract"])
    for c in ("title", "abstract"):
        out[c] = out[c].str.replace(r"\s+", " ", regex=True).str.strip()
    out = out.drop_duplicates("id").sort_values("date").reset_index(drop=True)
    DATA.mkdir(exist_ok=True)
    out.to_parquet(DATA / "arxiv_cs.parquet")
    print(f"kept {len(out):,} papers, {out['date'].min()} .. {out['date'].max()}")
    print(out["primary"].value_counts().head(15))


if __name__ == "__main__":
    main()
