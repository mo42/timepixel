"""Step 6: split each diagram's vertical axis into theme bands and explain each in words.

Bands    -- optimal segmentation of the 1D axis into K contiguous bands that
            minimises the within-band scatter of the embeddings (dynamic
            programming over 256 fine rows; Fisher's "natural breaks" for vectors).
Evidence -- per band: its c-TF-IDF terms, arXiv fields, the years its share of arXiv
            peaked, and the most typical paper of each fine row inside it (so the
            titles cover the band's sub-themes, not just its centre).
Caption  -- a small instruction-tuned language model, run locally at build time,
            turns that evidence into a short title and a one-sentence explanation.
            It sees only the evidence above; nothing leaves the machine.
Share    -- the band's share of each year's papers (sparkline in the site).

Output: data/themes_<method>.json
"""
from __future__ import annotations

import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DATA
from summary_fields import FIELDS
from terms import METHODS, ctfidf_terms, term_counts

FINE = 256         # rows the segmentation works on
K = 10             # bands per diagram
MIN_SHARE = 0.03   # smallest band, as a share of all papers
TITLES = 10        # typical paper titles shown to the captioning model
LLM = os.environ.get("THEME_LLM", "Qwen/Qwen2.5-3B-Instruct")   # any chat model on the HF hub

def segment(p: np.ndarray, emb: np.ndarray, k: int, min_n: int) -> list[tuple[float, float, np.ndarray]]:
    """Optimal 1D segmentation of the axis into k bands (minimum within-band sum of squares)."""
    row = np.minimum((p * FINE).astype(int), FINE - 1)
    n = np.bincount(row, minlength=FINE).astype(float)
    S = np.zeros((FINE, emb.shape[1]))
    np.add.at(S, row, emb)
    Pn = np.concatenate([[0], np.cumsum(n)])
    PS = np.vstack([np.zeros(emb.shape[1]), np.cumsum(S, axis=0)])

    def cost(b: int) -> np.ndarray:   # cost of segments [a, b) for all a < b (unit vectors: |x|^2 = 1)
        cnt = Pn[b] - Pn[:b]
        s = PS[b] - PS[:b]
        c = cnt - (s * s).sum(axis=1) / np.maximum(cnt, 1)
        c[cnt < min_n] = np.inf
        return c

    costs = [None] + [cost(b) for b in range(1, FINE + 1)]
    D = np.full((k + 1, FINE + 1), np.inf)
    back = np.zeros((k + 1, FINE + 1), dtype=int)
    D[0, 0] = 0
    for j in range(1, k + 1):
        for b in range(1, FINE + 1):
            v = D[j - 1, :b] + costs[b]
            a = int(np.argmin(v))
            D[j, b], back[j, b] = v[a], a
    cuts, b = [FINE], FINE
    for j in range(k, 0, -1):
        b = back[j, b]
        cuts.append(b)
    cuts = cuts[::-1]
    return [(a / FINE, b / FINE, np.flatnonzero((row >= a) & (row < b))) for a, b in zip(cuts, cuts[1:])]


ERAS = ((2000, 2009), (2010, 2018), (2019, 2026))


def typical_titles(p: np.ndarray, emb: np.ndarray, m: np.ndarray, titles: pd.Series, mask: np.ndarray) -> list[str]:
    """The most typical paper of each fine row in the band (among papers in mask), thinned evenly
    to TITLES, so the titles cover the band's sub-themes, not just its centre."""
    m = m[mask[m]]
    row = np.minimum((p[m] * FINE).astype(int), FINE - 1)
    picks = []
    for r in np.unique(row):
        g = m[row == r]
        if len(g) < 8:
            continue
        picks.append(g[np.argmax(emb[g] @ emb[g].mean(axis=0))])
    if not picks:
        return []
    picks = [picks[i] for i in np.linspace(0, len(picks) - 1, min(TITLES, len(picks))).round().astype(int)]
    return [titles.iat[i] for i in dict.fromkeys(picks)]


PROMPT = """Evidence about one group of computer-science papers:

Distinctive terms: {terms}
Fields: {fields}
Share of all papers highest in: {peak}
{titles}

Answer with exactly two lines:
Title: <2 to 5 words naming the research area>
Sentence: <at most 30 words: the concrete problems and methods, and how the focus moved over the years>"""

# one worked example (made-up evidence) that fixes format, length and tone
EXAMPLE = (PROMPT.format(
    terms="query, index, join, xml, optimizer, transaction, learned index, vector search",
    fields="databases (81%), information retrieval (9%), distributed and parallel computing (5%)",
    peak="2003-2008",
    titles="Typical titles 2000-2009:\n- Efficient Processing of XPath Queries\n- Adaptive Join Ordering for Streams\n"
           "Typical titles 2010-2018:\n- Transaction Processing on Modern Hardware\n- Learned Index Structures\n"
           "Typical titles 2019-2026:\n- Approximate Nearest-Neighbour Search at Scale\n- LLM-Generated SQL Queries"),
    "Title: Database query processing\n"
    "Sentence: Answering queries over relational and XML data quickly, from indexes, joins and transactions "
    "to learned optimisers, vector search and SQL written by language models.")

BANNED = re.compile(r"^(this|these|the papers|research|in this|over the|in recent|early studies)|\b(arxiv|papers?)\b", re.I)


class Captioner:
    def __init__(self) -> None:
        torch.set_num_threads(8)
        self.tok = AutoTokenizer.from_pretrained(LLM)
        self.model = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=torch.bfloat16)
        self.model.eval()

    def generate(self, prompt: str, sample: bool) -> str:
        msgs = [{"role": "system", "content": "You are a concise science writer. Always answer in English."},
                {"role": "user", "content": EXAMPLE[0]}, {"role": "assistant", "content": EXAMPLE[1]},
                {"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=140, do_sample=sample, temperature=0.7 if sample else None,
                                      top_p=0.9 if sample else None, top_k=None)
        return self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)

    @staticmethod
    def parse(text: str, strict: bool = True) -> dict:
        """Accepts 'Title: ... / Sentence: ...' lines or a JSON object; keeps the first sentence."""
        cap = {}
        for key in ("title", "sentence"):
            m = re.search(rf'"?{key}"?\s*[:=]\s*"?(.+?)"?\s*,?\s*$', text, re.I | re.M)
            if m:
                cap[key] = m.group(1).strip().strip('"*').strip()
        if cap.get("sentence"):
            cap["sentence"] = re.split(r"(?<=\.)\s+(?=[A-Z])", cap["sentence"])[0]
        t, s = cap.get("title", ""), cap.get("sentence", "")
        ok = (t.isascii() and s.isascii() and 1 <= len(t.split()) <= 5 and 8 <= len(s.split()) <= 34
              and not BANNED.search(s) and not re.search(r"\b(research|papers?|arxiv|studies)\b", t, re.I))
        return cap if ok or (not strict and t and s and t.isascii() and s.isascii()) else {}

    def __call__(self, evidence: dict) -> dict:
        prompt = PROMPT.format(**evidence)
        loose = {}
        for attempt in range(6):          # greedy first; resample if the answer breaks the rules
            text = self.generate(prompt, sample=attempt > 0)
            cap = self.parse(text)
            if cap:
                return {"title": cap["title"].rstrip("."), "sentence": cap["sentence"]}
            loose = loose or self.parse(text, strict=False)
        if loose:                         # nothing met every rule: keep the first readable answer
            return {"title": " ".join(loose["title"].split()[:6]).rstrip("."), "sentence": loose["sentence"]}
        return {"title": "", "sentence": ""}


def yearly_share(month: np.ndarray, members: np.ndarray, years: int) -> list[float]:
    tot = np.bincount(month // 12, minlength=years).astype(float)
    inside = np.bincount(month[members] // 12, minlength=years)
    return np.round(inside / np.maximum(tot, 1), 4).tolist()


def main() -> None:
    df = pd.read_parquet(DATA / "sample.parquet")
    emb = np.load(DATA / "emb.npy")
    month = df["month"].to_numpy()
    years = int(month.max()) // 12 + 1
    start = int(df["date"].min().year)
    C, vocab = term_counts()
    year = df["date"].dt.year.to_numpy()
    yr_mask = lambda y0, y1: (year >= y0) & (year <= y1)
    caption = Captioner()

    for method in METHODS:
        path = DATA / f"pos_{method}.npy"
        if not path.exists():
            continue
        p = np.load(path)
        bands = segment(p, emb, K, int(MIN_SHARE * len(df)))
        members = [m for _, _, m in bands]
        terms = ctfidf_terms(C, vocab, members)
        out = []
        for b, (p0, p1, m) in enumerate(bands):
            share = yearly_share(month, m, years)
            s = np.array(share)
            hot = np.flatnonzero(s >= 0.8 * s.max())
            peak = [start + int(hot.min()), start + int(hot.max())]
            cats = df["primary"].iloc[m].value_counts(normalize=True).head(3)
            evidence = {
                "terms": ", ".join(terms[b]),
                "fields": ", ".join(f"{FIELDS.get(c, c)} ({v:.0%})" for c, v in cats.items()),
                "peak": f"{peak[0]}" if peak[0] == peak[1] else f"{peak[0]}-{peak[1]}",
                "titles": "\n".join(
                    f"Typical titles {y0}-{y1}:\n" + "\n".join(f"- {t}" for t in typical_titles(p, emb, m, df["title"], yr_mask(y0, y1)))
                    for y0, y1 in ERAS),
            }
            t = time.time()
            cap = caption(evidence)
            out.append({
                "p0": p0, "p1": p1, "n": int(len(m)),
                "title": cap["title"] or " · ".join(terms[b][:3]),
                "sentence": cap["sentence"],
                "terms": terms[b][:5],
                "cats": [[c, round(float(v), 3)] for c, v in cats.items()],
                "share": share,
                "peak": peak,
            })
            print(f"{method} [{p0:.2f}-{p1:.2f}] {len(m):>6} ({time.time() - t:.0f}s)  {out[-1]['title']}\n    {cap['sentence']}", flush=True)
        (DATA / f"themes_{method}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
