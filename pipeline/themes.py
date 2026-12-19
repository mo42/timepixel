"""Step 6: split each diagram's vertical axis into theme bands and explain each in words.

Bands    -- optimal segmentation of the 1D axis into K contiguous bands that
            minimises the within-band scatter of the embeddings (dynamic
            programming over 256 fine rows; Fisher's "natural breaks" for vectors).
Evidence -- per band: its c-TF-IDF terms, categories (arXiv fields, Old Bailey offences),
            the years its share of the collection peaked, and the most typical document of
            each fine row inside it (so the titles cover the band's sub-themes, not just
            its centre). Prompt and categories come from corpora.py.
Caption  -- a small instruction-tuned language model, run locally at build time,
            turns that evidence into a short title and a one-sentence explanation.
            It sees only the evidence above; nothing leaves the machine.
Share    -- the band's share of each year's documents (sparkline in the site).

Output: data/<dataset>/themes_<method>.json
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
from corpora import CONFIG
from terms import METHODS, ctfidf_terms, term_counts

FINE = 256         # rows the segmentation works on
K = 10             # bands per diagram
MIN_SHARE = 0.03   # smallest band, as a share of all documents
TITLES = 10        # typical document titles shown to the captioning model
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


ERAS = CONFIG.eras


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
    out = [titles.iat[i] for i in dict.fromkeys(picks)]
    return [t.split(CONFIG.title_sep, 1)[-1] for t in out] if CONFIG.title_sep else out


PROMPT = CONFIG.prompt
EXAMPLE = CONFIG.example                 # one worked example that fixes format, length and tone
BANNED = re.compile(CONFIG.banned, re.I)
BANNED_TITLE = re.compile(CONFIG.banned_title, re.I)
CENTURY = re.compile(r"\b(?:(early|mid|late)[- ])?(\d{1,2})(?:st|nd|rd|th)[- ]century\b", re.I)
THIRD = {"early": (0, 34), "mid": (33, 67), "late": (66, 100), "": (0, 100)}


def period_ok(title: str, peak: str) -> bool:
    """A century named in a title ('early 18th century' = 1700-1733) must overlap the years the
    band peaked ('1757-1837')."""
    y = [int(v) for v in re.findall(r"\d{4}", peak)]
    y0, y1 = min(y), max(y)
    for part, c in CENTURY.findall(title):
        a, b = THIRD[part.lower()]
        if not ((int(c) - 1) * 100 + a <= y1 and (int(c) - 1) * 100 + b >= y0):
            return False
    return True


class Captioner:
    def __init__(self) -> None:
        torch.set_num_threads(8)
        self.tok = AutoTokenizer.from_pretrained(LLM)
        self.model = AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=torch.bfloat16)
        self.model.eval()

    def generate(self, prompt: str, sample: bool) -> str:
        msgs = [{"role": "system", "content": CONFIG.writer},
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
              and not BANNED.search(s) and not BANNED_TITLE.search(t))
        return cap if ok or (not strict and t and s and t.isascii() and s.isascii()) else {}

    def __call__(self, evidence: dict, taken: list[str] = ()) -> dict:
        prompt = PROMPT.format(**evidence)
        if taken:
            prompt += ("\n\nOther groups on the same axis are already titled: " + "; ".join(taken)
                       + ". Give this group a different title that sets it apart, for example by its period, "
                         "its setting or the form of its records.")
        loose = {}
        for attempt in range(6):          # greedy first; resample if the answer breaks the rules
            text = self.generate(prompt, sample=attempt > 0)
            cap = self.parse(text)
            if cap and not period_ok(cap["title"], evidence["peak"]):
                cap = {}
            if cap:
                return {"title": cap["title"].rstrip("."), "sentence": cap["sentence"]}
            if not loose and (c := self.parse(text, strict=False)) and period_ok(c["title"], evidence["peak"]):
                loose = c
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
        out, evidences = [], []
        for b, (p0, p1, m) in enumerate(bands):
            share = yearly_share(month, m, years)
            s = np.array(share)
            hot = np.flatnonzero(s >= 0.8 * s.max())
            peak = [start + int(hot.min()), start + int(hot.max())]
            cats = df["primary"].iloc[m].value_counts(normalize=True).head(3)
            evidence = {
                "terms": ", ".join(terms[b]),
                "fields": ", ".join(f"{CONFIG.field_name(c)} ({v:.0%})" for c, v in cats.items()),
                "peak": f"{peak[0]}" if peak[0] == peak[1] else f"{peak[0]}-{peak[1]}",
                "titles": "\n".join(
                    f"{CONFIG.typical} {y0}-{y1}:\n" + "\n".join(f"- {t}" for t in typical_titles(p, emb, m, df["title"], yr_mask(y0, y1)))
                    for y0, y1 in ERAS),
            }
            t = time.time()
            cap = caption(evidence)
            evidences.append(evidence)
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
        # a title that repeats tells the reader nothing: caption those bands again, told the others' titles
        for b, th in enumerate(out):
            key = th["title"].lower()
            if sum(o["title"].lower() == key for o in out) > 1:
                cap = caption(evidences[b], taken=[o["title"] for o in out if o is not th])
                if cap["title"] and all(cap["title"].lower() != o["title"].lower() for o in out):
                    th["title"], th["sentence"] = cap["title"], cap["sentence"]
                print(f"{method} re-captioned [{th['p0']:.2f}-{th['p1']:.2f}]  {th['title']}\n    {th['sentence']}", flush=True)
        (DATA / f"themes_{method}.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
