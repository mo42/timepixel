"""Step 1 (Old Bailey): download the Old Bailey Online XML and split it into trials.

Source: Old Bailey Online XML Data, University of Sheffield ORDA,
doi:10.15131/shef.data.4775434 (CC BY-NC 4.0). The Proceedings of the Old Bailey,
1674-1913: 2,163 session papers, each holding the session's trials in TEI-like XML.

One document = one <div1 type="trialAccount">. Its text is the transcript with
personal names removed (they say nothing about the theme and would dominate the
label terms); its category is the first offence's subcategory (e.g. pocketpicking,
highwayRobbery), or its category where no subcategory is given.

Output: data/oldbailey/trials.parquet with columns
    id (e.g. t18070916-1), title (defendant: offence), text, primary, category, date
"""
from __future__ import annotations

import re
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from common import DATA
from corpora import OB_OFFENCES

URL = "https://ndownloader.figshare.com/files/7979134"   # OBO_XML_7-2.zip, 315 MB
RAW = DATA / "raw"
MAX_CHARS = 6000          # long trials run to 100k+ words; the opening carries the case
_WS = re.compile(r"\s+")
_NUMBER = re.compile(r"^\s*\d+\s*\.\s*")   # the running trial number, "523. "
_GAP = re.compile(r"\s+([,.;:])")              # space left before punctuation where a name was
_LEAD = re.compile(r"^[\s,.;:]+")
# modern editorial notes of Old Bailey Online: keep the outcome, drop the cross-reference,
# e.g. "[Transportation. See summary.]" -> "Transportation.", "[Text unreadable in original.]" -> ""
_NOTE = re.compile(r"\[\s*([^\]]*?)[\s.:]*see (?:summary|original(?: trial)? image)\.?\s*\]", re.I)
_UNREADABLE = re.compile(r"\[\s*text unreadable in original\.?\s*\]", re.I)


def download() -> Path:
    zpath = RAW / "OBO_XML_7-2.zip"
    if not zpath.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, zpath)
    papers = RAW / "sessionsPapers"
    if not papers.exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(RAW)
    return papers


def text_of(node: ET.Element, out: list[str]) -> None:
    """Running text of a node, without personal names (the tail after a name is kept)."""
    if node.tag != "persName" and node.text:
        out.append(node.text)
    if node.tag != "persName":
        for child in node:
            text_of(child, out)
            if child.tail:
                out.append(child.tail)


def clean(parts: list[str]) -> str:
    return _GAP.sub(r"\1", _WS.sub(" ", "".join(parts))).strip()


_FELONIOUSLY = re.compile(r"^(?:that he |that she |that they )?feloniously\s+", re.I)
_CRIME_DATE = re.compile(r",?\s*on the \d+\w*(?: day)? of \w+(?:,? \d{4})?\s*,?", re.I)


_FOR = re.compile(r"^(?:indicted )?for\s+", re.I)
_DANGLING = re.compile(r"\s+(?:of|on|upon|with|against)$", re.I)          # "Wilful murder of" (name removed)
_VAGUE = re.compile(r"^(?:an?(?:nother)? )?(?:(like|similar) offen[cs]e|misdemean(?:o|ou)r)$", re.I)


def short(s: str, offence: str, n: int = 90) -> str:
    """'feloniously stealing, on the 5th of September, a pair of shoes' -> 'Stealing a pair of shoes';
    'For a like offence' -> 'Coining (a like offence)'."""
    s = _CRIME_DATE.sub(" ", _FELONIOUSLY.sub("", s))
    s = _WS.sub(" ", _GAP.sub(r"\1", s)).strip(" ,.;")
    s = _DANGLING.sub("", _FOR.sub("", s))
    vague = _VAGUE.match(s)
    if vague or not s:
        name = OB_OFFENCES.get(offence, offence)
        s = f"{name} ({'a like offence' if vague and vague[1] else 'misdemeanour' if vague else 'no details'})"
    s = s[:1].upper() + s[1:]
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + "…"


def parse_trial(div: ET.Element) -> dict | None:
    interp = {i.get("type"): i.get("value") for i in div.iter("interp") if i.get("inst") == div.get("id")}
    date = interp.get("date")
    off = next((rs for rs in div.iter("rs") if rs.get("type") == "offenceDescription"), None)
    if not date or off is None:
        return None
    oi = {i.get("type"): i.get("value") for i in off.iter("interp")}
    parts: list[str] = []
    for p in div:
        if p.tag == "p":
            chunk: list[str] = []
            text_of(p, chunk)
            parts.append(clean(chunk))
    text = " ".join(x for x in parts if x)
    text = _UNREADABLE.sub("", _NOTE.sub(lambda m: f"{m[1]}." if m[1] else "", text))
    text = _LEAD.sub("", _NUMBER.sub("", _WS.sub(" ", text)))
    names = []
    for pn in div.iter("persName"):
        if pn.get("type") == "defendantName":
            names.append(clean(list(pn.itertext())).title())
    who = names[0] if len(names) == 1 else f"{names[0]} and {len(names) - 1} other{'s' if len(names) > 2 else ''}" if names else "Unknown"
    offence = []
    text_of(off, offence)
    offence = clean(offence).strip(" ,.;")
    category = oi.get("offenceCategory") or "unknown"
    sub = oi.get("offenceSubcategory")
    primary = f"other_{category}" if sub == "other" else sub or category
    offence = short(offence, primary)
    return {
        "id": div.get("id"),
        "title": f"{who}: {offence}",
        "text": text[:MAX_CHARS],
        "primary": primary,
        "category": category,
        "date": pd.to_datetime(date, format="%Y%m%d", errors="coerce"),
    }


def parse_file(path: Path) -> list[dict]:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError as e:
        print(f"skip {path.name}: {e}")
        return []
    rows = []
    for div in root.iter("div1"):
        if div.get("type") == "trialAccount":
            row = parse_trial(div)
            if row:
                rows.append(row)
    return rows


def main() -> None:
    files = sorted(download().glob("*.xml"))
    with Pool() as pool:
        rows = [r for rs in tqdm(pool.imap(parse_file, files, chunksize=8), total=len(files), desc="sessions") for r in rs]
    df = pd.DataFrame(rows).dropna(subset=["date"])
    df = df[df["text"].str.len() > 0].drop_duplicates("id").sort_values(["date", "id"]).reset_index(drop=True)
    df.to_parquet(DATA / "trials.parquet")
    print(f"kept {len(df):,} trials, {df['date'].min():%Y-%m-%d} .. {df['date'].max():%Y-%m-%d}")
    print(df["category"].value_counts().to_string())
    print(df["primary"].value_counts().to_string())


if __name__ == "__main__":
    main()
