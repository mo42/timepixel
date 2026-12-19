"""The collections the pipeline can work on. DATASET=<name> picks one (default: arxiv).

Everything that differs between collections lives here: sampling, category names,
the captioning prompt for theme bands, and the wording and links of the page.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from common import DATASET


@dataclass(frozen=True)
class Dataset:
    # sampling (sample.py)
    n: int                       # documents in the sample
    floor: int                   # every year gets at least this many (or all it has)
    start: str                   # earliest date kept
    # theme captions (themes.py)
    eras: tuple[tuple[int, int], ...]        # periods for the typical titles shown to the model
    categories: dict[str, str]               # category code -> words
    writer: str                              # system prompt
    prompt: str                              # evidence template: {terms} {fields} {peak} {titles}
    example: tuple[str, str]                 # one worked example (made-up evidence, answer)
    banned: str                              # regex: sentence openings and words to avoid
    banned_title: str                        # regex: words to avoid in titles
    typical: str                             # heading of the example list, e.g. "Typical titles"
    title_sep: str | None = None             # show only the part of a title after this to the model
    # the page (export.py -> meta.json)
    page: dict = field(default_factory=dict)

    def field_name(self, code: str) -> str:
        return self.categories.get(code, code)


# ---------------------------------------------------------------- arXiv computer science

ARXIV_FIELDS = {
    "cs.AI": "artificial intelligence", "cs.AR": "hardware architecture", "cs.CC": "computational complexity",
    "cs.CE": "computational science and engineering", "cs.CG": "computational geometry",
    "cs.CL": "natural language processing", "cs.CR": "security and cryptography", "cs.CV": "computer vision",
    "cs.CY": "computers and society", "cs.DB": "databases", "cs.DC": "distributed and parallel computing",
    "cs.DL": "digital libraries", "cs.DM": "discrete mathematics", "cs.DS": "algorithms and data structures",
    "cs.ET": "emerging technologies", "cs.FL": "formal languages and automata", "cs.GL": "general literature",
    "cs.GR": "graphics", "cs.GT": "game theory", "cs.HC": "human-computer interaction",
    "cs.IR": "information retrieval", "cs.IT": "information theory", "cs.LG": "machine learning",
    "cs.LO": "logic in computer science", "cs.MA": "multi-agent systems", "cs.MM": "multimedia",
    "cs.MS": "mathematical software", "cs.NA": "numerical analysis", "cs.NE": "neural and evolutionary computing",
    "cs.NI": "networking", "cs.OH": "other computer science", "cs.OS": "operating systems", "cs.PF": "performance",
    "cs.PL": "programming languages", "cs.RO": "robotics", "cs.SC": "symbolic computation",
    "cs.SD": "sound and audio", "cs.SE": "software engineering", "cs.SI": "social and information networks",
    "cs.SY": "systems and control",
}

ARXIV_PROMPT = """Evidence about one group of computer-science papers:

Distinctive terms: {terms}
Fields: {fields}
Share of all papers highest in: {peak}
{titles}

Answer with exactly two lines:
Title: <2 to 5 words naming the research area>
Sentence: <at most 30 words: the concrete problems and methods, and how the focus moved over the years>"""

ARXIV = Dataset(
    n=100_000, floor=1500, start="2000-01-01",
    eras=((2000, 2009), (2010, 2018), (2019, 2026)),
    categories=ARXIV_FIELDS,
    writer="You are a concise science writer. Always answer in English.",
    prompt=ARXIV_PROMPT,
    example=(ARXIV_PROMPT.format(
        terms="query, index, join, xml, optimizer, transaction, learned index, vector search",
        fields="databases (81%), information retrieval (9%), distributed and parallel computing (5%)",
        peak="2003-2008",
        titles="Typical titles 2000-2009:\n- Efficient Processing of XPath Queries\n- Adaptive Join Ordering for Streams\n"
               "Typical titles 2010-2018:\n- Transaction Processing on Modern Hardware\n- Learned Index Structures\n"
               "Typical titles 2019-2026:\n- Approximate Nearest-Neighbour Search at Scale\n- LLM-Generated SQL Queries"),
        "Title: Database query processing\n"
        "Sentence: Answering queries over relational and XML data quickly, from indexes, joins and transactions "
        "to learned optimisers, vector search and SQL written by language models."),
    banned=r"^(this|these|the papers|research|in this|over the|in recent|early studies)|\b(arxiv|papers?)\b",
    banned_title=r"\b(research|papers?|arxiv|studies)\b",
    typical="Typical titles",
    page={
        "title": "Timepixel — computer science on arXiv, 2000–2026",
        "description": "100,000 arXiv computer-science papers as one pixel image: time left to right, "
                       "meaning top to bottom, with labelled spots and themes.",
        "unit": ["paper", "papers"],
        "what": "arXiv computer-science papers",
        "shareOf": "arXiv",
        "link": "https://arxiv.org/abs/{id}",
        "source": "",
        "minDocs": 1200,
        # academic filler that marks writing style rather than topic (never used as a label term)
        "filler": """give remain set show present propose use paper result method approach also well new provide
            study work make obtain base find consider allow introduce develop demonstrate achieve address describe
            discuss focus include investigate leverage outperform perform existing various several different many
            however recent significant significantly""".split(),
    },
)


# ---------------------------------------------------------------- Old Bailey Proceedings, 1674-1913

def _words(code: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", code).lower()


_OB_CATEGORIES = {
    "theft": "theft", "deception": "deception", "royalOffences": "royal offences", "violentTheft": "violent theft",
    "breakingPeace": "breaking the peace", "sexual": "sexual offences", "kill": "killing",
    "miscellaneous": "miscellaneous offences", "damage": "damage to property",
}
_OB_SUB = {
    "coiningOffences": "coining", "theftFromPlace": "theft from a specified place",
    "stealingFromMaster": "stealing from a master", "animalTheft": "animal theft", "mail": "theft of mail",
    "receiving": "receiving stolen goods", "bankrupcy": "bankruptcy", "returnFromTransportation":
    "returning from transportation", "assaultWithIntent": "assault with intent", "concealingABirth":
    "concealing a birth", "pervertingJustice": "perverting justice", "keepingABrothel": "keeping a brothel",
    "illegalAbortion": "illegal abortion", "assaultWithSodomiticalIntent": "assault with sodomitical intent",
    "gameLawOffence": "game law offence", "seducingAllegiance": "seducing allegiance", "taxOffences": "tax offences",
    "religiousOffences": "religious offences", "habitualCriminal": "habitual criminal",
}
_OB_CODES = """grandLarceny simpleLarceny theftFromPlace pocketpicking stealingFromMaster coiningOffences burglary
    forgery fraud wounding robbery embezzlement animalTheft housebreaking highwayRobbery shoplifting murder bigamy
    manslaughter rape mail receiving perjury sodomy pettyLarceny assault assaultWithIntent libel concealingABirth
    arson indecentAssault bankrupcy infanticide returnFromTransportation extortion pervertingJustice conspiracy
    kidnapping riot keepingABrothel taxOffences threateningBehaviour illegalAbortion assaultWithSodomiticalIntent
    seditiousWords seditiousLibel treason religiousOffences gameLawOffence pettyTreason seducingAllegiance piracy
    vagabond barratry habitualCriminal""".split()
OB_OFFENCES = {c: _OB_SUB.get(c, _words(c)) for c in _OB_CODES}
OB_OFFENCES |= _OB_CATEGORIES
OB_OFFENCES |= {f"other_{c}": f"other {w}" for c, w in _OB_CATEGORIES.items()}

OB_PROMPT = """Evidence about one group of criminal trials at the Old Bailey, London's central criminal court:

Distinctive terms: {terms}
Offences: {fields}
Share of all trials highest in: {peak}
{titles}

Answer with exactly two lines:
Title: <2 to 5 words naming the kind of crime or case>
Sentence: <at most 30 words: what happened in these cases, concretely, and how they changed over the years>"""

OLDBAILEY = Dataset(
    n=100_000, floor=400, start="1674-01-01",
    eras=((1674, 1759), (1760, 1834), (1835, 1913)),
    categories=OB_OFFENCES,
    writer="You are a concise historian. Always answer in English.",
    prompt=OB_PROMPT,
    example=(OB_PROMPT.format(
        terms="shilling, counterfeit, sixpence, bad money, utter, mould, plaster, file",
        fields="coining (82%), fraud (6%), receiving stolen goods (4%)",
        peak="1785-1830",
        titles="Typical cases 1674-1759:\n- John Pike: for counterfeiting the current coin of this kingdom\n"
               "Typical cases 1760-1834:\n- Mary Hall: uttering a counterfeit shilling, knowing it to be false\n"
               "Typical cases 1835-1913:\n- Henry Cole: having in his possession a mould for making false coin"),
        "Title: Counterfeit coin\n"
        "Sentence: Making and passing false shillings and sixpences, from clipping and filing real coin to "
        "plaster moulds in back rooms and bad money passed in shops and public houses."),
    banned=r"^(this|these|the trials|the cases|in this|over the|cases)|\b(old bailey|trials?|reflect\w*|societal)\b",
    banned_title=r"\b(trials?|cases?|old bailey)\b",
    typical="Typical cases",
    title_sep=": ",                          # "Thomas Rose: stealing a gown" -> no names for the model
    page={
        "title": "Timepixel — trials at the Old Bailey, 1674–1913",
        "description": "100,000 criminal trials at London's Old Bailey as one pixel image: time left to right, "
                       "meaning top to bottom, with labelled spots and themes.",
        "unit": ["trial", "trials"],
        "what": "trials at the Old Bailey",
        "shareOf": "all trials",
        "link": "https://www.oldbaileyonline.org/record/{id}",
        "source": 'Data: <a href="https://www.oldbaileyonline.org/">Old Bailey Online</a>, '
                  '<a href="https://doi.org/10.15131/shef.data.4775434">CC BY-NC 4.0</a>.',
        "minDocs": 600,
        # courtroom filler: who speaks and how, dates and jury names, not what the case is about
        "filler": """say go take see know come tell ask find get give look think put make prisoner witness court
            lordship gentleman jury examine cross-examine q indict january february march april may june july
            august september october november december first second third fourth fifth sixth seventh eighth
            middlesex london essex surrey kent before mr esq recorder serjeant common justice""".split(),
    },
)


DATASETS = {"arxiv": ARXIV, "oldbailey": OLDBAILEY}
if DATASET not in DATASETS:
    raise SystemExit(f"DATASET={DATASET!r}: choose one of {', '.join(DATASETS)}")
CONFIG = DATASETS[DATASET]
