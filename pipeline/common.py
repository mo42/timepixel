"""Shared paths and small helpers for the pipeline."""
from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# which collection the pipeline works on (see corpora.py); each has its own folders
DATASET = os.environ.get("DATASET", "arxiv")
DATA = ROOT / "data" / DATASET
WEB_DATA = ROOT / "web" / "data" / DATASET
DATA.mkdir(parents=True, exist_ok=True)

SEED = 42
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# The same model, exported to ONNX for transformers.js, so queries typed in the
# browser land in the same vector space as the documents.
# bge models embed short search queries with this instruction; documents get none.

_MATH = re.compile(r"\$[^$]*\$")
_URL = re.compile(r"https?://\S+|www\.\S+")
_LATEX_CMD = re.compile(r"\\[a-zA-Z]+(\{[^}]*\})?")
_WS = re.compile(r"\s+")


def clean(text: str) -> str:
    """Remove inline maths, URLs and LaTeX commands from an abstract."""
    text = _MATH.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _LATEX_CMD.sub(" ", text)
    return _WS.sub(" ", text).strip()


def doc_text(title: str, abstract: str) -> str:
    return f"{title}. {abstract}"
