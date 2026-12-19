"""Step 1: download the collection chosen by DATASET (see corpora.py) into data/<dataset>/."""
from __future__ import annotations

import importlib

from common import DATASET

if __name__ == "__main__":
    importlib.import_module(f"fetch_{DATASET}").main()
