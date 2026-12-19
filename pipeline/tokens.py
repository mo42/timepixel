"""Step 3: lemmatised text, used only to *describe* regions with readable terms.

Documents are represented by embeddings (embed.py); embedding dimensions are not
words, so labels need a separate vocabulary.  As in the paper (Sec. 3.1) we
tokenize, POS-tag and keep lemmas of nouns, verbs, adjectives and adverbs.

Output: data/<dataset>/lemmas.parquet
"""
from __future__ import annotations

from multiprocessing import Pool

import nltk
import pandas as pd
from tqdm import tqdm

from common import DATA

for pkg in ("punkt_tab", "averaged_perceptron_tagger_eng", "wordnet", "stopwords"):
    nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords, wordnet  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402

_POS = {"N": wordnet.NOUN, "V": wordnet.VERB, "J": wordnet.ADJ, "R": wordnet.ADV}
_STOP = set(stopwords.words("english"))
_lemmatizer = WordNetLemmatizer()


def lemmatize(text: str) -> str:
    out = []
    for word, tag in nltk.pos_tag(nltk.word_tokenize(text.lower())):
        pos = _POS.get(tag[:1])
        if pos is None or not word.isalpha() or len(word) < 2 or word in _STOP:
            continue
        out.append(_lemmatizer.lemmatize(word, pos))
    return " ".join(out)


def main() -> None:
    df = pd.read_parquet(DATA / "sample.parquet")
    with Pool() as pool:
        lemmas = list(tqdm(pool.imap(lemmatize, df["text"], chunksize=256), total=len(df), desc="lemmatize"))
    pd.DataFrame({"lemmas": lemmas}).to_parquet(DATA / "lemmas.parquet")
    print(f"lemmatised {len(lemmas):,} documents")


if __name__ == "__main__":
    main()
