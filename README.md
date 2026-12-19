# Timepixel

A re-implementation and extension of

> M. Knabben, M. Baumann, T. Blascheck, T. Ertl, S. Koch.
> **Visualizing Temporal-Thematic Patterns in Text Collections.** VMV 2021.
> [doi:10.2312/vmv.20211366](https://doi.org/10.2312/vmv.20211366)

Every document becomes one point in a pixel diagram: **x = time**, **y = a 1D
projection of its content**. Densities are normalised per time column (rank) and
shown on a single-hue colour scale, so themes appear as bright horizontal streaks
that begin, drift and fade. Two collections:

- **arXiv**: 100k computer-science abstracts, 2000–2026
- **Old Bailey**: 100k criminal trials at London's central criminal court, 1674–1913
  ([screenshot and details below](#collections))

![Timepixel: 100k arXiv CS papers, 2000–2026. Time runs left to right, meaning top to bottom; amber ellipses mark automatically found spots, the right column labels the theme bands.](docs/screenshot.png)

## What is reproduced, what is new

| | Paper | Here |
|---|---|---|
| Text representation | tf-idf of POS-filtered lemmas | sentence embeddings (`bge-small-en-v1.5`, 384-d) |
| 1D projection | online SOM (k = ⌈2√n⌉, r = 0.1k), UMAP (1 component, min_dist 0, cosine) | same parameters; **batch** SOM (seconds instead of days) with PCA initialisation and continuous positions between cells |
| Image | counts per (time, position), per-column rank normalisation, black-body colours | same; adaptive time pooling (≥ N papers per column), contrast exponent, vertical smoothing; a single-hue scale so the amber annotations stand out |
| Row descriptions | terms read off SOM cell vectors | **theme bands** (optimal 1D segmentation of the embeddings), each with a title and a sentence written by a small local language model from c-TF-IDF terms, fields, peak years and typical titles per era; a sparkline of yearly share |
| Annotations | manual | **automatic spots** (scan statistic + magic-wand region growing), **magic-wand selection**, labels in the margins |
| Interaction | hover terms, salient labels, time brush, region → texts | live magic-wand area under the pointer with a **plain-language summary** and its characteristic papers in a card; click keeps an area (labelled like a spot) and pins its card |
| Evaluation | qualitative inspection, 2 interviews | **plus** category agreement of 1D neighbours (arXiv categories are never seen by the methods) |

On the same sample, 20 nearest neighbours on the SOM axis share a paper's arXiv
category (chance 8%) in 39% of cases with tf-idf (earlier version, code removed),
52.4% with all-MiniLM-L6-v2 and 52.5% with bge-small-en-v1.5; in the full
embedding space 58.8% vs. 57.7%. On this topic-grouping measure the two
embedding models are equal. The site shows the SOM projection; UMAP (37.3%) is
still computed and evaluated.

### Spots and the magic wand (`web/regions.js`)

Regions are computed in the browser on the grid that is on screen. They are
drawn as ellipses fitted to their second moments (2 standard deviations, tilted
along the main axis, clipped to the image); the papers in a region are still
those in its exact pixel set.

*Spots* are places where a theme is markedly denser than the same theme in the
surrounding years: a burst, the birth of a field, or a field's heyday. For
three scales (σ rows, σ months; relative to the visible span), Gaussian-weighted
counts O are compared with the counts E expected from the theme's share in a 4×
wider time window; each cell gets the Poisson log-likelihood ratio
`O ln(O/E) − (O − E)`. Local maxima seed a flood fill (a magic wand on the excess
map) over the connected cells whose excess stays above *threshold* × the peak
excess (0.4). The strongest non-overlapping regions are kept. Time smoothing
treats the outside of the collection as empty instead of mirroring it, so fields
still emerging at the right edge count as excess.

*Magic wand*: the area under the pointer is selected live. Like in image
editors, it is the set of connected pixels whose brightness is within ±t of that
pixel, on a smoothed field (σ 1.5 rows × 2.5 months). Raw pixels differ by 0.1
or more, which makes a fixed t flip between a single pixel and a flood. The wand
chooses t itself, up to a maximum of 0.12:

1. It grows the selection by brightness difference (a priority flood), which
   gives the selection's size at every t.
2. It stops before a leak: a sudden multiplication into the large regime, or a
   size beyond 2% of the image.
3. Below that, it takes the most stable size, as in MSER (maximally stable
   extremal regions).

Pointing at a small structure selects that structure. A click keeps it.

Every area is *summarised* in plain language (`web/summary.js`): number of
papers, period and peak, fields (arXiv categories in words), how its share of
arXiv changed (or, for spots, the excess over its context), and its distinctive
topics; the papers most typical of those topics are listed.

The distinctive topics are the terms over-represented in its papers both
against its context (same rows, neighbouring years) and against the corpus
(weighted log-odds with an informative Dirichlet prior; Monroe et al. 2008),
using a per-paper index of its 12 most characteristic terms (`terms.bin`).

### Theme bands (`pipeline/themes.py`)

The vertical axis is split into K = 10 contiguous bands that minimise the
within-band sum of squared embedding distances (dynamic programming over 256 fine
rows; no band below 3% of papers). Each band is captioned at build time by
Qwen2.5-3B-Instruct on the CPU (about 1 min per band; `THEME_LLM` picks another model). The model sees only
evidence computed from the data:

- the band's c-TF-IDF terms
- its arXiv fields
- the years its share peaked
- the most typical title per fine row, for 2000–09, 2010–18 and 2019–26

It writes a title and one sentence. Malformed or non-English answers are
resampled, and if every attempt fails the band falls back to its terms. In the
site each band is joined to its label by a ribbon that spans the band's full
height at the image edge. Each label carries a
sparkline of the band's yearly share; hovering highlights the band and
summarises it, and a click lists its papers.

### Label placement (`web/placement.js`)

Boundary labelling: labels sit in gutters above and below the image and never
cover data. A leader runs straight out of the region's top or bottom edge and
bends to the label. Each region takes the gutter whose straight leader is cheaper
(crossing another region costs as much as half the image height of leader).
Labels are admitted by significance while their gutter has room and keep the
left-to-right order of their anchors, so leaders never cross.

## Collections

![Timepixel on the Old Bailey: 100k criminal trials, 1674–1913. Time runs left to right, meaning top to bottom; amber ellipses mark automatically found spots (transportation 1726–1748, confinement 1839–1863, hard labour after guilty pleas 1866–1909, …), the right column labels the theme bands.](docs/screenshot-oldbailey.png)

The pipeline runs on one collection at a time, chosen with `DATASET=<name>`
(default `arxiv`). Everything that differs between collections lives in
`pipeline/corpora.py`: the loader, the sampling, the category names, the
captioning prompt and the wording and links of the page.

| | arXiv (`arxiv`) | Old Bailey (`oldbailey`) |
|---|---|---|
| Source | [arXiv metadata snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot), `cs.*` primary category | [Old Bailey Online XML](https://doi.org/10.15131/shef.data.4775434) (University of Sheffield, CC BY-NC 4.0): 2,163 session papers, 197,693 trials |
| Document | title + abstract | one trial: the transcript without personal names, first 6,000 characters |
| Sample | 100k, ≥ 1,500 per year | 100k, ≥ 400 per year (all trials before ~1800) |
| Category (never seen by the methods) | primary arXiv category | offence subcategory (grand larceny, pocketpicking, coining, …) |
| Page | `dist/timepixel/index.html` | `dist/timepixel/oldbailey.html` |

On the Old Bailey, 20 nearest neighbours on the SOM axis share a trial's offence
subcategory (chance 9.8%) in 52.3% of cases, 57.0% in the full embedding space
and 37.9% with UMAP: the same picture as on arXiv. Besides the kind of crime, the
axis separates the *form of the record*, which changed over the centuries: brief
summaries (1680s–1730s), full transcripts of witness testimony, and short
guilty-plea entries sentenced to confinement or hard labour (after 1840). Spots
mark, for example, the years of transportation (1726–1748), coining with bad
florins and shillings (1860s–1900s) and period spellings such as *trowsers*.

Old Bailey Online's modern editorial notes ("[Transportation. See summary.]",
"[Pleaded guilty: See original trial image.]") are reduced to the outcome before
embedding, and personal names are removed from the text and hidden from the
captioning model.

## Layout

```
pipeline/          Python, run in order (./run_pipeline.sh); DATASET=<name> picks the collection
  corpora.py       per-collection settings: sampling, categories, caption prompt, page wording
  fetch.py         download the collection: fetch_arxiv.py (arXiv snapshot, keep cs.*),
                   fetch_oldbailey.py (Old Bailey XML, split into trials)
  sample.py        stratified sample (a minimum per year), text, month index
  tokens.py        lemmatised text (for label terms only)
  embed.py         sentence embeddings
  som.py           1D batch self-organising map
  project.py       {som, umap} -> position in [0, 1] per document
  terms.py         term counts and c-TF-IDF (shared helpers)
  themes.py        theme bands of the axis, captioned by a local LLM (Qwen2.5-3B-Instruct)
  evaluate.py      category agreement of 1D neighbours, NMI
  export.py        compact binary files for the website
web/               the page (index.html, app.js, regions.js, summary.js, placement.js, style.css)
  data/<dataset>/  its data, written by export.py
scripts/
  build_site.py    bundle everything into one file per collection in dist/timepixel/
```

## Run

```sh
pip install --user uv            # once
./run_pipeline.sh                      # arXiv; ~2 h on an 8-core laptop CPU: embedding, then theme captions
DATASET=oldbailey ./run_pipeline.sh    # Old Bailey; about as long
python3 scripts/build_site.py          # -> dist/timepixel/index.html, oldbailey.html (one file each)
```

Steps can be re-run individually, e.g. `DATASET=oldbailey ./run_pipeline.sh themes export`.

The repository includes the exported website data (`web/data/<dataset>/`), so the
site can be built and served without running the pipeline. The intermediates in
`data/<dataset>/` (downloads, embeddings, model cache; several GB) are not committed.
The Old Bailey data is CC BY-NC 4.0: its page credits the source, and derived
data may not be used commercially.

Each file in `dist/timepixel/` contains the code, the styles and the data (gzip +
base64, unpacked in the browser). Open it directly from disk, or upload it to any
static host or a sub-folder of a personal site. It makes no network requests
except the links in the cards (to arXiv or Old Bailey Online).

During development, serve `web/` with `python3 scripts/serve.py`
(http://localhost:8000/, or http://localhost:8000/?d=oldbailey). The page then
loads `web/data/<dataset>/` and picks up code
changes without a rebuild. Plain `python3 -m http.server` works too, but the
browser may keep old JavaScript after edits; reload with Ctrl+Shift+R.

## Data and licences

- arXiv metadata: [CC0](https://info.arxiv.org/help/api/tou.html) (the abstracts
  themselves keep their authors' licences; the site stores only titles and ids).
- Old Bailey: [The Proceedings of the Old Bailey, 1674–1913](https://www.oldbaileyonline.org/),
  XML data from the University of Sheffield,
  [doi:10.15131/shef.data.4775434](https://doi.org/10.15131/shef.data.4775434),
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The derived files
  in `web/data/oldbailey/` are under the same licence: credit the source, no
  commercial use.
- The method follows Knabben et al. (VMV 2021); the paper itself is not included.
