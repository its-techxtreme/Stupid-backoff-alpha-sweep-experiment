# Stupid Backoff at small sizes

Does alpha 0.4 still give the lowest held-out perplexity for a bigram Stupid Backoff model when the training text is only a few thousand tokens?

The books are *Pride and Prejudice* and *Emma* from Project Gutenberg. Words are runs of Unicode letters, so accented words stay whole; double hyphens are folded to an em dash so both books contribute the same dash token; apostrophes inside words and leading contractions stay attached, while an opening single quote is its own punctuation token. A word seen once in a training prefix becomes UNK. Alpha is chosen on tokens 50,001 to 52,000 and scored on the test slice, tokens 52,001 to 54,000, which takes no part in that choice. The sweep tests alpha 0.1, 0.2, 0.4, 0.6, 0.8, and 1.0 at training prefixes of the first 2,000, 10,000, or 50,000 tokens, for 36 runs in all.

## Layout

```text
paper/        LaTeX manuscript and the built PDF
  paper.tex   the submission source
  paper.pdf   the manuscript PDF, built from paper/paper.tex
  references.bib   the five bibliography entries in BibTeX form
  rhumj_new.cls    the journal class file
  pubinfo.tex      masthead overrides (volume/issue/year)
src/        experiment scripts and the figure script
data/       raw books, tokenized books, and source URLs
results/    frozen sweep, development choices, and figures
tests/      checks that the manuscript still matches the results
journal.md  lab notes written from the sweep
```

## Reproduce

From the project root, with Python 3:

```text
python src/prepare.py
python src/check_row.py
python src/run.py
python -m unittest discover
```

`prepare.py` downloads the Gutenberg texts only if `data/raw/` is empty, then writes the token files. `check_row.py` must print `toy row ok` and `real row ok` before the sweep is worth reading. `run.py` writes `results/sweep.csv` and `results/chosen.csv` using only the Python standard library; figure generation via `src/make_fig1.py` requires `matplotlib` (install with `pip install -r requirements.txt`). `python src/run.py` still writes both CSVs even without `matplotlib` installed — the figure step is skipped and reported. `python -m unittest discover` re-derives every table cell from the two CSV files and fails if a token file, a result, or a printed number drifts.

To rebuild the manuscript PDF, run `cd paper && pdflatex paper.tex` three times from the project root. The `rhumj_new.cls` class file (inside `paper/`) requires these LaTeX packages: `natbib`, `booktabs`, `float`, `cleveref`, `hyperref`, `amsmath`, `amssymb`, `amsthm`, `geometry`, `aliascnt`.

The numbers behind the paper are frozen in `results/sweep.csv` and `results/chosen.csv`. `results/fig1_perplexity.png` plots test perplexity for each book and training size in its own panel, with the published alpha marked by a dashed line and the development choice marked by an open circle. `journal.md` records the observations made while running the sweep. The manuscript itself is `paper/paper.pdf`, built from `paper/paper.tex`.
