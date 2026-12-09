# Turn the two novels into a list of tokens.
# A token is a word, or one punctuation mark on its own.
# Chapter headings and illustration captions are not story text, so they
# are removed before tokenizing.
#
# Gutenberg writes apostrophes as a curly right single quote (’), which is
# normalized to a straight apostrophe so that a contraction like "don't"
# stays a single token, and a leading contraction like "'tis" stays one
# token too. A curly left single quote (‘) opens quoted speech and is left
# as its own punctuation token, so an opening quote is not glued to the
# first word of the quotation.
#
# A double hyphen (--) is a dash in the Pride and Prejudice source, while
# Emma already uses an em dash (—). Both are folded to a single em-dash
# token before tokenizing, so dash bigrams are the same in the two books.
#
# Words use Unicode letters rather than [a-z], so an accented word such as
# "tête-à-tête" or "naïveté" does not split at the accent.

import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data"

# The Gutenberg file keeps the license, then a contents list and the
# illustrations. Counting should start at the first sentence of the novel.
BOOKS = {
    "pride": (
        "https://www.gutenberg.org/cache/epub/1342/pg1342.txt",
        "It is a truth universally acknowledged",
    ),
    "emma": (
        "https://www.gutenberg.org/cache/epub/158/pg158.txt",
        "Emma Woodhouse, handsome, clever, and rich",
    ),
}

# a word may keep an apostrophe (don't, Bingley's), and a leading
# apostrophe may start a contraction ('tis). a number stays whole.
# anything else that isn't a space becomes its own token.
TOKEN = re.compile(r"'[^\W\d_]+|[^\W\d_]+(?:'[^\W\d_]+)*|[0-9]+|[^\w\s]", re.UNICODE)

# two or more hyphens in a row stand for a dash in the Gutenberg text
DASH = re.compile(r"-{2,}")

# a chapter heading sits alone on its line: "CHAPTER II." or " Chapter I"
HEADING = re.compile(r"^\s*chapter\s+[ivxlc0-9]+\.?\s*$", re.I)

# an illustration caption is bracketed and may span several lines; some
# markers are bare, with no caption at all. A caption may close with two
# brackets, when it holds an inner bracketed copyright line, so the
# second closing bracket has to be eaten here as well.
ILLUSTRATION = re.compile(r"\[illustration:.*?\]\]?|\[illustration\]", re.I | re.S)

# editorial notes in square brackets, such as a letter heading. The
# novels' own prose does not use brackets.
EDITORIAL = re.compile(r"\[[^\[\]]{0,120}\]")

# NOTE (AUD-05): the token files are frozen at the first 54,000 tokens of
# each novel (dev slice 50,001-52,000, test slice 52,001-54,000). Matter that
# appears strictly after token 54,000 -- the "VOLUME II" (Emma token 58,848)
# and "VOLUME III" (124,028) headings, "FINIS" (194,319) in emma.tokens, and
# the printer's colophon at the end of pride.tokens -- is therefore NOT part of
# data/*.tokens and must NOT be stripped from them. If prepare.py is ever
# extended to tokenize beyond the first 54,000 tokens, those paratext markers
# (VOLUME headings, FINIS, and the end colophon) must be stripped here in
# clean() so TOKEN_COUNTS (144,996 / 194,320) and results/sweep.csv /
# results/chosen.csv do not change by a single byte.


def novel_body(text, first_line):
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start < 0 or end < 0:
        raise SystemExit("could not find the gutenberg start and end marks")
    body = text[start:end]
    at = body.find(first_line)
    if at < 0:
        raise SystemExit("could not find the first sentence: " + first_line)
    return body[at:]


def clean(body):
    body = ILLUSTRATION.sub(" ", body)
    body = EDITORIAL.sub(" ", body)
    lines = [l for l in body.splitlines() if not HEADING.match(l)]
    return "\n".join(lines)


def tokenize(text, first_line):
    body = clean(novel_body(text, first_line)).replace("_", "")
    body = DASH.sub("\u2014", body)
    body = body.replace("\u2019", "'")
    return [t.lower() for t in TOKEN.findall(body)]


def fetch(name):
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / (name + ".txt")
    if not path.exists():
        print("downloading", name)
        urllib.request.urlretrieve(BOOKS[name][0], path)
    text = path.read_text(encoding="utf-8-sig")
    toks = tokenize(text, BOOKS[name][1])
    (OUT / (name + ".tokens")).write_text("\n".join(toks) + "\n", encoding="utf-8")
    print(name, len(toks), "tokens. first ones:", " ".join(toks[:12]))
    return toks


if __name__ == "__main__":
    for name in BOOKS:
        fetch(name)
