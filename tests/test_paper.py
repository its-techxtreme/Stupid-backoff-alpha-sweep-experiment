"""Tests that the manuscript's numbers still match the generated results.

Run from the repository root with:

    python -m unittest discover -v

The suite fails loudly if the token files, the sweep outputs, or the values
printed in paper.tex drift apart. It re-derives everything from the CSV files
and from the model code rather than trusting the manuscript.
"""

import csv
import os
import re
import sys
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from model import apply_vocab, context_mass, counts, perplexity, probability, vocabulary  # noqa: E402

# Commit 70e280d moved paper.tex (and pubinfo.tex) into paper/; this single
# constant keeps every test pointing at the final location.
PAPER_TEX = os.path.join(ROOT, "paper", "paper.tex")
PUBINFO_TEX = os.path.join(ROOT, "paper", "pubinfo.tex")

BOOKS = ("pride", "emma")
SIZES = (2000, 10000, 50000)
ALPHAS = (0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
DEV_AT, DEV_N, TEST_N = 50000, 2000, 2000

# Frozen token counts from the Phase 3 tokenizer: Unicode letters, leading
# apostrophe contractions kept, and double hyphens folded to an em dash.
TOKEN_COUNTS = {"pride": 144996, "emma": 194320}

# Vocabulary sizes printed in the manuscript.
PAPER_VOCAB = {
    ("pride", 2000): 201, ("pride", 10000): 734, ("pride", 50000): 2208,
    ("emma", 2000): 233, ("emma", 10000): 760, ("emma", 50000): 2068,
}

# Table 1 of the manuscript: chosen alpha, test pp at chosen, test pp at 0.4,
# test UNK rate, vocabulary size.
TABLE1 = {
    ("pride", 2000):  (0.6, 32.87, 33.18, 0.3075, 201),
    ("pride", 10000): (0.6, 71.84, 73.08, 0.1480, 734),
    ("pride", 50000): (0.6, 106.87, 107.51, 0.0545, 2208),
    ("emma", 2000):   (0.8, 31.94, 32.40, 0.3260, 233),
    ("emma", 10000):  (0.8, 68.62, 69.59, 0.1875, 760),
    ("emma", 50000):  (0.6, 122.95, 124.89, 0.0870, 2068),
}

# Table 2 of the manuscript: dev pp at chosen, dev pp at 0.4,
# test-minimizing alpha, test pp at that alpha.
TABLE2 = {
    ("pride", 2000):  (33.23, 33.58, 0.6, 32.87),
    ("pride", 10000): (75.18, 77.08, 0.6, 71.84),
    ("pride", 50000): (114.15, 114.93, 0.6, 106.87),
    ("emma", 2000):   (39.70, 41.86, 0.6, 31.81),
    ("emma", 10000):  (75.92, 78.05, 0.6, 68.26),
    ("emma", 50000):  (112.32, 112.98, 0.6, 122.95),
}


def read_tokens(book):
    with open(os.path.join(ROOT, "data", book + ".tokens"), encoding="utf-8") as f:
        return f.read().split()


def read_csv(name):
    with open(os.path.join(ROOT, "results", name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build(book, size):
    """Rebuild the counts and slices for one book and training size."""
    toks = read_tokens(book)
    train_raw = toks[:size]
    vocab = vocabulary(train_raw)
    mapped = apply_vocab(toks, vocab)
    train = mapped[:size]
    uni, followers, hist = counts(train)
    dev = [(mapped[i - 1], mapped[i]) for i in range(DEV_AT, DEV_AT + DEV_N)]
    test = [(mapped[i - 1], mapped[i])
            for i in range(DEV_AT + DEV_N, DEV_AT + DEV_N + TEST_N)]
    return vocab, uni, followers, hist, dev, test


def _parse_table_from_tex(label):
    """Parse the data rows of the table bearing \\label{<label>} from paper.tex.

    Returns a list of rows, each row a list of stripped cell strings (no
    trailing \\\\). Only rows between \\midrule and \\bottomrule are returned.
    """
    tex_path = PAPER_TEX
    with open(tex_path, encoding="utf-8") as f:
        tex = f.read()
    table_re = re.compile(r"\\begin\{table\}.*?\\end\{table\}", re.DOTALL)
    for match in table_re.finditer(tex):
        block = match.group(0)
        if "\\label{%s}" % label not in block:
            continue
        tab_match = re.search(
            r"\\begin\{tabular\}.*?\n(.*?)\\end\{tabular\}", block, re.DOTALL)
        if not tab_match:
            continue
        body = tab_match.group(1)
        rows = []
        in_data = False
        for line in body.splitlines():
            stripped = line.strip()
            if stripped.startswith("\\midrule"):
                in_data = True
                continue
            if stripped.startswith("\\bottomrule"):
                break
            if not in_data or not stripped:
                continue
            stripped = stripped.replace("\\\\", "").strip()
            cells = [c.strip() for c in stripped.split("&")]
            if len(cells) >= 2:
                rows.append(cells)
    return rows


def _csv_chosen_map():
    return {(r["book"], int(r["train_tokens"])): r for r in read_csv("chosen.csv")}


def _csv_sweep_map():
    sweep = read_csv("sweep.csv")
    result = {}
    for r in sweep:
        key = (r["book"], int(r["train_tokens"]))
        result.setdefault(key, []).append(r)
    return result


_BOOK_NAME_MAP = {"Pride and Prejudice": "pride", "Emma": "emma"}


def _tex_key(cells):
    """Convert a parsed paper.tex table row's first two cells to a (book, size) key."""
    book = cells[0]
    size = int(cells[1].replace(",", ""))
    return (_BOOK_NAME_MAP[book], size)


class TestSources(unittest.TestCase):
    """The token files are the corrected ones and the raw books are present."""

    def test_token_counts(self):
        for book, expected in TOKEN_COUNTS.items():
            with self.subTest(book=book):
                self.assertEqual(len(read_tokens(book)), expected)

    def test_raw_books_present_and_larger_than_tokens(self):
        for book in BOOKS:
            with self.subTest(book=book):
                raw = os.path.join(ROOT, "data", "raw", book + ".txt")
                self.assertTrue(os.path.exists(raw), raw)
                with open(raw, encoding="utf-8") as f:
                    self.assertGreater(len(f.read()), TOKEN_COUNTS[book])

    def test_sources_file_names_both_gutenberg_ids(self):
        with open(os.path.join(ROOT, "data", "SOURCES.txt"), encoding="utf-8") as f:
            text = f.read()
        self.assertIn("1342", text)   # Pride and Prejudice
        self.assertIn("158", text)    # Emma


class TestTokenizer(unittest.TestCase):
    """The Phase 3 tokenizer keeps accented words and dashes symmetric."""

    @classmethod
    def setUpClass(cls):
        cls.tokens = {book: read_tokens(book) for book in BOOKS}

    def test_no_double_hyphen_bigrams(self):
        for book, toks in self.tokens.items():
            with self.subTest(book=book):
                self.assertEqual(
                    sum(1 for a, b in zip(toks, toks[1:]) if a == "-" and b == "-"),
                    0)
                self.assertNotIn("--", toks)

    def test_accented_words_stay_whole(self):
        expected = {
            "pride": {"tête": 8, "éclat": 1, "manœuvre": 1},
            "emma": {"tête": 8, "naïveté": 4, "outrée": 1},
        }
        for book, words in expected.items():
            toks = self.tokens[book]
            with self.subTest(book=book):
                for word, count in words.items():
                    self.assertEqual(toks.count(word), count)
                # No accented letter is left as a one-character fragment.
                # "à" is a French preposition, not a fragment.
                fragments = {t for t in toks
                             if len(t) == 1 and t.isalpha() and ord(t) > 127}
                self.assertEqual(fragments, {"à"})

    def test_dash_token_is_shared(self):
        for book, toks in self.tokens.items():
            with self.subTest(book=book):
                self.assertGreater(toks.count("—"), 0)

    def test_leading_apostrophe_contractions_are_kept(self):
        for book in BOOKS:
            with self.subTest(book=book):
                self.assertIn("'tis", self.tokens[book])
        # An opening single quote stays a separate punctuation token, so it
        # is not glued to the first word of a quotation.
        self.assertGreater(self.tokens["emma"].count("‘"), 0)


class TestSweepOutputs(unittest.TestCase):
    """The checked-in CSVs are complete and internally consistent."""

    @classmethod
    def setUpClass(cls):
        cls.sweep = read_csv("sweep.csv")
        cls.chosen = read_csv("chosen.csv")

    def test_sweep_has_thirty_six_rows(self):
        self.assertEqual(len(self.sweep), len(BOOKS) * len(SIZES) * len(ALPHAS))

    def test_chosen_has_six_rows(self):
        self.assertEqual(len(self.chosen), len(BOOKS) * len(SIZES))

    def test_every_alpha_appears_once_per_cell(self):
        for book in BOOKS:
            for size in SIZES:
                with self.subTest(book=book, size=size):
                    got = sorted(float(r["alpha"]) for r in self.sweep
                                 if r["book"] == book and int(r["train_tokens"]) == size)
                    self.assertEqual(got, sorted(ALPHAS))

    def test_chosen_alpha_is_the_development_argmin(self):
        # The development slice picks the winner; ties go to the smaller alpha,
        # matching run.py.
        for row in self.chosen:
            book, size = row["book"], int(row["train_tokens"])
            with self.subTest(book=book, size=size):
                group = [r for r in self.sweep
                         if r["book"] == book and int(r["train_tokens"]) == size]
                winner = min(group, key=lambda r: (float(r["dev_pp"]), float(r["alpha"])))
                self.assertEqual(float(row["chosen_alpha"]), float(winner["alpha"]))

    def test_test_min_alpha_is_the_test_argmin(self):
        for book in BOOKS:
            for size in SIZES:
                with self.subTest(book=book, size=size):
                    group = [r for r in self.sweep
                             if r["book"] == book and int(r["train_tokens"]) == size]
                    winner = min(group, key=lambda r: float(r["test_pp"]))
                    expected = TABLE2[(book, size)][2]
                    self.assertEqual(float(winner["alpha"]), expected)

    def test_alpha_0_4_loses_every_development_cell(self):
        # The headline of the paper.
        for row in self.chosen:
            with self.subTest(book=row["book"], size=row["train_tokens"]):
                self.assertNotEqual(float(row["chosen_alpha"]), 0.4)

    def test_seen_history_fraction_is_one(self):
        for row in self.chosen:
            with self.subTest(book=row["book"], size=row["train_tokens"]):
                self.assertEqual(float(row["test_seen_hist"]), 1.0)


class TestManuscriptTables(unittest.TestCase):
    """Every printed table cell re-derives from the CSV files."""

    @classmethod
    def setUpClass(cls):
        cls.chosen = {(r["book"], int(r["train_tokens"])): r for r in read_csv("chosen.csv")}
        cls.sweep = read_csv("sweep.csv")

    def test_table1(self):
        for key, (alpha, chosen_pp, alpha_pp, unk, vocab) in TABLE1.items():
            with self.subTest(cell=key):
                row = self.chosen[key]
                self.assertEqual(float(row["chosen_alpha"]), alpha)
                self.assertEqual(round(float(row["chosen_test_pp"]), 2), chosen_pp)
                self.assertEqual(round(float(row["alpha_0_4_test_pp"]), 2), alpha_pp)
                self.assertEqual(round(float(row["test_unk"]), 4), unk)
                self.assertEqual(int(row["vocab"]), vocab)

    def test_table2(self):
        for key, (dev_chosen, dev_alpha, test_min_alpha, test_min_pp) in TABLE2.items():
            with self.subTest(cell=key):
                row = self.chosen[key]
                self.assertEqual(round(float(row["chosen_dev_pp"]), 2), dev_chosen)
                self.assertEqual(round(float(row["alpha_0_4_dev_pp"]), 2), dev_alpha)
                group = [r for r in self.sweep
                         if r["book"] == key[0] and int(r["train_tokens"]) == key[1]]
                winner = min(group, key=lambda r: float(r["test_pp"]))
                self.assertEqual(float(winner["alpha"]), test_min_alpha)
                self.assertEqual(round(float(winner["test_pp"]), 2), test_min_pp)

    def test_closest_call_is_emma_10000_at_unrounded_precision(self):
        # The manuscript reports 0.0222 from the unrounded values; Table 2
        # prints 75.92, and results/sweep.csv holds the runner-up 75.9434
        # (75.94).
        group = sorted((r for r in self.sweep
                        if r["book"] == "emma" and int(r["train_tokens"]) == 10000),
                       key=lambda r: float(r["dev_pp"]))
        best, second = group[0], group[1]
        self.assertEqual(float(best["alpha"]), 0.8)
        self.assertEqual(float(second["alpha"]), 0.6)
        gap = float(second["dev_pp"]) - float(best["dev_pp"])
        self.assertAlmostEqual(gap, 0.0222, places=4)
        self.assertEqual(round(float(best["dev_pp"]), 2), 75.92)
        self.assertEqual(round(float(second["dev_pp"]), 2), 75.94)

    def test_table1_from_paper_tex_matches_csv(self):
        # Table 1 (\label{tab:main}) printed in paper.tex must match the
        # values re-derived from results/chosen.csv. Parsing paper.tex
        # directly (not the hardcoded TABLE1 dict) is the source of truth.
        chosen = _csv_chosen_map()
        rows = _parse_table_from_tex("tab:main")
        self.assertEqual(len(rows), 6, "Table 1 in paper.tex must have 6 data rows")
        seen_keys = set()
        for cells in rows:
            key = _tex_key(cells)
            seen_keys.add(key)
            row = chosen[key]
            # cells: book, tokens, alpha chosen, test pp at chosen, test pp at 0.4, UNK rate, vocab
            self.assertAlmostEqual(float(cells[2]), float(row["chosen_alpha"]),
                                   places=4, msg="Table 1 alpha chosen mismatch for %s" % (key,))
            self.assertAlmostEqual(round(float(cells[3]), 2),
                                   round(float(row["chosen_test_pp"]), 2),
                                   msg="Table 1 test pp at chosen mismatch for %s" % (key,))
            self.assertAlmostEqual(round(float(cells[4]), 2),
                                   round(float(row["alpha_0_4_test_pp"]), 2),
                                   msg="Table 1 test pp at 0.4 mismatch for %s" % (key,))
            self.assertAlmostEqual(round(float(cells[5]), 4),
                                   round(float(row["test_unk"]), 4),
                                   msg="Table 1 UNK rate mismatch for %s" % (key,))
            self.assertEqual(int(cells[6]), int(row["vocab"]),
                             msg="Table 1 vocab mismatch for %s" % (key,))
        self.assertEqual(seen_keys, set(chosen.keys()))

    def test_table2_from_paper_tex_matches_csv(self):
        # Table 2 (\label{tab:sweep}) printed in paper.tex must match the
        # values re-derived from results/sweep.csv and results/chosen.csv.
        chosen = _csv_chosen_map()
        sweep = _csv_sweep_map()
        rows = _parse_table_from_tex("tab:sweep")
        self.assertEqual(len(rows), 6, "Table 2 in paper.tex must have 6 data rows")
        seen_keys = set()
        for cells in rows:
            key = _tex_key(cells)
            seen_keys.add(key)
            row = chosen[key]
            # cells: book, tokens, dev pp at chosen, dev pp at 0.4, test-min alpha, test pp at test min
            self.assertAlmostEqual(round(float(cells[2]), 2),
                                   round(float(row["chosen_dev_pp"]), 2),
                                   msg="Table 2 dev pp at chosen mismatch for %s" % (key,))
            self.assertAlmostEqual(round(float(cells[3]), 2),
                                   round(float(row["alpha_0_4_dev_pp"]), 2),
                                   msg="Table 2 dev pp at 0.4 mismatch for %s" % (key,))
            group = sweep[key]
            test_winner = min(group, key=lambda r: float(r["test_pp"]))
            self.assertAlmostEqual(float(cells[4]), float(test_winner["alpha"]),
                                   places=4, msg="Table 2 test-min alpha mismatch for %s" % (key,))
            self.assertAlmostEqual(round(float(cells[5]), 2),
                                   round(float(test_winner["test_pp"]), 2),
                                   msg="Table 2 test pp at test min mismatch for %s" % (key,))
        self.assertEqual(seen_keys, set(chosen.keys()))


class TestSupport(unittest.TestCase):
    """UNK support, target support, and the condition alpha actually needs."""

    def test_training_unk_has_positive_count(self):
        # vocabulary() adds UNK unconditionally, so this is measured, not
        # deduced from the cutoff of 2.
        for book in BOOKS:
            for size in SIZES:
                with self.subTest(book=book, size=size):
                    _, uni, _, _, _, _ = build(book, size)
                    self.assertGreater(uni.get("UNK", 0), 0)

    def test_every_target_has_positive_unigram_count(self):
        for book in BOOKS:
            for size in SIZES:
                vocab, uni, _, _, dev, test = build(book, size)
                for name, pairs in (("dev", dev), ("test", test)):
                    with self.subTest(book=book, size=size, slice=name):
                        missing = sorted({w for _, w in pairs if uni.get(w, 0) <= 0})
                        self.assertEqual(missing, [])

    def test_every_scored_history_has_positive_context_count(self):
        for book in BOOKS:
            for size in SIZES:
                _, _, _, hist, dev, test = build(book, size)
                for name, pairs in (("dev", dev), ("test", test)):
                    with self.subTest(book=book, size=size, slice=name):
                        missing = sorted({h for h, _ in pairs if hist.get(h, 0) <= 0})
                        self.assertEqual(missing, [])

    def test_leftover_unigram_mass_is_positive(self):
        # r(h) > 0 is what lets alpha move the normalizer; positive context
        # count alone does not imply it. The smallest value measured across
        # the six runs is 468 token counts (Emma at 2,000).
        smallest = None
        for book in BOOKS:
            for size in SIZES:
                _, uni, followers, _, dev, test = build(book, size)
                n_tokens = sum(uni.values())
                for pairs in (dev, test):
                    for h in {h for h, _ in pairs}:
                        m_h = sum(uni[w] for w in followers.get(h, {})) / n_tokens
                        leftover = (1.0 - m_h) * n_tokens
                        self.assertGreater(leftover, 0.0, (book, size, h))
                        if smallest is None or leftover < smallest:
                            smallest = leftover
        self.assertEqual(round(smallest), 468)

    def test_vocabulary_sizes_match_the_manuscript(self):
        for key, expected in PAPER_VOCAB.items():
            with self.subTest(cell=key):
                vocab, _, _, _, _, _ = build(*key)
                self.assertEqual(len(vocab), expected)


class TestProbabilities(unittest.TestCase):
    """Normalized probabilities sum to one over the full vocabulary."""

    def test_context_sums_to_one(self):
        for book in BOOKS:
            for size in SIZES:
                vocab, uni, followers, hist, dev, test = build(book, size)
                n_tokens = sum(uni.values())
                histories = sorted({h for h, _ in dev + test})[:20]
                for h in histories:
                    for alpha in (0.1, 0.4, 0.8, 1.0):
                        with self.subTest(book=book, size=size, h=h, alpha=alpha):
                            total = sum(
                                probability(w, h, uni, followers, hist, n_tokens, alpha)
                                for w in vocab)
                            self.assertAlmostEqual(total, 1.0, places=9)

    def test_alpha_moves_seen_and_unseen_in_opposite_directions(self):
        # Equation (7) in the manuscript: the seen branch falls with alpha and
        # the unseen branch rises with it.
        book, size = "pride", 2000
        vocab, uni, followers, hist, _, _ = build(book, size)
        n_tokens = sum(uni.values())
        h = "truth"
        self.assertGreater(hist[h], 0)
        seen_w = next(iter(followers[h]))
        unseen_w = next(w for w in sorted(vocab)
                        if w not in followers[h] and uni[w] > 0)
        lo, hi = probability(seen_w, h, uni, followers, hist, n_tokens, 0.1), \
                 probability(seen_w, h, uni, followers, hist, n_tokens, 1.0)
        self.assertGreater(lo, hi)          # seen falls as alpha rises
        uo, uh = probability(unseen_w, h, uni, followers, hist, n_tokens, 0.1), \
                 probability(unseen_w, h, uni, followers, hist, n_tokens, 1.0)
        self.assertLess(uo, uh)             # unseen rises as alpha rises

    def test_unseen_history_drops_alpha(self):
        # Lemma 2: with no context count the unigram is the whole prediction.
        book, size = "pride", 2000
        vocab, uni, followers, hist, _, _ = build(book, size)
        n_tokens = sum(uni.values())
        for w in sorted(vocab)[:50]:
            for alpha in (0.1, 1.0):
                with self.subTest(w=w, alpha=alpha):
                    p = probability(w, "zzz-not-a-history", uni, followers, hist,
                                    n_tokens, alpha)
                    self.assertAlmostEqual(p, uni[w] / n_tokens, places=12)

    def test_alpha_must_be_positive(self):
        # Lemma 2.2 requires alpha > 0; alpha <= 0 would make z(h) zero and
        # trigger a division by zero in probability()/perplexity().
        book, size = "pride", 2000
        vocab, uni, followers, hist, _, _ = build(book, size)
        n_tokens = sum(uni.values())
        h = "truth"
        w = next(iter(followers[h]))
        pairs = [(h, w)]
        for alpha in (0.0, -0.4):
            with self.subTest(alpha=alpha):
                with self.assertRaises(ValueError):
                    context_mass(h, uni, followers, hist, n_tokens, alpha)
                with self.assertRaises(ValueError):
                    probability(w, h, uni, followers, hist, n_tokens, alpha)
                with self.assertRaises(ValueError):
                    perplexity(pairs, uni, followers, hist, n_tokens, alpha)

    def test_perplexity_zero_probability_first_position(self):
        # A word never seen in training scores raw 0, so p == 0 and perplexity()
        # short-circuits to float("inf") -- but seen_hist must still reflect
        # the full slice, not a partial prefix count.
        book, size = "pride", 2000
        vocab, uni, followers, hist, _, _ = build(book, size)
        n_tokens = sum(uni.values())
        h = "truth"
        self.assertGreater(hist[h], 0)
        pairs = [(h, "__never_seen_in_training__")]  # uni count 0 -> raw 0 -> p 0
        pp, seen = perplexity(pairs, uni, followers, hist, n_tokens, 0.4)
        self.assertEqual(pp, float("inf"))
        self.assertEqual(seen, 1.0)  # full-slice fraction: 1 of 1 history seen

    def test_context_mass_and_perplexity_reject_nonpositive_n_tokens(self):
        # n_tokens must be positive in both entry points.
        book, size = "pride", 2000
        vocab, uni, followers, hist, _, _ = build(book, size)
        n_tokens = sum(uni.values())
        h = "truth"
        w = next(iter(followers[h]))
        pairs = [(h, w)]
        for n_tokens in (0, -5):
            with self.subTest(n_tokens=n_tokens):
                with self.assertRaises(ValueError):
                    context_mass(h, uni, followers, hist, n_tokens, 0.4)
                with self.assertRaises(ValueError):
                    perplexity(pairs, uni, followers, hist, n_tokens, 0.4)


class TestWorkedExample(unittest.TestCase):
    """The 'truth' row the manuscript prints as hand-checkable."""

    def test_truth_row(self):
        toks = read_tokens("pride")
        train = toks[:2000]
        vocab = vocabulary(train)
        mapped = apply_vocab(train, vocab)
        uni, followers, hist = counts(mapped)
        n_tokens = len(mapped)

        self.assertEqual(hist["truth"], 2)
        z, seen = context_mass("truth", uni, followers, hist, n_tokens, 0.4)
        self.assertEqual(sorted(seen), ["UNK", "is"])
        for w, raw in seen.items():
            self.assertAlmostEqual(raw, 0.5, places=9)
        self.assertEqual(round(z, 4), 1.3370)
        for w in seen:
            p = probability(w, "truth", uni, followers, hist, n_tokens, 0.4)
            self.assertEqual(round(p, 4), 0.3740)

        raw_bang = 0.4 * (uni["!"] / n_tokens)
        self.assertEqual(round(raw_bang, 4), 0.0014)
        p_bang = probability("!", "truth", uni, followers, hist, n_tokens, 0.4)
        self.assertAlmostEqual(p_bang, 0.001047, places=6)


class TestBoundaries(unittest.TestCase):
    """The history of the first scored token is the token just before it."""

    def test_first_dev_history_is_the_token_before_the_slice(self):
        for book in BOOKS:
            toks = read_tokens(book)
            for size in SIZES:
                with self.subTest(book=book, size=size):
                    vocab, _, _, _, dev, _ = build(book, size)
                    expected = apply_vocab([toks[DEV_AT - 1]], vocab)[0]
                    self.assertEqual(dev[0][0], expected)
                    self.assertEqual(dev[0][1], apply_vocab([toks[DEV_AT]], vocab)[0])

    def test_slices_are_contiguous_and_in_order(self):
        # max(SIZES) == DEV_AT guarantees the three slices do not overlap and
        # are contiguous: training [0, max(SIZES)), dev [DEV_AT, ...),
        # test [DEV_AT + DEV_N, ...).
        self.assertEqual(max(SIZES), DEV_AT)
        for book in BOOKS:
            toks = read_tokens(book)
            with self.subTest(book=book):
                self.assertEqual(read_tokens(book)[DEV_AT:DEV_AT + DEV_N],
                                 toks[DEV_AT:DEV_AT + DEV_N])
                self.assertEqual(len(toks), TOKEN_COUNTS[book])
                self.assertGreaterEqual(len(toks), DEV_AT + DEV_N + TEST_N)
                # Every (book, size) build returns full-length dev/test slices
                # whose first test history is the last dev token.
                for size in SIZES:
                    _, _, _, _, dev, test = build(book, size)
                    self.assertEqual(len(dev), DEV_N)
                    self.assertEqual(len(test), TEST_N)
                    self.assertEqual(test[0][0], dev[-1][1])


class TestFigure(unittest.TestCase):
    """The figure exists and is generated from sweep.csv."""

    def test_figure_exists(self):
        path = os.path.join(ROOT, "results", "fig1_perplexity.png")
        self.assertTrue(os.path.exists(path), path)
        self.assertGreater(os.path.getsize(path), 10000)

    def test_figure_script_reads_sweep_csv(self):
        with open(os.path.join(ROOT, "src", "make_fig1.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertIn("sweep.csv", src)

    def test_run_py_writes_all_three_outputs(self):
        with open(os.path.join(ROOT, "src", "run.py"), encoding="utf-8") as f:
            src = f.read()
        for name in ("sweep.csv", "chosen.csv"):
            with self.subTest(output=name):
                self.assertIn(name, src)
        # The figure filename lives in make_fig1.py; run.py must call it.
        self.assertIn("make_figure()", src)
        self.assertIn("from make_fig1 import", src)


class TestManuscriptSource(unittest.TestCase):
    """paper.tex states the numbers the CSVs actually contain."""

    @classmethod
    def setUpClass(cls):
        with open(PAPER_TEX, encoding="utf-8") as f:
            cls.tex = f.read()

    def test_headline_claim_present(self):
        self.assertIn("0.4 wins no cell", self.tex)

    def test_no_template_placeholder_in_source(self):
        # The class default must be overridden by pubinfo.tex, not by text
        # in the manuscript.
        for bad in ("2112", "Issue $\\pi$"):
            with self.subTest(bad=bad):
                self.assertNotIn(bad, self.tex)

    def test_pubinfo_overrides_the_class_default(self):
        path = PUBINFO_TEX
        self.assertTrue(os.path.exists(path), path)
        with open(path, encoding="utf-8") as f:
            src = f.read()
        # Strip comments: the file documents the placeholders it replaces.
        code = "\n".join(line for line in src.splitlines()
                         if not line.lstrip().startswith("%"))
        for macro in ("\\@vol", "\\@iss", "\\@yr"):
            with self.subTest(macro=macro):
                self.assertIn(macro, code)
        self.assertNotIn("2112", code)
        self.assertNotIn("\\infty", code)

    def test_bibliography_labels_have_no_space_before_the_year(self):
        # A space there makes natbib print "(Brants et al. , 2007)".
        import re
        labels = re.findall(r"\\bibitem\[([^\]]*)\]", self.tex)
        self.assertGreaterEqual(len(labels), 5)
        for label in labels:
            with self.subTest(label=label):
                self.assertNotRegex(label, r"\s\(\d{4}\)")

    def test_no_unresolved_placeholder_comments(self):
        for bad in ("test_phase6_latex", "paper.md is the Word path"):
            with self.subTest(bad=bad):
                self.assertNotIn(bad, self.tex)


if __name__ == "__main__":
    unittest.main()
