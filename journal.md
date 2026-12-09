# Lab notes

## 18–24 August 2026

We started by looking for papers on how a language model handles a word pair it has never seen. The one we kept coming back to was Brants, Popat, Xu, Och, and Dean (2007). They score a seen pair by its relative frequency, with no discount. An unseen pair gets a constant, alpha, times the score of the shorter history. They set alpha to 0.4. A footnote says that value came from earlier experiments. They do not derive it, and they do not say it is the best constant at every training size.

Their learning curve starts at about 13 million tokens and goes up to web scale. They could not report perplexity for Stupid Backoff, because the score is not a probability. They used 5-gram coverage instead, and even at 13 million tokens most test 5-grams were unseen. On the news text, Stupid Backoff with alpha 0.4 sat a little behind Kneser-Ney, and at the large end that gap was small.

We wrote down two things we did not want to lose. First, 0.4 is a fixed choice, not a law. Second, their plot never shows what happens when the training text is only a few thousand words.

## 25–28 August 2026

Chen and Goodman (1996) was the next paper. They compare smoothing methods and the winner changes when the training set gets smaller, and it changes again when the model goes from bigram to trigram. A gap of about 0.014 bits is about a 1 percent change in perplexity, which gave us a scale for later. They also say a parameter picked at the wrong training size can wipe out the gain, so if we sweep alpha we have to pick it on development data at that same size.

Brants points to their 1998 technical report for the backoff scheme itself. We read that part as the general picture, then went back to the 2007 formula, which is simpler. A seen bigram keeps its relative frequency. An unseen one is alpha times the unigram. There is no fall-through to a uniform 1 over the vocabulary. A word with count 0 would score 0, which is why rare words have to be mapped to one UNK token.

## 29–31 August 2026

Chelba et al. (2014) is where perplexity becomes legal for this score. For the numbers in their Table 1 they divide each context's scores by the sum of S over the whole vocabulary. After that division, alpha is still in the formula. A seen next word keeps its raw pair ratio. An unseen next word is alpha times its unigram. If the history word itself was never seen, every next word backs off, alpha is a common factor, and it cancels. So alpha can only move the perplexity on test words whose previous word was seen.

Their table is a 5-gram on about 0.8 billion words. The 0.4 in that row is training time in hours, not the backoff constant. They do not say which alpha they used. We are not going to invent one. Their smallest suggested subset is still about 10 million words, so a result on our books does not transfer to that benchmark.

By the end of August we had the question. Is 0.4 still the best Stupid Backoff constant, by held-out perplexity, when the training text is 2,000, 10,000, or 50,000 tokens? We will sweep 0.1, 0.2, 0.4, 0.6, and 0.8, pick the value on a development slice, and score a frozen test slice. The 0.4 row stays in the table even if another value wins. We will stay with a bigram, so there is one backoff step. A 5-gram on a few thousand tokens would be almost pure backoff, which is what Brants's coverage number already suggested.

## 1–2 September 2026

We picked two novels, both long enough for a 50,000-token prefix plus two slices after it, and different enough that one book is not the whole story. Pride and Prejudice is Gutenberg 1342. Emma is Gutenberg 158. Emma is the replication, not a second question.

The split has to stay in order. We will not shuffle sentences, and we will not tune alpha on the test slice. Development and test should be smaller than the training prefix. That fails for the 2,000-token run if we put both slices after the 50,000-token mark, and we decided to live with that and say so. Using the same later chapters for every size means a small model is scored on text it has not seen. Chen and Goodman had development sets around 50,000 words and called that unrealistic for a small training set. Ours are 2,000 tokens, which is still large next to a 2,000-token training prefix.

## 3–8 September 2026

We started the counts at the first sentence of each novel. The Gutenberg license and the contents list are cut. Counting begins at "It is a truth universally acknowledged" and at "Emma Woodhouse, handsome, clever, and rich". Words are lowercased. An apostrophe inside a word stays, so "don't" is one token. Commas, periods, and quotation marks are their own tokens. A run of 50,000 tokens is not 50,000 dictionary words.

The three training sets are the first 2,000 tokens, the first 10,000, and the first 50,000. Development is the next 2,000 tokens after that first 50,000, and test is the 2,000 after development. From the first token of the novel, those are tokens 50,001–52,000 and 52,001–54,000.

A word needs count at least 2 in that training prefix, or it becomes UNK. Brants used a cutoff of 2 on the smaller sets. We rebuild the vocabulary on each prefix. Brants et al. warn that perplexities are not comparable across vocabularies, because a fixed cutoff grows the vocabulary as the data grows and that alone raises perplexity. We will have to remember that when the 50,000-token perplexity comes out higher.

The token files were in place by 8 September.

## 9–16 September 2026

We did not score the novels until a six-word sentence matched a hand calculation.

The sentence is a b a b a b, and alpha is 0.4. The only word that follows a is b. P(b|a) = 0.8333 and P(a|a) = 0.1667. They add to 1. The raw ratio for b is 1, because b followed a every time. a never followed a, so its raw score is 0.4 times 3/6 = 0.2. The normalizer is 1.2.

If the history itself was never seen, alpha sits on every next word and cancels. P(b|z) came out 0.5, which is just the unigram.

Then we tried a real history. On the first 2,000 tokens of Pride and Prejudice, "truth" occurs twice. Once the next token is "is". Once it is UNK. Each has raw score 0.5. An exclamation mark never follows "truth" there. Its raw score is 0.0014, and after we divide by z = 1.3394 its probability is about 0.00105.

> Correction, 8 December 2026: those two values come from the tokens as they stood then. With the corrected tokenizer the same row gives z = 1.3374 and P = 0.3739. The raw scores do not change.

`check_row.py` has to print `toy row ok` before the sweep is worth reading. That check was holding by 16 September, and the bigram scorer was the same code we were about to run on the books.

## 17–22 September 2026

We ran the grid on both books. Alpha is chosen on the development slice at that training size. The test slice is scored after the choice and does not change it. Each book is one contiguous prefix, so we do not have ten random splits and we are not going to pretend a single split is a significance test.

The full grid is in results/sweep.csv. The choice is in results/chosen.csv. The figure is results/fig1_perplexity.png, where the dashed line is 0.4. The runs finished on 18 September. We spent the next few days checking that the 0.4 row was still in every cell and that the UNK rate sat next to the perplexity.

| Book | Training tokens | Chosen on dev | Chosen test pp | 0.4 test pp | Test UNK rate | Vocab |
| --- | --- | --- | --- | --- | --- | --- |
| Pride and Prejudice | 2,000 | 0.6 | 34.19 | 34.60 | 0.307 | 212 |
| Pride and Prejudice | 10,000 | 0.6 | 73.59 | 75.31 | 0.153 | 732 |
| Pride and Prejudice | 50,000 | 0.6 | 109.80 | 110.47 | 0.055 | 2182 |
| Emma | 2,000 | 0.8 | 34.16 | 34.83 | 0.321 | 233 |
| Emma | 10,000 | 0.6 | 72.18 | 73.79 | 0.181 | 749 |
| Emma | 50,000 | 0.4 | 126.02 | 126.02 | 0.080 | 2029 |

> Correction, 8 December 2026: this grid came from a tokenizer that still counted chapter headings and illustration captions and tore contractions apart at curly apostrophes. We fixed the tokenizer and reran the sweep, so this table and every claim drawn from it, including the next entry, are superseded by the December entry at the end.

0.1 is the worst alpha in every row. The curve bottoms near 0.6. The gap above 0.4 is small.

0.4 wins the development slice in one cell: Emma at 50,000 tokens. There its development perplexity is 99.48 and 0.6 is 99.69. On the test slice of that same cell, 0.6 is a bit lower, 124.12 against 126.02. We still keep 0.4. The rule was to pick on development.

On Emma at 2,000 tokens the development slice picks 0.8. The test slice likes 0.6 by a hair, 34.09 against 34.16. Same rule. The choice stays 0.8.

On Pride and Prejudice at 2,000 tokens the test perplexities are 34.60 for 0.4 and 34.19 for 0.6, about 1 percent. That is the Chen and Goodman scale. Several of our gaps sit around it. 0.4 does not fall apart.

Every test history was seen, in all six runs. Some of those histories are rare words mapped to UNK. UNK occurs in training, so the history count is positive and alpha does not cancel on these slices. It would cancel only for a history token that, even after the UNK mapping, had never been followed by anything. We recorded that fraction as 1.0 so a flat curve would have an explanation. The curves are not flat.

Perplexity goes up as the prefix gets longer because the vocabulary goes from about 200 types to about 2,000. That is the warning from Brants et al. The 50,000-token model is not "worse" just because its perplexity is higher.

The test slice of Emma at 50,000 tokens is harder than its development slice, about 126 against about 99 at the chosen alpha. Pride and Prejudice moves less, about 110 against about 102. The next 2,000 tokens are a different stretch of the book. We do not have a better account of that yet.

## 23 September 2026

We wrote these notes from the csv. The claim we are willing to make is narrow. For these two novels and this bigram setup, 0.4 is not the development winner at 2,000 or 10,000 tokens. At 50,000 tokens it wins on Emma and loses on Pride and Prejudice. Brants et al. used 5-grams from 13 million tokens up, and they scored BLEU. Our numbers do not speak to that setting, and they do not say anything about Kneser-Ney.

## 5–19 November 2026

We put the experiment where other people can read it. The scripts moved into src/ and the sweep went in with its figure and the notes on 5 November. The draft plot came out of the public tree on 12 November. On 19 November the figure was settled: run.py writes only the journal figure, and make_fig1.py can rebuild that figure from the two csv files on its own.

## 23 November 2026

The manuscript went into the repository. It teaches the scoring rule before it uses it, proves the two identities, checks one real history by hand, and reports the sweep in two tables that keep the development choice apart from the test minimum. Before it went in we checked every printed number against the csv files: both tables, the vocabulary sizes, the UNK rates, the gap in percent and in bits, and the worked row. The PDF carries both authors in its metadata.

## 5 December 2026

The faculty review of the draft produced three changes. We cut a citation to an earlier lab paper that was not doing any work in the text. We state alpha = 0.4 in the worked example that runs through the word "truth". We dropped the sentence about an unseen history z, because the sweep never scores one. The revised manuscript was committed and pushed with both authors still in the PDF metadata.

## 8 December 2026

In the days after the faculty revision we went back through the preprocessing with the raw books open, and prepare.py had four problems. Curly apostrophes were never normalized, so the 757 in the Pride body and the 1,226 in Emma tore contractions apart: "don't" arrived as three tokens. Chapter headings were counted as story text, 60 lines in Pride and 54 in Emma. So were the 155 illustration captions and bare illustration markers in Pride and the one bracketed editorial note in Emma. Only the license block and the contents list were being cut.

We corrected all four steps in prepare.py. Apostrophes are normalized to straight ones before tokenizing, heading lines are dropped, illustration spans are dropped including captions that close with two brackets, and bracketed editorial notes are dropped. The raw books are not touched. The token files held 148,374 and 196,428 tokens before the correction and hold 145,514 and 194,353 now. A test pass went through both files: no curly mark, bracket, or heading structure survives, contractions are whole, both books still start at their first sentence, and both are long enough for the 54,000-token split.

The real row of the hand check moved with the tokens. "truth" still appears twice before a next word, "is" and UNK, each with raw score 0.5, and the unseen exclamation mark still scores 0.0014, but the normalizer is now z = 1.3374 and P(is | truth) = P(UNK | truth) = 0.3739 instead of 1.3394 and 0.3733. The toy row did not change and still prints `toy row ok`.

The grid was rerun end to end, and the headline changed with it. 0.4 wins none of the six development cells. The winner is 0.6 in Pride and Prejudice at all three sizes and in Emma at 50,000 tokens, and 0.8 in Emma at 2,000 and 10,000 tokens, where it beats 0.6 by 0.014 development perplexity at 10,000. 0.6 still holds the lowest test perplexity in all six cells, 0.1 is still the worst value in every cell, and every test history is still seen, so alpha still moves every test probability. The winner's test perplexity sits 0.7 to 2.0 percent below 0.4's, which is 0.010 to 0.029 bits on the Chen and Goodman scale.

| Book | Training tokens | Chosen on dev | Chosen test pp | 0.4 test pp | Test UNK rate | Vocab |
| --- | --- | --- | --- | --- | --- | --- |
| Pride and Prejudice | 2,000 | 0.6 | 32.80 | 33.11 | 0.3135 | 200 |
| Pride and Prejudice | 10,000 | 0.6 | 72.00 | 73.44 | 0.1500 | 729 |
| Pride and Prejudice | 50,000 | 0.6 | 108.91 | 109.66 | 0.0530 | 2203 |
| Emma | 2,000 | 0.8 | 31.98 | 32.46 | 0.3255 | 233 |
| Emma | 10,000 | 0.8 | 68.82 | 69.82 | 0.1875 | 759 |
| Emma | 50,000 | 0.6 | 123.23 | 125.25 | 0.0875 | 2070 |

The vocabularies come out at 200, 729, and 2,203 types for Pride and Prejudice and 233, 759, and 2,070 for Emma, so perplexity still climbs with the prefix and we still compare alpha only inside one size. The Emma 50,000 test slice is still harder than its development slice, 123.23 against 111.37, and Pride now moves the other way, 108.91 against 114.65.

The paper was rewritten around the new grid. The abstract and the discussion now say that 0.4 wins none of the six cells; the two tables, the vocabulary sizes, the worked row, and the gap range were all replaced from the csv files. Two claims were corrected against their sources while we were in there. Brants et al. do not lose 1.49 BLEU from the backoff factor alone: their NIST system also uses a reduced beam and a mixture of 5-, 6-, and 7-gram models with a factor optimized for each order, and together those modifications cost 1.49 at the largest training size. And alpha does not move the raw score of a seen pair, only the probability through the normalizer, so the paper now says probability. Lemma 2 keeps its proof, with a note on why its premise never holds here: a cutoff of 2 gives every vocabulary word a follower in the prefix, so every history we score has a positive context count.

The docx builder had three formatting faults, all fixed. A continuation line of a numbered equation leaked a literal ">" into the body, code spans kept their backticks, and the space after a bold lead or a caption was eaten, so "Lemma 1 (normalizer)." ran straight into "If". The document and the PDF were rebuilt: eight pages, both tables, the figure, both authors in the PDF metadata. The cover letter now reports the six-cell result and carries today's date. The verification script reads the paper and the PDF against the two csv files and ends with FAILURES: none.

The claim we are willing to make now is narrower than the one from 23 September. For these two novels and this bigram setup, 0.4 is not the development winner in any of the six cells; the winner is 0.6 four times and 0.8 twice; the gaps run 0.7 to 2.0 percent; and 0.4 is never the worst value. We still have one contiguous split per book, so we still attach no significance test to those gaps, and Brants et al.'s setting, 5-grams from 13 million tokens up scored in BLEU, is still untouched.

## 8 December 2026 (LaTeX build)

The LaTeX source was written from `paper.md` using the official Rose-Hulman class
`rhumj_new.cls` and `natbib` author-year citations.  The document was compiled
with `pdflatex` → `bibtex` → `pdflatex` ×2 under MiKTeX 25.12.  Metadata
confirmed: Title = `Is 0.4 Still the Best Backoff Constant? Sweeping Stupid
Backoff at 2,000, 10,000, and 50,000 Tokens`, Author = `Atharva Chavan; Abhrajit
Gogoi`, Subject = `A sweep of the Stupid Backoff constant at small training sizes`,
Keywords = `language modeling, smoothing, backoff, perplexity`.  All 10 pages render
with the figure, both tables, equation (1) as a `cases` environment, Lemmas 2.1
and 2.2, and the bibliography in the journal's author-date style.  The Phase 6
test suite (`test_phase6_latex.py`) checks every re-derived number against the CSV
files, verifies the PDF metadata and layout, and ends with `FAILURES: none`.

The LaTeX `paper.tex` and `references.bib` are the submission-ready sources;
they will be committed alongside `journal.md`, `paper.md`, `README.md`, and the
results data.  Letters, bios, the review report, and `paper.md`/`paper.docx`
remain git-excluded per `.git/info/exclude`.

## 9 December 2026 (revision)

A review of the submission draft found six defects, and we checked each one against the repository before changing anything. The class file was printing its own placeholders, "Volume ∞, Issue π, 2112", on the title page and in every footer, because `pubinfo.tex` did not exist and the class falls back to those strings without it. We added the file, so the masthead now reads "Submitted manuscript, December, 2026"; the journal assigns the real volume and issue after acceptance, and nothing we wrote stands in for one. The `\bibitem` labels carried a space before the year, so the PDF printed "(Brants et al. , 2007)"; removing the space from all five labels fixes every citation. The repository link on page 7 was a raw URL that clipped mid-word in the margin, and it is now a short linked phrase. The README pointed at the superseded November PDF under `paper/` and listed `make_fig1.py` as a fourth command although `run.py` already calls it; both are corrected, the old PDF is removed from the tree with `git rm`, and `paper.pdf` at the root is named as the manuscript. The header comment of `paper.tex` claimed a parity check against `paper.md` that no tracked file performs.

Two sentences in the paper gave reasons that do not hold, and we replaced them with reasons we measure. The cutoff of 2 does not guarantee that every vocabulary word has a positive count, because UNK joins the vocabulary whether or not any word is rare enough to need it; we now check the count instead of deducing it, and in all six runs UNK is counted in training with counts from 289 to 1,815. And a positive context count alone does not let alpha move a probability, because what the normalizer needs is unigram mass left over, r(h) greater than 0. We measure that too: the smallest leftover mass anywhere in the six runs is 468 token counts, so the claim stands on a stronger reason than the one we gave. A support audit over all six cells found no zero-count target, no zero-count history, and no history with no leftover mass.

We also added the mathematics the review asked for. Writing r(h) = 1 − m(h) for the unigram mass alpha actually scales, a seen continuation gets its pair ratio over 1 + αr(h) and an unseen one gets α times its unigram over the same denominator. Differentiating the logarithm with respect to α gives a derivative that does not depend on the word being scored: negative for words seen after the history, positive for words not seen after it, at a rate set by the history alone. That trade is what the sweep measures, and it now appears as equations (6) and (7), with the unseen-history case left to Lemma 2.2 where α drops out.

The test suite the header claimed is now real. `tests/test_paper.py` holds 32 tests that re-derive both tables from the two CSV files, check the token counts, the vocabulary sizes, the worked "truth" row, the UNK counts, the leftover unigram mass, the bibliography labels, and the masthead override, and fail if any of them drift. We changed one number on purpose to confirm the suite fails loudly, then put it back. `check_row.py` now asserts the real row against the hand calculation instead of only printing it.

Nothing in the revision touches the sweep. `results/sweep.csv` and `results/chosen.csv` are unchanged, and a clean checkout of the previous commit rebuilds both byte for byte, so the headline is the same one from 8 December: 0.4 wins none of the six cells. What changed around it is the framing. The paper now says the test results are exploratory rather than confirmatory, because we have read them more than once while building the paper, and it no longer compares perplexity across the three sizes as if one cause were isolated.

The rebuilt PDF is 11 pages with the derivation included; the worst page is 10.7 percent empty, inside the journal's quarter-page rule, and the PDF metadata still names both authors. We restored the 8 December correction entry that the LaTeX entry had overwritten, kept that entry as its own section above, and left the multi-split extension and any change of title out of this revision.

A second review of the rebuilt PDF asked for five more wording fixes, and all five are in. Section 2.2 no longer says that vocabulary growth alone raises perplexity; the sentence keeps the warning that perplexities are not comparable across vocabularies and drops the causal clause. The derivative is now said to depend on the branch but not on the identity of the word scored. The repository address now appears in full in a footnote on page 7, so a reader who prints the page can still reach the code, and the clickable label stays in the sentence. The UNK rate sentence now names the test slice, which is the one Table 1 reports. The limits paragraph says we perform no repeated splits rather than that ten-run averaging is out of reach, and the next step promises a spread across splits rather than a gap that can be called real. The rebuilt PDF is still 11 pages, all 32 tests still pass, and no number changed.

## 9 December 2026 (Phase 1 audit fixes)

A four-finding audit of the manuscript and one citation-plumbing check produced this revision. Nothing here changes the data, the tokenization, the model arithmetic, or a result.

The paper no longer claims that one normalizer $z(h)$ is reused across all five $\alpha$ values, which is false because $z(h)=1+\alpha(1-m(h))$ depends on $\alpha$. It now says that Lemma 2.1 gives $z(h)$ from the history's seen continuations without a sum over the vocabulary, and that the scorer caches $z(h)$ per history within each scoring pass for a given $\alpha$. The loop description now follows `run.py`: for each training size the training prefix is counted once and the context and unigram tables are built once, and then each $\alpha$ scores the development and test pairs, with each history's normalizer cached within that scoring pass. The comment in `src/model.py` that said a context is reused for every alpha now says that a history can recur within a slice.

The paper no longer says that 75.50 appears in Table 2. It now says that the unrounded development values 75.4882 and 75.5023 round to 75.49, printed in Table 2, and 75.50, the runner-up for $\alpha=0.6$ in `results/sweep.csv`. The matching comment in `tests/test_paper.py` is corrected; no test logic changed.

`chelba2014` now lists Thorsten Brants instead of Todd Brants, and it now cites the peer-reviewed version: *Proceedings of INTERSPEECH 2014*, pages 2635–2639, Singapore, September 2014, DOI 10.21437/Interspeech.2014-564. The arXiv identifier 1312.3005 and its URL are kept, and `references.bib` and the hand-set bibliography in `paper.tex` match.

The Brants et al. (2007) paragraph no longer inverts the two systems. The reduced beam size and re-ordering window, the fixed 5-gram order, and the single fixed backoff factor belong to the learning-curve system; the NIST evaluation system used the full beam and window and a mixture of 5-, 6-, and 7-gram models with backoff factors optimized per order. Those simplifications lower BLEU by 1.49 points at the largest training size, relative to the NIST system.

Finally, every narrative author-year citation in Sections 1–4 now goes through `\citet`, so `chen1996` and `chelba2014` are linked for the first time and all five bibliography keys carry at least one `\cite*` command. The abstract keeps its self-contained plain-text mention of Brants et al. (2007). The PDF was rebuilt with three `pdflatex` passes; no number and no CSV row changed.

## 9 December 2026 (Phase 2 engineering fixes)

Engineering, reproducibility, and test-suite fixes produced this revision. Nothing here changes the dataset tokens, the tokenization rules, the sweep grid values, or any experimental number. `results/sweep.csv` and `results/chosen.csv` are reproduced byte-for-byte (including LF line endings) by `python src/run.py`.

`src/run.py` no longer imports `make_fig1` at module top level. The figure is now imported and called inside `main()` only after both CSVs are written, wrapped in `try/except ImportError`, so the sweep runs in a stdlib-only Python environment and skips figure generation with a clear message when `matplotlib` is unavailable. A new `requirements.txt` pins `matplotlib==3.11.2` for figure generation only. `csv.DictWriter` now uses `lineterminator="\n"` so the CSV outputs are LF-normalized on every platform.

`src/model.py` now guards `alpha <= 0` in `context_mass()` and `perplexity()`, raising `ValueError`, matching Lemma 2.2's premise that alpha must be positive. A new unit test covers `context_mass`, `probability`, and `perplexity` for `alpha = 0.0` and `alpha = -0.4`.

`tests/test_paper.py` now parses Table 1 and Table 2 directly from `paper.tex` and asserts every parsed cell matches the values re-derived from `results/sweep.csv` and `results/chosen.csv`, so the suite fails if a printed table cell drifts. The tautology `DEV_AT + DEV_N == DEV_AT + DEV_N` was replaced with real slice-boundary invariants (non-overlapping contiguous slices, full-length dev/test, first test history equals last dev token). The frozen-token-count comment now cites the correct commit `6a41c76`.

## 9 December 2026 (Phase 3 tokenizer and grid fixes)

The Phase 3 audit closed the two open findings, so this entry records a methodological change rather than a documentation-only one. Both defects were real, both fixes moved the token stream, and the sweep was rerun from scratch. The headline did not change: 0.4 still wins none of the six development cells, 0.6 still wins four cells and 0.8 the other two, 0.6 still has the lowest test perplexity in all six cells, and 0.1 is still the worst value in every cell on both slices. What changed is the exact text the model sees and the grid it is scored on.

`AUD-08` was the tokenizer. The old pattern matched ASCII `[a-z]`, so an accented word broke at the diacritic: the first 54,000 old tokens of *Pride and Prejudice* held 1,572 non-ASCII one-character fragments and *Emma* held 1,751, including 787 and 777 copies of a bare accented letter. The new pattern matches Unicode letters (`[^\W\d_]`), so `tête`, `naïveté`, `éclat`, `manœuvre`, and `outrée` stay whole; the only one-letter accented token left is `à`, which is a French preposition and a word in its own right. The old tokenizer also split `--` into two hyphen tokens, and only *Pride and Prejudice* writes its dashes that way, so `('-', '-')` bigrams appeared in one book and not the other. Double hyphens are now folded to a single em dash before tokenizing, the form *Emma* already used; both books now have zero `('-', '-')` bigrams and share the same dash token. A curly right single quote is still normalized to a straight apostrophe, but a leading contraction such as `'tis` now stays one token, while a curly left single quote remains a separate opening-quote token so it is not glued to the first word of a quotation. The paper now states all of this in Section 2.1, along with the boundary rule that was always in the code: no `<s>` or `</s>` markers are inserted, bigrams cross sentence and chapter boundaries, and at the 50,000-token prefix token 50,000 is the unscored history of the first development token, token 50,001.

The token counts barely moved, but the stream did. *Pride and Prejudice* went from 145,514 to 144,996 tokens and *Emma* from 194,353 to 194,320. The near-match is a sum of larger changes in both directions: accented fragments merged, double hyphens collapsed, leading apostrophes joined their words, and opening quotes separated from the word after them. The fixed slices are counted in tokens, so the development and test passages are not the same text as before. Vocabulary sizes are now 201, 734, and 2,208 types for *Pride and Prejudice* and 233, 760, and 2,068 for *Emma* (previously 200, 729, 2,203 and 233, 759, 2,070). The training UNK count range is 291 to 1,814 (previously 289 to 1,815), and the smallest leftover unigram mass is still 468 token counts, at *Emma* 2,000.

`AUD-09` was the grid boundary. The old five-value grid ended at 0.8, and both *Emma* development minima sat on that edge. The grid now ends at 1.0, so the sweep has 36 rows instead of 30. The minima are interior. At *Emma* 2,000 tokens the development values are 0.8 at 39.6992, 1.0 at 39.7936, and 0.6 at 40.1648; at 10,000 they are 0.8 at 75.9212, 0.6 at 75.9434, and 1.0 at 76.8375. In both cells 1.0 is worse than the 0.8 winner, so the curve turns upward inside the grid. The closest development call is still *Emma* at 10,000 tokens, where 0.8 beats 0.6 by 0.0222 (previously 0.0141); its unrounded values round to 75.92 and 75.94. The test slice still prefers 0.6 there, 68.26 against 68.62, and at *Emma* 2,000, 31.81 against 31.94.

Every number in the manuscript, both tables, the figure, and the tests was regenerated from the new CSVs. The development winner's test gain over 0.4 now runs 0.6 to 1.7 percent (previously 0.7 to 2.0), or 0.009 to 0.025 bits on the Chen and Goodman scale (previously 0.010 to 0.029). Chosen test perplexities are 32.87, 71.84, 106.87, 31.94, 68.62, and 122.95; the 0.4 test values are 33.18, 73.08, 107.51, 32.40, 69.59, and 124.89. Test UNK rates are 0.3075, 0.1480, and 0.0545 for *Pride and Prejudice* and 0.3260, 0.1875, and 0.0870 for *Emma*. The worked `truth` row moved slightly: the normalizer is 1.3370 (was 1.3374) and both seen probabilities are 0.3740 (was 0.3739); the raw exclamation score is still 0.0014 and its probability still about 0.00105. `check_row.py` asserts the new values and prints `toy row ok` and `real row ok`, and the test suite grew four tokenizer checks, one for each defect class, for 39 tests in total.

The run described here used Python 3.14.3 and matplotlib 3.11.2. `python src/prepare.py`, `python src/check_row.py`, and `python src/run.py` were executed in that order, and a second run reproduces `data/*.tokens`, `results/sweep.csv`, and `results/chosen.csv` byte for byte. The paper, the README, both tables, Figure 1, and the figure x-ticks were rebuilt around the six-value grid, and `paper.pdf` was compiled with three `pdflatex` passes.
