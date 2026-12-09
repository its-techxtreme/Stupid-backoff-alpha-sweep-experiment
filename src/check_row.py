# One made-up sentence, checked against a hand calculation, then one real row.
# The made-up one has to match before the novels are scored.

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

from model import apply_vocab, context_mass, counts, probability, vocabulary

# a b a b a b
# unigrams a=3 b=3, N=6
# pairs: (a,b) three times, (b,a) two times
toy = ["a", "b", "a", "b", "a", "b"]
vocab = vocabulary(toy, min_count=2)
mapped = apply_vocab(toy, vocab)
uni, followers, hist = counts(mapped)
n = len(mapped)
alpha = 0.4

# after a, the only next word ever seen is b, so b keeps ratio 1
# a itself never followed a, so it is backed off: 0.4 * (3/6) = 0.2
z, seen = context_mass("a", uni, followers, hist, n, alpha)
assert abs(z - 1.2) < 1e-9, z
assert abs(seen["b"] - 1.0) < 1e-9
pb = probability("b", "a", uni, followers, hist, n, alpha)
pa = probability("a", "a", uni, followers, hist, n, alpha)
assert abs(pb - (1.0 / 1.2)) < 1e-9, pb
assert abs(pa - (0.2 / 1.2)) < 1e-9, pa
assert abs(pb + pa - 1.0) < 1e-9
print("toy row ok")
print("  history a, alpha 0.4")
print("  P(b|a) = %.4f   P(a|a) = %.4f   sum = %.4f" % (pb, pa, pb + pa))

# a history the toy never saw. alpha should cancel and leave the unigram.
pu = probability("b", "z", uni, followers, hist, n, alpha)
assert abs(pu - 0.5) < 1e-9, pu
print("  unseen history z: P(b|z) = %.4f (unigram, alpha dropped out)" % pu)


def first_real_row(path):
    """The worked row in the paper: history 'truth' in the first 2000 tokens.

    Every number printed here is also asserted, because the manuscript states
    them as checked values rather than as an illustration.
    """
    toks = open(path, encoding="utf-8").read().split()
    train = toks[:2000]
    vocab = vocabulary(train)
    mapped = apply_vocab(train, vocab)
    uni, followers, hist = counts(mapped)
    n = len(mapped)

    h = "truth"
    assert h in hist, "history %r is not in the first 2000 tokens" % h
    assert hist[h] == 2, "expected 2, got %d" % hist[h]

    z, seen = context_mass(h, uni, followers, hist, n, 0.4)
    # the two next words are 'is' and UNK, each with raw score 0.5
    assert sorted(seen) == ["UNK", "is"], sorted(seen)
    for w, raw in seen.items():
        assert abs(raw - 0.5) < 1e-9, (w, raw)

    assert round(z, 4) == 1.3370, z
    for w in seen:
        p = probability(w, h, uni, followers, hist, n, 0.4)
        assert round(p, 4) == 0.3740, (w, p)

    # '!' never follows 'truth' here, so it is scored from its unigram count
    assert "!" in vocab, "'!' is not in the training vocabulary"
    raw_bang = 0.4 * (uni["!"] / n)
    assert round(raw_bang, 4) == 0.0014, raw_bang
    p_bang = probability("!", h, uni, followers, hist, n, 0.4)
    assert abs(p_bang - 0.001047) < 1e-6, p_bang

    print()
    print("real row from", path, "first 2000 tokens")
    print("  history %r appeared before a next word %d times" % (h, hist[h]))
    print("  seen next words:")
    for w, raw in sorted(seen.items(), key=lambda kv: -kv[1]):
        print("    %-12s raw %.4f   P %.4f" % (w, raw, raw / z))
    print("  unseen next %r  raw %.6f   P %.6f" % ("!", raw_bang, p_bang))
    print("  normalizer z = %.4f" % z)
    print("real row ok")


if __name__ == "__main__":
    first_real_row(str(ROOT / "data" / "pride.tokens"))
