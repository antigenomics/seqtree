"""Endpoint-specific substitution costs participate in the same gap-placement minimum."""
import numpy as np
import pytest
from seqtree import amino_acids, gapblock


def test_endpoint_penalties_match_exhaustive_layouts():
    symbols = amino_acids()
    seqs = ["AR", "LAR", "AA", ""]
    rng = np.random.default_rng(42)
    rows = [rng.integers(0, 100, size=(len(s), len(symbols)), dtype=np.int32) for s in seqs]
    weights = [list(range(1, len(s) + 1)) for s in seqs]
    for seq, row in zip(seqs, rows):
        for i, aa in enumerate(seq):
            row[i, symbols.index(aa)] = 0
    packed = np.concatenate(rows)
    options = dict(gap_open=11, gap_extend=5, gap_prior=gapblock.central_prior(3),
                   query_position_weights=weights, reference_position_weights=weights,
                   query_penalties=packed, reference_penalties=packed)
    expected = []
    for i, first in enumerate(seqs):
        scores = []
        for j, second in enumerate(seqs):
            short, long = sorted((i, j), key=lambda k: len(seqs[k]))
            m, n = len(seqs[short]), len(seqs[long])
            d = n - m
            candidates = []
            for split in range(m + 1):
                total = gapblock.gap_cost(d, 11, 5) + options["gap_prior"](split, d, n)
                for k, aa in enumerate(seqs[short]):
                    other = k if k < split else k + d
                    bb = seqs[long][other]
                    total += (rows[short][k, symbols.index(bb)] + rows[long][other, symbols.index(aa)]) * max(weights[short][k], weights[long][other])
                candidates.append(total)
            scores.append(min(candidates))
        expected.append(scores)
    for threads in (1, 2):
        np.testing.assert_array_equal(np.asarray(gapblock.score_matrix(seqs, seqs, threads=threads, **options)), expected)
    with pytest.raises(ValueError, match="endpoint"):
        gapblock.score_matrix(seqs, seqs, query_penalties=packed[:-1], reference_penalties=packed)


def test_float_endpoint_placement_matches_every_contiguous_gap_without_rounding():
    symbols = amino_acids()
    q, r = "AC", "VGA"
    rng = np.random.default_rng(116)
    a, b = [rng.random((len(s), len(symbols))) for s in (q,r)]
    qw, rw = [.155, 1.845], [.71, 1.421, .869]
    def cost(i,j):
        return (a[i,symbols.index(r[j])] + b[j,symbols.index(q[i])])*max(qw[i],rw[j])
    expected = 1.31 + min(sum(cost(i,i+(i>=gap)) for i in range(len(q))) for gap in (0,1,2))
    got = gapblock.endpoint_score_matrix([q], [r], a, b, gap_open=1.31, gap_extend=.21,
                                          query_position_weights=[qw], reference_position_weights=[rw], threads=2)
    assert got.dtype == np.float64
    assert got[0,0] == pytest.approx(expected, abs=1e-14)
    with pytest.raises(ValueError, match="nonnegative"):
        gapblock.endpoint_score_matrix([q], [r], -a, b, gap_open=1, gap_extend=1)
    with pytest.raises(ValueError, match="endpoint"):
        gapblock.endpoint_score_matrix([q], [r], a[:-1], b, gap_open=1, gap_extend=1)
