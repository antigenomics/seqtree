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
