"""Dense oracles for the grouped rank reducer on linked synthetic sequences."""
import math

import numpy as np
import pytest

from seqtree.distance import hamming_matrix
from seqtree.gapblock import RankedNeighborhood


def test_ranked_neighborhood_matches_dense_pools():
    # Ignore one position in geometry to show a zero nonexact key survives.
    qa = ["BAAA", "CAAA", "BAAT", "CAAT"]
    qb = ["CAAA", "CAAA", "CAAT", "CAAT"]
    ra = ["BAAA", "CAAA", "DAAA", "BAAT", "CAAT", "DAAT", "BATT", "CATT", "BTTT"]
    rb = ["CAAA", "CAAA", "CAAA", "CAAT", "CAAT", "GAAT", "GAAT", "GATT", "GTTT"]
    native = np.asarray(hamming_matrix([q[1:] for q in qa], [r[1:] for r in ra])).astype(float)
    native += np.asarray(hamming_matrix(qb, rb))
    exact = np.equal.outer(qa, ra) & np.equal.outer(qb, rb)
    native[exact] = np.inf
    assert native[0, 0] == np.inf and native[0, 1] == 0
    targets = [list(range(9)), [0, 1], [], [4]]
    controls = [[0, 2, 4, 6, 8], [2, 3, 5, 6], [3], []]
    target_weights = [[0.5, 1, 2, 1, 3, 2, 1, 0.3, 0.4], None, None, None]
    control_weights = [[1, 0.1, 1, 0, 2], None, None, None]
    reducer = RankedNeighborhood(targets, controls, target_weights=target_weights,
                                 control_weights=control_weights)
    assert list(reducer.rank_offsets) == [0, 3, 4, 4, 5]
    for distances in (native, native / 3):
        for distinct in (False, True):
            for taper in (0, 1, 0.3):
                result = np.asarray(reducer.reduce(distances, distinct=distinct, taper_unit=taper, threads=1))
                parallel = np.asarray(reducer.reduce(distances, distinct=distinct, taper_unit=taper, threads=4))
                np.testing.assert_array_equal(result, parallel)
                assert result.shape == (len(native), 5, 5)
                for i, (start, stop) in enumerate(zip(reducer.rank_offsets, reducer.rank_offsets[1:])):
                    for j, row in enumerate(distances):
                        own = row[targets[i]]
                        other = row[controls[i]]
                        order = np.sort(own[np.isfinite(own)])
                        if distinct:
                            order = np.unique(order)
                        active = min(len(order), stop - start)
                        for rank, radius in enumerate(order[:active], start):
                            inside = own <= radius

                            def mass(values, weights):
                                if taper:
                                    weights_at_radius = np.maximum(0, 1 - np.maximum(0, values - radius) / taper * .5)
                                else:
                                    weights_at_radius = (values <= radius).astype(float)
                                return (weights_at_radius if weights is None else weights_at_radius * weights).sum()

                            expected = [radius, inside.sum(), own[inside].sum(),
                                        mass(own, target_weights[i]), mass(other, control_weights[i])]
                            np.testing.assert_allclose(result[j, rank], expected, rtol=0, atol=1e-14)
                        assert np.isinf(result[j, start + active:stop, 0]).all()
                        assert not result[j, start + active:stop, 1:].any()

    assert np.asarray(reducer.reduce(native[:0])).shape == (0, 5, 5)
    assert np.asarray(RankedNeighborhood([], []).reduce(native)).shape == (4, 0, 5)
    with pytest.raises(ValueError, match="byte budget"):
        reducer.reduce(native, max_result_bytes=799)
    with pytest.raises(ValueError, match="nonnegative"):
        reducer.reduce(np.full((1, 9), math.nan))
    with pytest.raises(ValueError, match="reference"):
        reducer.reduce(native[:, :3].copy())
    with pytest.raises(ValueError, match="increasing"):
        RankedNeighborhood([[1, 1]], [[]])
