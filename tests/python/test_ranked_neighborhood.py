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


def test_ranked_neighborhood_masks_exact_hits_per_pool():
    # Key 0 is exact despite a nonzero distance. Key 2 has zero distance but is
    # nonexact. The same key can be masked in one pool and retained in another.
    distances = np.array([[0.7, 0.1, 0.0, 0.7], [0.2, 0.4, 0.0, 0.4]])
    targets = [[0, 1, 2, 3], [0, 1]]
    controls = [[0, 1], [1, 2, 3]]
    target_masks = [[True, False, True, False], []]
    control_masks = [[True, False], [True, False, True]]
    query_identity = [2, 4]
    reference_identity = [2, 4, 3, 4]
    reducer = RankedNeighborhood(targets, controls, target_exact_masks=target_masks,
                                 control_exact_masks=control_masks)
    identity = dict(query_identity=query_identity, reference_identity=reference_identity)
    for plane in (distances, distances * 10):
        for distinct in (False, True):
            for taper in (0, 0.3):
                opts = dict(distinct=distinct, taper_unit=taper)
                result = np.asarray(reducer.reduce(plane, **identity, **opts, threads=1))
                parallel = np.asarray(reducer.reduce(plane, **identity, **opts, threads=4))
                np.testing.assert_array_equal(result, parallel)
                assert reducer.rank_offsets == [0, 2, 3]
                for i, (start, stop) in enumerate(zip(reducer.rank_offsets, reducer.rank_offsets[1:])):
                    # Expand overlapping pools independently and apply the dense mask.
                    pool = targets[i] + controls[i]
                    target = list(range(len(targets[i])))
                    control = list(range(len(target), len(pool)))
                    mask = ((target_masks[i] or [False] * len(target))
                            + (control_masks[i] or [False] * len(control)))
                    dense = plane[:, pool].copy(order="C")
                    dense[np.equal.outer(query_identity, np.asarray(reference_identity)[pool])
                          & np.asarray(mask)[None, :]] = np.inf
                    expected = np.asarray(RankedNeighborhood([target], [control]).reduce(dense, **opts))
                    np.testing.assert_array_equal(result[:, start:stop], expected)
    with pytest.raises(ValueError, match="identity vectors aligned"):
        reducer.reduce(distances)
    with pytest.raises(ValueError, match="flag per key"):
        RankedNeighborhood(targets, controls, target_exact_masks=[[True], []])


def test_control_bins_preserve_fortran_membership_and_exact_masks():
    distances = np.array([[0.7, 0.1, 0.0, np.inf], [0.2, 0.4, 0.0, 0.4]])
    radii = np.array([[0.1, 0.1, np.inf], [0.0, 0.4, 0.4]])
    reducer = RankedNeighborhood([[0, 1, 2, 3]], [[0, 1, 2, 3]],
                                 control_exact_masks=[[True, False, True, True]])
    identity = dict(query_identity=[2, 4], reference_identity=[2, 4, 3, 4])
    bins = np.asarray(reducer.control_bins(distances, 0, radii, **identity)).T
    assert bins.flags.f_contiguous and not bins.flags.writeable
    assert bins.dtype == np.uint8
    np.testing.assert_array_equal(bins, [[255, 0, 0, 255], [1, 1, 0, 255]])
    reduced = np.asarray(reducer.reduce(distances, **identity, include_control_aggregates=False))
    assert not reduced[:, :, 4].any()
    with pytest.raises(ValueError, match="byte budget"):
        reducer.control_bins(distances, 0, radii, **identity, max_result_bytes=7)


def _shared_case(seed, masked):
    """One random (targets, shared pool, exclusions) case and its per-target equivalent."""
    import random

    rng = np.random.default_rng(seed)
    random.seed(seed)
    columns, rows = random.randint(6, 40), random.randint(1, 6)
    pools = [sorted(random.sample(range(columns), random.randint(1, columns)))
             for _ in range(random.randint(1, 3))]
    case = dict(targets=[], per_target=[], groups=[], excluded=[],
                target_masks=[], per_target_masks=[], shared_masks=[],
                reference_identity=[random.randrange(4) for _ in range(columns)],
                query_identity=[random.randrange(4) for _ in range(rows)])
    for _ in range(random.randint(1, 5)):
        target = sorted(random.sample(range(columns), random.randint(0, 5)))
        case["targets"].append(target)
        case["target_masks"].append([masked and random.random() < .3 for _ in target])
        index = random.randrange(len(pools))
        keys = pools[index]
        dropped = sorted(random.sample(range(len(keys)), random.randint(0, len(keys) // 2)))
        case["groups"].append(index)
        case["excluded"].append(dropped)
        case["per_target"].append([k for i, k in enumerate(keys) if i not in set(dropped)])
        mask = [masked and random.random() < .3 for _ in keys]
        case["shared_masks"].append(mask)
        case["per_target_masks"].append([m for i, m in enumerate(mask) if i not in set(dropped)])
    # Rounded distances so that ties, which define how many distinct radii a target has,
    # actually occur; infinities exercise the masked-key path.
    distances = np.round(rng.random((rows, columns)) * 4, 1)
    distances[rng.random(distances.shape) < .06] = np.inf
    return pools, case, np.ascontiguousarray(distances)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("distinct", [False, True])
def test_shared_control_pool_reduces_to_the_same_numbers(masked, distinct):
    """One scan of a shared pool must give what one scan per target gives, bit for bit.

    A control aggregate counts pool keys at or inside each radius, so it decomposes into
    the shared count less the keys a target does not compete against. The masses are unit
    counts, so the subtraction is exact rather than merely close.
    """
    for seed in range(60):
        pools, case, distances = _shared_case(seed, masked)
        identity = dict(query_identity=case["query_identity"],
                        reference_identity=case["reference_identity"])
        separate = RankedNeighborhood(
            case["targets"], case["per_target"], target_exact_masks=case["target_masks"],
            control_exact_masks=case["per_target_masks"])
        shared = RankedNeighborhood(
            case["targets"], pools, target_exact_masks=case["target_masks"],
            control_exact_masks=case["shared_masks"], control_groups=case["groups"],
            control_excluded=case["excluded"])
        assert np.array_equal(np.asarray(separate.reduce(distances, distinct=distinct, **identity)),
                              np.asarray(shared.reduce(distances, distinct=distinct, **identity))), seed


def test_shared_control_pool_rejects_what_it_cannot_honour():
    targets, pools = [[0, 1], [2, 3]], [[0, 1, 2, 3]]
    with pytest.raises(ValueError):  # one index per target
        RankedNeighborhood(targets, pools, control_groups=[0])
    with pytest.raises(ValueError):  # the index must name a pool
        RankedNeighborhood(targets, pools, control_groups=[0, 1])
    with pytest.raises(ValueError):  # positions live inside the pool
        RankedNeighborhood(targets, pools, control_groups=[0, 0], control_excluded=[[4], []])
    with pytest.raises(ValueError):  # and are strictly increasing
        RankedNeighborhood(targets, pools, control_groups=[0, 0], control_excluded=[[1, 1], []])
    with pytest.raises(ValueError):  # a shared pool has no per-target weight vector
        RankedNeighborhood(targets, pools, control_groups=[0, 0], control_weights=[None])
