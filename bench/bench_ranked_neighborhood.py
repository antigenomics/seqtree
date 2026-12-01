"""Measure ranked neighborhood reduction on a deterministic synthetic linked catalogue.

Pass the VDJmatch source directory on PYTHONPATH to run the dense comparator.
Run each mode in a separate process to measure its peak resident memory.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import resource
import sys
import time

import numpy as np

from seqtree.distance import hamming_matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dense", "native"))
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--queries", type=int, default=384)
    parser.add_argument("--refs", type=int, default=8192)
    parser.add_argument("--targets", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    alphabet = np.asarray(list("ACDEFGHIKLMNPQRSTVWY"))
    refs = [["".join(row) for row in rng.choice(alphabet, (args.refs, 13))] for _ in range(2)]
    queries = [[lane[i % args.refs] for i in range(args.queries)] for lane in refs]
    targets = [pool.tolist() for pool in np.array_split(np.arange(args.refs), args.targets)]
    all_keys = np.arange(args.refs)
    controls = [np.setdiff1d(all_keys[i % 4::4], pool, assume_unique=True).tolist()
                for i, pool in enumerate(targets)]
    prepare_started = time.perf_counter()
    if args.mode == "dense":
        from vdjmatch.evalue.neighborhood import neighborhood_score

        def score(distances):
            scores = np.empty((len(distances), len(targets)))

            def reduce_targets(start, stop):
                for i in range(start, stop):
                    scores[:, i] = neighborhood_score(
                        distances[:, targets[i]], distances[:, controls[i]], arm="inverse-rank"
                    )

            if args.threads == 1:
                reduce_targets(0, len(targets))
            else:
                # Match the existing VDJmatch dense comparator's concurrent pool slices.
                workers = min(args.threads, len(targets))
                span = (len(targets) + workers - 1) // workers
                starts = range(0, len(targets), span)
                stops = (min(start + span, len(targets)) for start in starts)
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(reduce_targets, starts, stops))
            return scores
    else:
        from seqtree.gapblock import RankedNeighborhood

        reducer = RankedNeighborhood(targets, controls)
        exposures = np.array([len(other) for other in controls])
        widths = np.array([len(own) for own in targets])
        offsets = reducer.rank_offsets

        def score(distances):
            stats = np.asarray(reducer.reduce(distances, threads=args.threads))
            scores = np.full((len(stats), len(widths)), -np.inf)
            for i, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
                radius, hits, total, target, control = stats[:, start:stop, :].transpose(2, 0, 1)
                valid = np.isfinite(radius)
                ranks = np.arange(1, stop - start + 1)
                evidence = np.log2((target + .5) / (widths[i] + 1)) - np.log2(
                    (control + .5) / (exposures[i] + 1)
                )
                values = -total / np.maximum(hits, 1) + evidence
                denominator = (valid / ranks).sum(axis=1)
                np.divide((np.where(valid, values, 0) / ranks).sum(axis=1), denominator,
                          out=scores[:, i], where=denominator > 0)
            return scores

    prepare_seconds = time.perf_counter() - prepare_started
    timings = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        distances = np.asarray(hamming_matrix(queries[0], refs[0], threads=args.threads)).astype(float)
        distances += np.asarray(hamming_matrix(queries[1], refs[1], threads=args.threads))
        exact = np.equal.outer(queries[0], refs[0])
        exact &= np.equal.outer(queries[1], refs[1])
        distances[exact] = np.inf
        geometry_done = time.perf_counter()
        scores = score(distances)
        end = time.perf_counter()
        timings.append([geometry_done - start, end - geometry_done, end - start])
        del distances, exact
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform != "darwin":
        rss *= 1024
    print(json.dumps({
        "mode": args.mode, "threads": args.threads, "shape": [args.queries, args.refs, args.targets],
        "median_seconds_geometry_reduce_total": np.median(timings, axis=0).tolist(),
        "prepare_seconds": prepare_seconds, "peak_rss_bytes": rss, "checksum": float(scores.sum()),
    }))


if __name__ == "__main__":
    main()
