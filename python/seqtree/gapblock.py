"""Single-gap-block alignment for anchored loops (CDR3 / junction).

CDR3 length variation comes from V/J trimming plus N-addition -- **one** contiguous
indel event, not scattered indels. So we restrict the alignment to exactly one gap block
of length ``d = abs(len(q) - len(r))``, placed anywhere, and pick its position by score.

Two facts make this cheap and exact:

* The optimum over all block positions is a prefix/suffix sum, so :func:`gapblock_score`
  is ``O(min(m, n))`` rather than the ``O(m*n)`` of a full DP.
* Each contiguous-``d``-deletion variant of the query *is* one block position. Hamming-
  matching those variants against the ordinary trie therefore reproduces the same optimum
  with no new engine -- see :class:`GapBlockIndex`.

The score is a non-negative penalty with ``s(q, q) == 0``, so it defines a ball in the
sense of ``appendix/evalue.tex`` and flows through :func:`seqtree.evalues` unchanged.

**Gap costs must be on the matrix's scale.** The Gram transform puts a typical BLOSUM62
mismatch at ``SubstitutionMatrix.scale() == 14``; a ``gap_open`` of 1 would make gaps ~14x
cheaper than substitutions and every alignment would degenerate to gaps.

**A sequence score alone does not locate the gap.** Measured against 58 pairs of TCR-pMHC
crystal structures sharing peptide and MHC, the minimum-BLOSUM62 block position agreed with
the structurally correct one 8.6% of the time -- indistinguishable from picking at random
(8.6%). A central prior lifts that to 25.9% and cuts loop CA-RMSD from 2.15 A to 1.62 A
(oracle: 1.52 A). Pass ``gap_prior=central_prior(...)`` unless you have a better one.

**A prior is also what makes a column frame possible.** Pairwise-optimal gap placement is not
transitive: align A to B and B to C independently and the two column assignments do not
compose, so a set of unequal-length sequences has no consistent column index -- and hence no
profile. A *rule* that maps length to block position supplies one. Only a rule whose block
start is **constant in** ``d`` is transitive, i.e. one that pins the block to a fixed frame
column ``c``; see :func:`frame_prior` and :func:`embed_in_frame`. :func:`central_prior` is not
such a rule -- its block start drifts with ``d`` and the correspondence it induces between two
shorter members splits into two blocks.
"""
from __future__ import annotations

import collections
import math
from collections.abc import Callable, Iterable, Sequence

from ._core import Index, ScoreMatrix, SearchParams, SubstitutionMatrix, PairedFeatureOffsets
from ._core import gapblock_matrix as _gapblock_matrix
from ._core import gapblock_topk_batch as _gapblock_topk_batch
from ._core import gapblock_count_batch as _gapblock_count_batch
from ._core import gapblock_count_mass_batch as _gapblock_count_mass_batch
from ._core import gapblock_ball_batch as _gapblock_ball_batch
from ._core import gapblock_group_audit_batch as _gapblock_group_audit_batch
from ._core import gapblock_paired_topk_batch as _gapblock_paired_topk_batch
from ._core import gapblock_paired_count_batch as _gapblock_paired_count_batch
from ._core import gapblock_paired_sum_count_batch as _gapblock_paired_sum_count_batch

from ._core import gapblock_grouped_count_batch as _gapblock_grouped_count_batch, _GroupedGeometry, RankedNeighborhood

__all__ = [
    "gapblock_score", "score_matrix", "endpoint_score_matrix", "ball_batch", "group_audit_batch", "topk_batch", "count_batch", "paired_topk_batch", "paired_count_batch", "paired_sum_count_batch", "deletion_variants", "central_prior", "profile_prior",
    "frame_prior", "positions_prior", "embed_in_frame", "gap_cost", "GapBlockIndex", "ScoreMatrix",
    "IslandProfile", "PairedFeatureOffsets", "RankedNeighborhood", "grouped_count_batch", "grouped_paired_sum_count_batch",
]

#: A prior value large enough that no layout carrying it can ever win, yet small enough that
#: adding a real substitution cost cannot overflow int32.
UNREACHABLE = 1 << 20

#: ``prior(block_start, block_length, longer_length) -> int``. The block occupies columns
#: ``[i, i + d)`` of the longer sequence. Two requirements, both load-bearing: the result must
#: be ``>= 0`` (admissible trie pruning) and must be 0 when ``d == 0``, or ``s(q, q)`` stops
#: being zero and the score no longer defines a ball (``appendix/evalue.tex``).
#:
#: Monotonicity in ``d`` is *not* required and does not hold in general -- growing a leading
#: block drags its midpoint toward the centre, so :func:`central_prior` decreases.
GapPrior = Callable[[int, int, int], int]


def gap_cost(d: int, gap_open: int, gap_extend: int) -> int:
    """Affine cost of one gap block of length ``d``. ``d == 0`` costs nothing.

    The ``d == 0`` guard is not cosmetic: ``gap_open + (d-1)*gap_extend`` evaluates to
    ``gap_open - gap_extend`` at ``d == 0``, which is negative whenever
    ``gap_open < gap_extend``. A negative score would break ``s >= 0``, scope monotonicity
    and admissible trie pruning.
    """
    if d < 0:
        raise ValueError("gap length must be >= 0")
    return 0 if d == 0 else gap_open + (d - 1) * gap_extend


def central_prior(lam: int) -> GapPrior:
    """Penalise blocks whose midpoint sits away from the centre of the longer sequence.

    ``lam * abs(block_midpoint - m/2)``, where the block spans ``[i, i + d)``. ``lam ~ 1.5 *
    matrix.scale()`` reproduces the structurally-fitted optimum. Returns an integer so the
    total score stays an exact non-negative penalty.

    Not a transitive frame rule: its block start ``(m - d) // 2`` moves with ``d``.
    """
    if lam < 0:
        raise ValueError("lam must be >= 0")

    def prior(i: int, d: int, m: int) -> int:
        return 0 if d == 0 else int(lam * abs(2 * i + d - m) // 2)

    return prior


def profile_prior(lam: int, w: Callable[[int, int], float] | Sequence[float]) -> GapPrior:
    """Charge ``lam`` per unit of positional weight the block deletes.

    ``lam * sum(w(j, m) for j in block)``. With ``w(j, m)`` the probability that position ``j``
    of a length-``m`` sequence is germline-templated, this reads as *lam times the expected
    number of templated residues the gap had to remove* -- deleting conserved framework is
    implausible, deleting a non-templated insert is free.

    Args:
        lam: Cost per unit weight. Must be ``>= 0``.
        w: ``w(j, m) -> float`` in ``[0, 1]``, or a fixed sequence indexed by ``j`` when the
            frame has a fixed width. Prefer the callable: loop length varies.

    Returns:
        A :data:`GapPrior`. Zero at ``d == 0`` (the sum is empty) and non-negative. Unlike
        :func:`central_prior` it is also monotone non-decreasing in ``d``: a longer block can
        only delete more weight.

    Raises:
        ValueError: If ``lam`` is negative.
    """
    if lam < 0:
        raise ValueError("lam must be >= 0")
    wfn = w if callable(w) else (lambda j, m: w[j])

    def prior(i: int, d: int, m: int) -> int:
        return int(lam * sum(wfn(j, m) for j in range(i, i + d)))

    return prior


def frame_prior(lam: int, c: int) -> GapPrior:
    """Pin the block to frame column ``c``: ``lam * abs(i - c)``.

    The block start does not depend on ``d``, which makes this the **only** kind of rule under
    which embedding two sequences into a common frame reproduces their pairwise single-block
    alignment (see :func:`embed_in_frame`). Equivalent to left-anchoring the first ``c``
    residues and right-anchoring the rest.

    A large ``lam`` makes the pin hard: exactly one layout survives.
    """
    if lam < 0:
        raise ValueError("lam must be >= 0")
    if c < 0:
        raise ValueError("c must be >= 0")

    def prior(i: int, d: int, m: int) -> int:
        return 0 if d == 0 else lam * abs(i - c)

    return prior


def positions_prior(starts: Iterable[int]) -> GapPrior:
    """Allow the block to open only at ``starts``; let the score choose among them.

    A non-negative start counts from the sequence's beginning, a negative one from the end of
    the *shorter* sequence -- so ``(3, 4, -4, -3)`` reproduces the fixed gap set that
    ``mir.distances.aligner.JunctionAligner`` hardcodes for every locus. Starts outside
    ``[0, shorter]`` clamp into range, so at least one layout always survives.

    This is the "score several candidate placements and keep the best" rule. It is weaker than
    it looks: measured on human TRB retrieval at a matched false-positive rate, candidates
    ``(3, 4, mid)`` reached precision 0.156 against 0.414 for a single hard-pinned centre. The
    freer the placement, the more readily an unrelated reference manufactures a low score.

    Args:
        starts: Permitted block starts. Negative values index from the end.

    Returns:
        A :data:`GapPrior` returning 0 at a permitted start and :data:`UNREACHABLE` elsewhere.

    Raises:
        ValueError: If ``starts`` is empty.
    """
    ss = tuple(starts)
    if not ss:
        raise ValueError("need at least one start position")

    def prior(i: int, d: int, m: int) -> int:
        if d == 0:
            return 0
        shorter = m - d
        for p in ss:
            allowed = min(p, shorter) if p >= 0 else max(0, shorter + p)
            if i == allowed:
                return 0
        return UNREACHABLE

    return prior


def embed_in_frame(seq: str, width: int, c: int, gap: str = "-") -> str:
    """Place ``seq`` into a ``width``-column frame, gaps blocked at column ``c``.

    Columns ``[0, c)`` hold the sequence's own prefix (left-anchored) and columns
    ``[c + d, width)`` its suffix (right-anchored), with ``d = width - len(seq)`` gap columns
    between them. Applying this to every member of a set yields a multiple alignment whose
    columns are consistent -- which is what a position weight matrix needs.

    Example:
        >>> # c = 4: the V-templated CASS stays left, the J-templated EQYF stays right.
        >>> for s in ("CASSLGQGAYEQYF", "CASSLGQAYEQYF", "CASSGQAYEQYF"):
        ...     print(embed_in_frame(s, 14, 4))
        CASSLGQGAYEQYF
        CASS-LGQAYEQYF
        CASS--GQAYEQYF
    """
    d = width - len(seq)
    if d < 0:
        raise ValueError(f"sequence of length {len(seq)} does not fit a width-{width} frame")
    if not 0 <= c <= len(seq):
        raise ValueError(f"frame column {c} outside [0, {len(seq)}]")
    return seq[:c] + gap * d + seq[c:]


_AA = "ACDEFGHIKLMNPQRSTVWY"


class IslandProfile:
    """A position weight matrix over one island, scored as a non-negative penalty.

    Once a set of related sequences has been embedded into a common frame (see
    :func:`embed_in_frame`), each column has a residue distribution and a query can be scored
    column by column instead of against every member. The column penalty is measured **against the
    column's own consensus**::

        pen(j, a) = round(lam * log(p_max_j / p_j(a)))

    which is what keeps the score usable. A textbook PWM log-odds score is signed; this one is
    ``>= 0`` and exactly ``0`` on the consensus sequence, so it still defines a ball -- centred on
    the consensus rather than on any one member -- and still flows through
    :func:`seqtree.thetas_from_scores`.

    The gap is a column symbol like any other, so a column never gapped in the training members
    charges heavily for a gap there. There is no separate affine gap term: the island's own members
    say where a gap is tolerated.

    **When this is worth it depends on your cutoff, and there are two regimes.** The E-value's
    ``k = floor(e_target * M / N)`` is the number of control neighbours the cutoff may admit, so
    the false-positive rate is ``k / M`` and it moves with ``N``, the size of the set you annotate.

    * Building islands *within* one epitope group puts ``N`` at the group size (median 88), so
      ``k`` has median 142 of ``M = 250,000``: FPR ~ 5.7e-4.
    * Annotating a whole repertoire against known islands puts ``N`` at ~20,000. Then
      ``e_target = 0.05`` gives ``k = 0``, which :func:`seqtree.thetas_from_scores` reports as
      ``-1``: the rule of three certifies no ``E`` below ``3N/M = 0.236``. At that smallest
      certifiable ``E``, ``k = 3``: FPR ~ 1.2e-5.

    Recall on held-out members of 108 calibrated VDJdb islands of >= 10 (human TRB, three splits
    each, paired bootstrap over islands, 250,000 control negatives):

    ===============  ==========  ==================  ==============  ======================
    regime           FPR         min-over-members    IslandProfile   difference [95% CI]
    ===============  ==========  ==================  ==============  ======================
    loose reference  1%          **99.5 %**          99.1 %          -0.40 [-1.09, +0.14]
    per-epitope      0.0568%     88.3 %              **89.3 %**      +0.93 [-0.80, +2.79]
    repertoire       0.0012%     37.6 %              **48.5 %**      +10.90 [+7.69, +14.21]
    ===============  ==========  ==================  ==============  ======================

    So: **no significant difference when you are building the islands**, and a large one when you
    use them to annotate a repertoire. On islands of >= 50 members the repertoire-regime gap is
    9.8 % against 22.6 %.

    It does **not** generalise. Junctions specific to the same epitope that fall in a *different*
    island are recovered by neither this nor min-over-members (3.5 % vs 3.7 % at a 1 % FPR, by
    neither at either operating point). Distinct islands share no motif either representation finds.

    Nor is it a compression: 14 columns x 21 symbols x 4 B is 1,176 B against 182 B of member
    strings. An island needs 84 members before the profile is the smaller of the two, which 3.7 %
    of real islands reach.

    Args:
        penalties: One dict per frame column, mapping symbol to a non-negative integer penalty.
        width: Frame width; equals ``len(penalties)``.
        c: Frame column where the gap block opens.

    Example:
        >>> members = ["CASSLGQAYEQYF", "CASSLGQGYEQYF", "CASSLGQAYEQYF"]
        >>> p = IslandProfile.fit(members)
        >>> p.score(p.consensus())
        0
        >>> p.score("CASSLGQAYEQYF") <= p.score("CASSLGQGYEQYF")
        True
    """

    def __init__(self, penalties: list[dict[str, int]], width: int, c: int) -> None:
        self.penalties = penalties
        self.width = width
        self.c = c

    @classmethod
    def fit(
        cls,
        members: Sequence[str],
        c: int | None = None,
        lam: int = 1000,
        pseudocount: float = 0.5,
        gap: str = "-",
    ) -> IslandProfile:
        """Fit a profile to an island's members.

        Args:
            members: The island. Must be non-empty. The frame width is the longest member.
            c: Frame column for the gap block. ``None`` picks the column minimising summed column
                entropy -- the frame the members themselves prefer. On real islands the mode lands
                at 6, where crystal structures put the block.
            lam: Score resolution. Scores are compared against a control-calibrated cutoff, so any
                monotone rescaling cancels; ``lam`` only controls integer rounding.
            pseudocount: Added to every symbol count, so an unseen residue is expensive but finite.
            gap: The gap symbol used in the frame.

        Returns:
            A fitted :class:`IslandProfile`.

        Raises:
            ValueError: If ``members`` is empty, ``lam`` is negative, ``pseudocount`` is not
                positive, or an explicit ``c`` exceeds the shortest member's length.
        """
        members = list(members)
        if not members:
            raise ValueError("cannot fit a profile to an empty island")
        if lam < 0:
            raise ValueError("lam must be >= 0")
        if pseudocount <= 0:
            raise ValueError("pseudocount must be > 0")

        width = max(len(s) for s in members)
        shortest = min(len(s) for s in members)
        if c is None:
            c = min(range(shortest + 1), key=lambda k: cls._entropy(members, width, k, gap))
        elif not 0 <= c <= shortest:
            raise ValueError(f"frame column {c} outside [0, {shortest}]")

        alpha = _AA + gap
        # Cap a single column so a full-width score can never reach the UNREACHABLE sentinel.
        cap = UNREACHABLE // (width + 1)
        penalties = []
        for j in range(width):
            counts = collections.Counter(embed_in_frame(s, width, c, gap)[j] for s in members)
            denom = sum(counts.values()) + pseudocount * len(alpha)
            probs = {a: (counts.get(a, 0) + pseudocount) / denom for a in alpha}
            p_max = max(probs.values())
            penalties.append(
                {a: min(cap, int(round(lam * math.log(p_max / p)))) for a, p in probs.items()}
            )
        return cls(penalties, width, c)

    @staticmethod
    def _entropy(members: Sequence[str], width: int, c: int, gap: str) -> float:
        total = 0.0
        for j in range(width):
            counts = collections.Counter(embed_in_frame(s, width, c, gap)[j] for s in members)
            n = sum(counts.values())
            total -= sum((v / n) * math.log(v / n) for v in counts.values() if v)
        return total

    def consensus(self, gap: str = "-") -> str:
        """The zero-penalty sequence: each column's most frequent symbol, gaps stripped.

        This is the centre of the ball the profile defines. ``score(consensus()) == 0``.
        """
        out = "".join(min(col, key=col.get) for col in self.penalties)
        return out.replace(gap, "")

    def score(self, seq: str, gap: str = "-") -> int:
        """Penalty of ``seq`` in this island's frame; ``0`` on the consensus.

        A sequence that does not fit the frame -- longer than ``width``, or shorter than ``c`` --
        cannot be embedded and scores :data:`UNREACHABLE`. That is a rejection, not an error: it
        must still count as a scored sequence when a cutoff is calibrated against a control.
        """
        if len(seq) > self.width or self.c > len(seq):
            return UNREACHABLE
        emb = embed_in_frame(seq, self.width, self.c, gap)
        cap = UNREACHABLE // (self.width + 1)
        return sum(self.penalties[j].get(ch, cap) for j, ch in enumerate(emb))

    def score_batch(self, seqs: Iterable[str], gap: str = "-") -> list[int]:
        """:meth:`score` for many sequences. Score the whole control this way, then hand the
        result to :func:`seqtree.thetas_from_scores` for a calibrated cutoff."""
        return [self.score(s, gap) for s in seqs]

    def __repr__(self) -> str:
        return f"IslandProfile(width={self.width}, c={self.c})"


def deletion_variants(q: str, d: int) -> list[tuple[int, str]]:
    """Every contiguous-``d``-deletion variant of ``q``, as ``(block_position, variant)``.

    Variant ``i`` is ``q[:i] + q[i+d:]``; it is exactly the query as seen through a gap block
    opened at position ``i``. ``d == 0`` has no block, so it yields a single identity variant
    (not ``len(q) + 1`` copies of it).

    Example:
        >>> deletion_variants("CAST", 1)
        [(0, 'AST'), (1, 'CST'), (2, 'CAT'), (3, 'CAS')]
        >>> deletion_variants("CAST", 0)
        [(0, 'CAST')]
    """
    if d < 0 or d > len(q):
        raise ValueError(f"cannot delete {d} residues from a length-{len(q)} sequence")
    if d == 0:
        return [(0, q)]
    return [(i, q[:i] + q[i + d:]) for i in range(len(q) - d + 1)]


def _pen_table(matrix: SubstitutionMatrix | None, symbols: str) -> dict[tuple[str, str], int]:
    if matrix is None:
        return {(a, b): int(a != b) for a in symbols for b in symbols}
    return {(a, b): matrix.penalty(a, b) for a in symbols for b in symbols}


def _default_gap_open(matrix: SubstitutionMatrix | None) -> int:
    return 2 * matrix.scale() if matrix is not None else 1


def gapblock_score(
    q: str,
    r: str,
    matrix: SubstitutionMatrix | None = None,
    gap_open: int | None = None,
    gap_extend: int = 1,
    gap_prior: GapPrior | None = None,
    _pen: dict[tuple[str, str], int] | None = None,
) -> tuple[int, int]:
    """Optimal single-gap-block alignment score of ``q`` against ``r``.

    Returns ``(score, block_position)``. ``score`` is a non-negative penalty, zero iff the
    sequences are identical. ``block_position`` indexes the shorter sequence and is
    inclusive at both ends: 0 is a leading block, ``min(m, n)`` a trailing one.

    The gap block sits in whichever sequence is shorter, so this is symmetric in ``q``/``r``.
    Being a strict restriction of affine alignment, the score is always ``>=`` the
    unrestricted Gotoh optimum; on pairs differing by a pure length change the two agree
    exactly, and at a calibrated ``gap_open`` they agree on 90% of pairs that also carry
    substitutions.

    Args:
        q: Query sequence.
        r: Reference sequence.
        matrix: Substitution penalties. ``None`` means unit cost (1 per mismatch).
        gap_open: Cost of opening the block. Defaults to ``2 * matrix.scale()``, or 1 for
            unit cost. Must be ``>= 0``.
        gap_extend: Cost of each additional gap column. Must be ``>= 0``.
        gap_prior: :data:`GapPrior`, added to each candidate position. See
            :func:`central_prior`, :func:`profile_prior`, :func:`frame_prior`. ``None``
            disables it. It applies only when there is a block to place (``d > 0``); otherwise
            ``s(q, q)`` would be non-zero and the score would no longer define a ball.
        _pen: Precomputed penalty lookup, for hot loops.

    Returns:
        ``(score, block_position)``.

    Raises:
        ValueError: If a gap cost is negative.

    Example:
        >>> m = SubstitutionMatrix.blosum62()
        >>> gapblock_score("CASSLGQAYEQYF", "CASSLGQAYEQYF", m)
        (0, 0)
    """
    if gap_open is None:
        gap_open = _default_gap_open(matrix)
    if gap_open < 0 or gap_extend < 0:
        raise ValueError("gap_open and gap_extend must be >= 0")

    m, n = len(q), len(r)
    d = abs(m - n)
    shorter = min(m, n)
    pen = _pen if _pen is not None else _pen_table(matrix, "".join(sorted(set(q + r))))

    # A[i] = penalty of q[:i] vs r[:i] on diagonal 0 (before the block).
    prefix = [0] * (shorter + 1)
    for j in range(shorter):
        prefix[j + 1] = prefix[j] + pen[q[j], r[j]]

    # B[i] = penalty of the tails on diagonal d (after the block). The offset sits on the
    # LONGER sequence's index -- getting this backwards silently misaligns the suffix.
    suffix = [0] * (shorter + 1)
    for j in range(shorter - 1, -1, -1):
        step = pen[q[j + d], r[j]] if m >= n else pen[q[j], r[j + d]]
        suffix[j] = suffix[j + 1] + step

    # No block to place when the lengths match, so no positional cost -- otherwise s(q, q)
    # would pick up the prior's minimum and stop being zero.
    longer = max(m, n)
    prior = gap_prior if (gap_prior is not None and d > 0) else (lambda i, d_, m_: 0)
    best_i, best = 0, None
    for i in range(shorter + 1):
        cand = prefix[i] + suffix[i] + prior(i, d, longer)
        if best is None or cand < best:
            best, best_i = cand, i
    return best + gap_cost(d, gap_open, gap_extend), best_i


def _prior_cube(prior: GapPrior, width: int, lengths=None) -> list[int]:
    """Flatten ``prior`` to ``[m][d][i]`` with stride ``width + 1``, for the C++ kernel.

    Only reachable cells are filled: ``d >= 1`` (the prior never applies to equal lengths) and
    ``i <= m - d`` (the block start indexes the shorter sequence). The rest stay zero and are
    never read. Input lengths restrict callback evaluation to possible full-length pairs;
    the dense native layout is unchanged. None retains the full-width internal oracle.
    """
    w1 = width + 1
    cube = [0] * (w1 * w1 * w1)
    lengths = range(w1) if lengths is None else sorted(set(lengths))
    for row, m in enumerate(lengths):
        for n in reversed(lengths[:row]):
            d = m - n
            base = (m * w1 + d) * w1
            for i in range(n + 1):
                v = int(prior(i, d, m))
                if v < 0:
                    raise ValueError(f"gap_prior({i}, {d}, {m}) = {v} is negative")
                cube[base + i] = v
    return cube


def endpoint_score_matrix(queries, refs, query_penalties, reference_penalties, *,
                          gap_open, gap_extend, gap_prior=None, alphabet="aa", threads=0,
                          query_position_weights=None, reference_position_weights=None):
    """Float64 gap-block scores using two residue-specific endpoint costs per column.

    Each packed float64 row contains a cost for each codec symbol. Optional
    real-valued position profiles multiply their sum by the larger endpoint
    weight. Gap placement and the returned matrix retain full precision.
    """
    from ._core import gapblock_endpoint_matrix
    q, r = list(queries), list(refs)
    lengths = {len(s) for s in q + r}
    width = max(lengths, default=0)
    cube = _prior_cube(gap_prior, width, lengths) if gap_prior is not None else []
    if (query_position_weights is None) != (reference_position_weights is None):
        raise ValueError("supply both position-weight axes together")
    return gapblock_endpoint_matrix(q, r, alphabet, gap_open, gap_extend, cube, width, threads,
                                   query_penalties, reference_penalties,
                                   [] if query_position_weights is None else query_position_weights,
                                   [] if reference_position_weights is None else reference_position_weights)


def score_matrix(
    queries: Sequence[str],
    refs: Sequence[str],
    matrix: SubstitutionMatrix | None = None,
    gap_open: int | None = None,
    gap_extend: int = 1,
    gap_prior: GapPrior | None = None,
    alphabet: str = "aa",
    threads: int = 0,
    position_weights_by_length=None,
    query_group_ids=None, reference_group_ids=None, group_distances=None,
    query_position_weights=None, reference_position_weights=None, feature_offsets=None,
    query_penalties=None, reference_penalties=None,
) -> ScoreMatrix:
    """Gap-block penalty of every query against every reference, in C++ with the GIL released.

    The exhaustive counterpart of :meth:`GapBlockIndex.search`: no budget, no trie, every cell
    scored. This is the shape a prototype-distance embedding wants -- ``n`` clonotypes against a
    few thousand fixed references -- and it is where :func:`gapblock_score` stops being fast
    enough, at roughly 0.4 M pairs/s in Python against ~50 M in the kernel.

    Args:
        queries: Query sequences (the matrix rows).
        refs: Reference sequences (the matrix columns).
        position_weights_by_length: Optional mapping of full sequence lengths to nonnegative
            integer weights. Weights index the longer sequence; both axes must be covered.
            None or an empty mapping preserves unweighted defaults.
        query_position_weights: Optional nonnegative integer rows, one per query and residue.
            Supply with reference_position_weights; incompatible with length profiles.
            Substitutions use max(query_weight, reference_weight) at aligned coordinates.
            Gap costs remain unchanged.
        reference_position_weights: Per-reference rows with the same contract.
        query_group_ids: Optional integer IDs, one per query; supply all group options together.
        reference_group_ids: Optional integer IDs, one per reference.
        group_distances: Nonempty rectangular nonnegative integer penalty table.
            Added to each pair score in the same units; no symmetry/zero diagonal imposed.
        feature_offsets: Optional :class:`PairedFeatureOffsets` descriptor. Adds
            paired-code costs averaged at shared depth, ties-even rounded, then scaled.
        query_penalties, reference_penalties: Optional C-contiguous int32 arrays with one
            row per residue in sequence order and one column per codec symbol. At aligned
            positions (i,j) the substitution charge is the sum of query row i at the
            reference symbol and reference row j at the query symbol. Positional weights
            multiply that sum before gap placement. Supply both arrays together.
        matrix: Substitution penalties; ``None`` means unit cost.
        gap_open: Block-opening cost. Defaults to ``2 * matrix.scale()``. See the module note:
            leaving this at 1 with a real matrix makes gaps ~14x cheaper than substitutions.
        gap_extend: Cost per additional gap column.
        gap_prior: :data:`GapPrior`, materialized once into a lookup cube and then read from C++.
            Evaluated only for unequal input lengths and valid block starts; it must be
            a pure nonnegative function. ``None`` lets the score alone choose the block position.
        alphabet: ``"aa"``, ``"nt"``, or ``"iupac"``. Symbols outside it raise.
        threads: Worker threads; ``0`` means one per core. Rows are disjoint, so this scales.

    Returns:
        A :class:`ScoreMatrix` of shape ``(len(queries), len(refs))``. It holds
        ``4 * len(queries) * len(refs)`` bytes -- 1.2 GB at 100k x 3000 -- so chunk the queries
        if that does not fit. ``numpy.asarray`` wraps it without copying.

    Raises:
        ValueError: If a gap cost is negative, or the prior returns a negative value.

    Example:
        >>> m = SubstitutionMatrix.blosum62()
        >>> sm = score_matrix(["CASSLGQAYEQYF"], ["CASSLGQAYEQYF", "CASSLGAYEQYF"], m)
        >>> sm.shape
        (1, 2)
        >>> sm[0, 0]
        0
    """
    q, r = list(queries), list(refs)
    if gap_open is None:
        gap_open = _default_gap_open(matrix)
    if gap_open < 0 or gap_extend < 0:
        raise ValueError("gap_open and gap_extend must be >= 0")
    lengths = {len(s) for s in q + r}
    width = max(lengths, default=0)
    cube = _prior_cube(gap_prior, width, lengths) if gap_prior is not None else []
    return _gapblock_matrix(q, r, alphabet, matrix, gap_open, gap_extend, cube, width, threads,
                            _position_weights(position_weights_by_length, q, r),
                            *_group_options(query_group_ids, reference_group_ids, group_distances, q, r),
                            *_sequence_weights(query_position_weights, reference_position_weights, position_weights_by_length, q, r), feature_offsets,
                            query_penalties, reference_penalties)


def _batch_integer(value, name, lower=0, upper=(1 << 31) - 1):
    import operator
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        result = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer") from None
    if not lower <= result <= upper:
        raise ValueError(f"{name} must lie in [{lower}, {upper}]")
    return result


def _batch_options(axes, matrix, gap_open, gap_extend, gap_prior, threads):
    go = _batch_integer(_default_gap_open(matrix) if gap_open is None else gap_open, "gap_open")
    ge = _batch_integer(gap_extend, "gap_extend")
    threads = _batch_integer(threads, "threads")
    lengths = {len(s) for axis in axes for s in axis}
    width = max(lengths, default=0)
    cube = _prior_cube(gap_prior, width, lengths) if gap_prior is not None else []
    return go, ge, cube, width, threads


def _group_options(query_ids, reference_ids, distances, queries, refs):
    """Validate one small group table; native preparation rechecks its safety."""
    if query_ids is None and reference_ids is None and distances is None:
        return [], [], []
    if query_ids is None or reference_ids is None or distances is None:
        raise ValueError("query_group_ids, reference_group_ids and group_distances are required together")
    qg = [_batch_integer(v, "query group ID") for v in query_ids]
    rg = [_batch_integer(v, "reference group ID") for v in reference_ids]
    if len(qg) != len(queries) or len(rg) != len(refs):
        raise ValueError("group IDs must match their query/reference axes")
    table = [[_batch_integer(v, "group distance") for v in row] for row in distances]
    if not table or not table[0] or any(len(row) != len(table[0]) for row in table):
        raise ValueError("group distances must be a nonempty rectangular matrix")
    if any(v >= len(table) for v in qg) or any(v >= len(table[0]) for v in rg):
        raise ValueError("group ID outside group distances")
    return qg, rg, table


def _position_weights(weights, *axes):
    """Validated integer tables in the longer-junction frame; never round/truncate."""
    if weights is None:
        return []
    if not hasattr(weights, "items"):
        raise ValueError("position_weights_by_length must map lengths to integer weights")
    tables = {}
    for length, row in weights.items():
        length = _batch_integer(length, "position frame", upper=65535)
        row = list(row)
        if len(row) != length:
            raise ValueError("positional weight length must match its frame")
        tables[length] = [_batch_integer(w, "position weight") for w in row]
    if not tables:
        return []
    for axis in axes:
        for sequence in axis:
            if len(sequence) and len(sequence) not in tables:
                raise ValueError("missing positional weights for an input frame")
    return [tables.get(length, []) for length in range(max(tables) + 1)]


def _sequence_weights(query_weights, reference_weights, by_length, queries, refs):
    """Integer full-coordinate weights; aligned substitutions use the larger weight."""
    if query_weights is None and reference_weights is None:
        return [], []
    if query_weights is None or reference_weights is None:
        raise ValueError("both query and reference positional weights are required")
    if by_length:
        raise ValueError("length and per-input weights cannot be combined")
    def validate(rows, axis):
        rows = [list(row) for row in rows]
        if len(rows) != len(axis) or any(len(row) != len(seq) for row, seq in zip(rows, axis)):
            raise ValueError("per-input weights must match their sequence axis and lengths")
        return [[_batch_integer(value, "position weight") for value in row] for row in rows]
    return validate(query_weights, queries), validate(reference_weights, refs)


def _threshold_rows(thresholds, n_queries, shared_thresholds=False):
    if not isinstance(shared_thresholds, bool):
        raise TypeError("shared_thresholds must be a boolean")
    if shared_thresholds:
        return [[_batch_integer(value, "threshold", -(1 << 31)) for value in thresholds]]
    rows = [list(row) for row in thresholds]
    if len(rows) != n_queries:
        raise ValueError("thresholds must have one row per query")
    return [[_batch_integer(value, "threshold", -(1 << 31)) for value in row] for row in rows]


def topk_batch(queries, refs, k=10, matrix=None, gap_open=None, gap_extend=1,
               gap_prior=None, alphabet="aa", threads=0, exclude_exact=False):
    """Exhaustive single-gap-block top-k penalties, one native batch, GIL released.

    Return one list of ``Hit(ref_id, score)`` per query, ordered by
    ``(score, ref_id)``. At most k reference ROWS survive; repeated reference
    sequences remain distinct rows. Hit edit fields are unset (zero), not an
    alignment decomposition. Empty references yield empty query rows.

    Arguments match :func:`score_matrix`, with positive integer k added. Exact
    exclusion compares case-insensitive alphabet-encoded sequences BEFORE
    selection; a nonidentity zero penalty remains eligible.

    Shared storage holds encoded inputs and the existing optional prior cube.
    Each worker holds O(k + max_sequence_length) scratch; results take O(Q*k),
    never a dense Q*N matrix. This remains exhaustive O(Q*N*sequence_length)
    scoring; no radius predicate, approximation or statistical model is added.
    """
    q, r = list(queries), list(refs)
    k = _batch_integer(k, "k", 1, (1 << 32) - 1)
    go, ge, cube, width, threads = _batch_options((q, r), matrix, gap_open, gap_extend, gap_prior, threads)
    return _gapblock_topk_batch(q, r, k, alphabet, matrix, go, ge, cube, width, threads, exclude_exact)


def count_batch(queries, refs, thresholds, matrix=None, gap_open=None, gap_extend=1,
                gap_prior=None, alphabet="aa", threads=0, exclude_exact=False, position_weights_by_length=None,
                query_group_ids=None, reference_group_ids=None, group_distances=None, linear_mass=False,
                query_position_weights=None, reference_position_weights=None, feature_offsets=None, shared_thresholds=False):
    """Count all reference scores <= each query's requested integer thresholds.

    Optional positional weights and additive group distances match :func:`score_matrix`.
    Exact exclusion remains full encoded identity, irrespective of group distance.
    ``thresholds`` has one row per query; rows may be empty, unsorted or contain
    duplicates. With ``shared_thresholds=True``, supply one flat cutoff list;
    it is validated and sorted once for the entire batch. Return integer counts
    in their original order, including ALL
    score ties. Negative cutoffs count zero. Same scorer/exclusion as
    :func:`topk_batch`; one native batch with O(Q*S) output, no dense score matrix.
    Worker scratch is O(max_sequence_length + maximum_threshold_row_length).
    With ``linear_mass=True``, return ``(counts, masses)`` from the same traversal;
    each mass is ``sum(max(0, threshold - score))`` over nonexcluded references.
    Boundary ties still count but contribute zero mass. Scores are nonnegative;
    integer mass is uint64, with overflow bounds checked before workers. Negative
    and zero thresholds have zero mass. No normalization or statistical model is
    applied; default counts and paired APIs remain unchanged.
    """
    if not isinstance(linear_mass, bool):
        raise TypeError("linear_mass must be a boolean")
    q, r = list(queries), list(refs)
    thresholds = _threshold_rows(thresholds, len(q), shared_thresholds)
    go, ge, cube, width, threads = _batch_options((q, r), matrix, gap_open, gap_extend, gap_prior, threads)
    reduction = _gapblock_count_mass_batch if linear_mass else _gapblock_count_batch
    return reduction(q, r, thresholds, alphabet, matrix, go, ge, cube, width, threads, exclude_exact,
                                 _position_weights(position_weights_by_length, q, r),
                                 *_group_options(query_group_ids, reference_group_ids, group_distances, q, r),
                            *_sequence_weights(query_position_weights, reference_position_weights, position_weights_by_length, q, r), feature_offsets, shared_thresholds)


def group_audit_batch(queries, refs, thresholds, matrix=None, gap_open=None, gap_extend=1,
               gap_prior=None, alphabet="aa", threads=0, exclude_exact=False,
               position_weights_by_length=None,
               query_group_ids=None, reference_group_ids=None, group_distances=None,
               query_position_weights=None, reference_position_weights=None, feature_offsets=None,
               query_partition_ids=None, reference_partition_ids=None):
    """Stream component-ball count, full-score count and bounded nearest in one batch.

    Geometry/offset options match ball_batch. Component excludes the nonnegative
    group offset; full score includes it. For each query threshold, return three
    lists: component count, full count and minimum full score among component hits.
    Empty component balls have nearest=-1. Duplicate references count separately;
    full encoded exact puncturing is identical. Optional nonnegative partition IDs
    restrict each query to references with the same ID. Both arrays are required;
    unmatched partitions return zero counts and nearest=-1. Partition restriction
    precedes scoring and is independent of additive group/feature distances. O(Q) output; no sparse hit objects.
    """
    q, r = list(queries), list(refs)
    thresholds = [_batch_integer(v, "threshold", -(1 << 31)) for v in thresholds]
    if len(thresholds) != len(q):
        raise ValueError("group audit thresholds must have one value per query")
    if (query_partition_ids is None) != (reference_partition_ids is None):
        raise ValueError("both query and reference partition IDs are required")
    qp = [] if query_partition_ids is None else [_batch_integer(v, "query partition ID") for v in query_partition_ids]
    rp = [] if reference_partition_ids is None else [_batch_integer(v, "reference partition ID") for v in reference_partition_ids]
    if query_partition_ids is not None and (len(qp) != len(q) or len(rp) != len(r)):
        raise ValueError("partition IDs must cover every query and reference")
    go, ge, cube, width, threads = _batch_options((q, r), matrix, gap_open, gap_extend, gap_prior, threads)
    return _gapblock_group_audit_batch(q, r, thresholds, alphabet, matrix, go, ge, cube, width,
                               threads, exclude_exact, _position_weights(position_weights_by_length, q, r),
                            *_group_options(query_group_ids, reference_group_ids, group_distances, q, r),
                            *_sequence_weights(query_position_weights, reference_position_weights, position_weights_by_length, q, r), feature_offsets, qp, rp)


def ball_batch(queries, refs, thresholds, matrix=None, gap_open=None, gap_extend=1,
               gap_prior=None, alphabet="aa", threads=0, exclude_exact=False,
               position_weights_by_length=None,
               query_group_ids=None, reference_group_ids=None, group_distances=None,
               query_position_weights=None, reference_position_weights=None, feature_offsets=None):
    """Exhaustive bounded ball rows, reference order, unset edit fields; no Q*N matrix.

    One integer cutoff per query. Negative cutoffs yield empty rows. Optional integer
    positional weights index the longer full sequence, symmetrically, at every length.
    Optional additive group distances match :func:`score_matrix`; exact exclusion
    remains full encoded identity, irrespective of group distance.
    This reduces output memory; it is not a trie-based candidate filter.
    """
    q, r = list(queries), list(refs)
    thresholds = [_batch_integer(v, "threshold", -(1 << 31)) for v in thresholds]
    if len(thresholds) != len(q):
        raise ValueError("ball thresholds must have one value per query")
    go, ge, cube, width, threads = _batch_options((q, r), matrix, gap_open, gap_extend, gap_prior, threads)
    return _gapblock_ball_batch(q, r, thresholds, alphabet, matrix, go, ge, cube, width,
                               threads, exclude_exact, _position_weights(position_weights_by_length, q, r),
                            *_group_options(query_group_ids, reference_group_ids, group_distances, q, r),
                            *_sequence_weights(query_position_weights, reference_position_weights, position_weights_by_length, q, r), feature_offsets)


def paired_topk_batch(queries_a, queries_b, refs_a, refs_b, k=10, matrix=None,
                      gap_open=None, gap_extend=1, gap_prior=None, alphabet="aa",
                      threads=0, exclude_exact=False):
    """Top-k linked two-view rows, ordered by (max(score_a,score_b), ref_id).

    Return one list of ``(ref_id, score_a, score_b)`` tuples per linked query.
    Both query axes and both reference axes must have matching lengths.
    Exclusion removes only rows identical in BOTH views; one-view identities
    remain eligible. Scoring arguments and memory bounds match :func:`topk_batch`.
    No cross-row combinations, payloads or statistical assumptions are introduced.
    """
    qa, qb, ra, rb = map(list, (queries_a, queries_b, refs_a, refs_b))
    if len(qa) != len(qb) or len(ra) != len(rb):
        raise ValueError("paired query/reference axes must agree")
    k = _batch_integer(k, "k", 1, (1 << 32) - 1)
    go, ge, cube, width, threads = _batch_options((qa, qb, ra, rb), matrix, gap_open, gap_extend, gap_prior, threads)
    return _gapblock_paired_topk_batch(qa, qb, ra, rb, k, alphabet, matrix, go, ge, cube, width, threads, exclude_exact)


def paired_count_batch(queries_a, queries_b, refs_a, refs_b, thresholds, matrix=None,
                       gap_open=None, gap_extend=1, gap_prior=None, alphabet="aa",
                       threads=0, exclude_exact=False):
    """Count all linked two-view rows with max(lane penalties) <= each cutoff.

    Shape, threshold order, ties and negative-cutoff semantics match
    :func:`count_batch`; exact exclusion is the both-view predicate described in
    :func:`paired_topk_batch`. One native batch; no dense score matrix.
    """
    qa, qb, ra, rb = map(list, (queries_a, queries_b, refs_a, refs_b))
    if len(qa) != len(qb) or len(ra) != len(rb):
        raise ValueError("paired query/reference axes must agree")
    thresholds = _threshold_rows(thresholds, len(qa))
    go, ge, cube, width, threads = _batch_options((qa, qb, ra, rb), matrix, gap_open, gap_extend, gap_prior, threads)
    return _gapblock_paired_count_batch(qa, qb, ra, rb, thresholds, alphabet, matrix, go, ge, cube, width, threads, exclude_exact)


def paired_sum_count_batch(queries_a, queries_b, refs_a, refs_b, thresholds, matrix=None,
                           gap_open=None, gap_extend=1, gap_prior=None, alphabet="aa",
                           threads=0, exclude_exact=False,
                           position_weights_by_length_alpha=None, position_weights_by_length_beta=None,
                           query_group_ids_alpha=None, query_group_ids_beta=None,
                           reference_group_ids_alpha=None, reference_group_ids_beta=None,
                           group_distances_alpha=None, group_distances_beta=None,
                           query_position_weights_alpha=None, query_position_weights_beta=None,
                           reference_position_weights_alpha=None, reference_position_weights_beta=None,
                           feature_offsets_alpha=None, feature_offsets_beta=None, shared_thresholds=False):
    """Return (counts, linear masses) for linked rows under summed lane distances.

    Shared matrix/gap costs/prior and separate full-coordinate lane weights and
    group tables use the existing kernel. Sum distance is computed in int64;
    thresholds remain int32. Count every score <= cutoff and sum max(0, cutoff
    - score); ties count with zero mass. Negative cutoffs return zero. Preserve
    duplicate reference observations and input threshold order. Exact exclusion
    removes a row only when both encoded full strings match. One GIL-released
    native traversal, O(Q*S) outputs and O(max_length + max_threshold_row) worker
    scratch; no matrix/edges. ``shared_thresholds=True`` accepts one flat cutoff
    list validated and sorted once for all queries. The paired-max API is unchanged.
    """
    qa, qb, ra, rb = map(list, (queries_a, queries_b, refs_a, refs_b))
    if len(qa) != len(qb) or len(ra) != len(rb):
        raise ValueError("paired query/reference axes must agree")
    thresholds = _threshold_rows(thresholds, len(qa), shared_thresholds)
    go, ge, cube, width, threads = _batch_options((qa, qb, ra, rb), matrix, gap_open, gap_extend, gap_prior, threads)
    ag = _group_options(query_group_ids_alpha, reference_group_ids_alpha, group_distances_alpha, qa, ra)
    bg = _group_options(query_group_ids_beta, reference_group_ids_beta, group_distances_beta, qb, rb)
    aw = _sequence_weights(query_position_weights_alpha, reference_position_weights_alpha, position_weights_by_length_alpha, qa, ra)
    bw = _sequence_weights(query_position_weights_beta, reference_position_weights_beta, position_weights_by_length_beta, qb, rb)
    return _gapblock_paired_sum_count_batch(qa, qb, ra, rb, thresholds, alphabet, matrix, go, ge,
        cube, width, threads, exclude_exact,
        _position_weights(position_weights_by_length_alpha, qa, ra),
        _position_weights(position_weights_by_length_beta, qb, rb),
        ag[0], bg[0], ag[1], bg[1], ag[2], bg[2],
        aw[0], bw[0], aw[1], bw[1], feature_offsets_alpha, feature_offsets_beta, shared_thresholds)


def _grouped_metadata(q, r, thresholds, reference_target_offsets, reference_target_ids,
                      target_peptide_ids, reference_exclusive_peptide_ids,
                      query_gene_ids, reference_gene_ids, chunk_size):
    cuts = [_batch_integer(v, "threshold", -(1 << 31)) for v in thresholds]
    offsets = [_batch_integer(v, "target offset", upper=(1 << 32)-1) for v in reference_target_offsets]
    labels = [_batch_integer(v, "target ID", upper=(1 << 32)-1) for v in reference_target_ids]
    peptides = [_batch_integer(v, "peptide ID") for v in target_peptide_ids]
    exclusive = [_batch_integer(v, "exclusive peptide ID", -1) for v in reference_exclusive_peptide_ids]
    qgenes = [_batch_integer(v, "query gene ID") for v in query_gene_ids]
    rgenes = [_batch_integer(v, "reference gene ID") for v in reference_gene_ids]
    chunk_size = _batch_integer(chunk_size, "chunk_size", 1)
    return cuts, offsets, labels, peptides, exclusive, qgenes, rgenes, chunk_size


def _withheld_metadata(q, query_withheld_peptide_ids, reference_peptide_offsets, reference_peptide_ids):
    if query_withheld_peptide_ids is None:
        if reference_peptide_offsets is not None or reference_peptide_ids is not None:
            raise ValueError("reference peptide memberships require query withheld peptide IDs")
        return None, [], []
    if reference_peptide_offsets is None or reference_peptide_ids is None:
        raise ValueError("withheld peptide IDs require full reference peptide CSR")
    withheld = [_batch_integer(v, "withheld peptide ID", -1) for v in query_withheld_peptide_ids]
    offsets = [_batch_integer(v, "peptide offset", upper=(1 << 32)-1) for v in reference_peptide_offsets]
    peptides = [_batch_integer(v, "reference peptide ID") for v in reference_peptide_ids]
    if len(withheld) != len(q):
        raise ValueError("withheld peptide IDs must match query axis")
    return withheld, offsets, peptides


def _additional_geometry(geometry, features):
    if features is None:
        return
    terms = list(features)
    if any(not isinstance(term, PairedFeatureOffsets) for term in terms):
        raise ValueError("additional_feature_offsets must contain PairedFeatureOffsets")
    if terms:
        if not hasattr(geometry, "additional_features"):
            raise RuntimeError("additional factored offsets require native additional_features support")
        geometry.additional_features = terms


def _lane_prior(geometry, prior, width, queries, refs):
    if prior is not None:
        if not hasattr(geometry, "gap_prior"):
            raise RuntimeError("lane priors require native grouped gap_prior support")
        geometry.gap_prior = _prior_cube(prior, width, {len(s) for s in queries + refs})


def _alignment_options(geometry, q, r, mode, scale, left, right, matrix, prior,
                       *weights):
    if mode not in ("gapblock", "global", "local"):
        raise ValueError("alignment_mode must be gapblock, global or local")
    scale = _batch_integer(scale, "alignment scale", 1)
    left = _batch_integer(left, "trim_left")
    right = _batch_integer(right, "trim_right")
    if mode == "gapblock":
        if scale != 1 or left or right:
            raise ValueError("alignment scale/trims require global or local mode")
        return
    if matrix is None:
        raise ValueError("affine alignment requires a similarity matrix")
    if prior is not None or any(w is not None for w in weights):
        raise ValueError("affine alignment does not accept position weights or gap prior")
    if any(left + right > len(sequence) for axis in (q, r) for sequence in axis):
        raise ValueError("alignment trims exceed sequence length")
    if not hasattr(geometry, "alignment_mode"):
        raise RuntimeError("affine grouped scoring requires native alignment_mode support")
    geometry.alignment_mode = mode
    geometry.alignment_scale = scale
    geometry.trim_left = left
    geometry.trim_right = right


def _grouped_geometry(q, r, weights, query_groups, reference_groups, distances,
                      query_weights, reference_weights, features, score_quantum=1):
    quantum = _batch_integer(score_quantum, "score quantum", 1)
    geometry = _GroupedGeometry()
    if quantum != 1:
        if not hasattr(geometry, "score_quantum"):
            raise RuntimeError("alignment quantization requires native score_quantum support")
        geometry.score_quantum = quantum
    geometry.weights = _position_weights(weights, q, r)
    geometry.query_groups, geometry.reference_groups, geometry.group_distances = _group_options(
        query_groups, reference_groups, distances, q, r)
    geometry.query_weights, geometry.reference_weights = _sequence_weights(
        query_weights, reference_weights, weights, q, r)
    if features is not None:
        geometry.features = features
    return geometry


def grouped_count_batch(queries, refs, thresholds, *, reference_target_offsets,
        reference_target_ids, target_peptide_ids, reference_exclusive_peptide_ids,
        query_gene_ids, reference_gene_ids, chunk_size=64, matrix=None, gap_open=None,
        gap_extend=1, gap_prior=None, alphabet="aa", threads=0, exclude_exact=False,
        position_weights_by_length=None, query_group_ids=None, reference_group_ids=None,
        group_distances=None, query_position_weights=None, reference_position_weights=None,
        feature_offsets=None, query_withheld_peptide_ids=None,
        reference_peptide_offsets=None, reference_peptide_ids=None, score_quantum=1,
        alignment_mode="gapblock", alignment_scale=1, trim_left=0, trim_right=0,
        additional_feature_offsets=None, return_hits=False, query_target_ids=None,
        query_reference_ids=None, max_hit_bytes=64*1024*1024):
    """Yield bounded label curves from one immutable prepared scoring population.

    ``return_hits=True`` instead yields ``chunk.hits[H,3]`` read-only uint32 rows
    (global query index, reference index, raw distance) at thresholds[-1], ordered
    by query then reference; counts/sizes/exact_counts are empty. Requires one
    query_target_ids entry per query and scans only that target's CSR references.
    Optional query_reference_ids keeps reference indices strictly greater than
    each query's supplied index (-1 keeps all). Exact exclusion still compares
    full sequences. Supports the single non-withheld population API only.
    max_hit_bytes bounds actual hit output per chunk (default64MiB); exceeding it
    raises without dropping hits. Row assembly plus final output temporarily uses
    at most roughly three times that cap, excluding inputs and worker DP scratch.

    ``alignment_mode`` defaults to gapblock. Global/local reuse the existing affine
    similarity recurrence and require a raw similarity matrix. For trimmed sequences
    q/r, junction distance is alignment_scale * max(0, sum(diag(q)) + sum(diag(r))
    - 2*similarity(q,r)), using raw diagonal sums rather than self-alignment scores.
    Nonnegative trim_left/trim_right remove residues for scoring only; exact
    exclusion and offsets retain full input identities. Gap costs are raw similarity
    magnitudes in these modes. Position weights and gap_prior are rejected.
    Paired lanes compute distances independently before summation. Scratch rows are
    reused per worker; no dense query/reference score matrix is produced.

    ``additional_feature_offsets`` is an optional iterable of PairedFeatureOffsets.
    Every term is independently ties-even rounded/scaled, then added to the primary
    feature and group offsets. All descriptors are snapshotted/validated once.
    Combined score/offset bounds must fit int32 per lane. In the paired API, use
    additional_feature_offsets_alpha/beta; gap_prior_alpha/beta independently
    override the shared gap_prior. None inherits the shared prior for that lane.

    ``score_quantum`` is a positive int32. Floor the raw alignment score to a
    multiple of this quantum before adding group/feature offsets. Default1 leaves
    every score unchanged. Paired lanes floor independently before their sum.
    This option applies only to grouped APIs.

    Cutoffs are one strictly increasing flat integer list. References are a caller's
    deduplicated search-key axis; CSR offsets/IDs assign each key to zero or more
    target IDs. Per-reference exclusive peptide IDs come from the full label set,
    with -1 for shared/unselected labels; target_peptide_ids maps each target.
    Canonical gene IDs define the auxiliary same-gene subset independently of
    allele costs. Channels are whole, targets, same-gene targets, exclusive peptides.
    Each chunk owns read-only uint32 buffers: counts[C,1+2*T+P,K], sizes[C,1+2*T+P],
    exact_counts[C,T], with start/stop query offsets. numpy.asarray is zero-copy;
    no NumPy import/dependency is required. Exact counts retain raw multiplicity;
    exclude_exact masks hit curves by full sequence identity; model population sizes remain fixed.
    Optional query_withheld_peptide_ids is one ID/query (-1 means none) and
    requires full reference_peptide_offsets/reference_peptide_ids CSR. Each sorted
    unique row includes all raw peptide labels, including sparse/unselected IDs in
    the target_peptide_ids namespace. Extra IDs beyond output peptide channels are
    valid. Selected target parents and static exclusives must agree with full CSR.
    Withholding removes every membership of that peptide, drops keys with no
    survivors, and recomputes exclusive surviving peptides before exact exclusion.
    Raw exact counts include only surviving targets. Full CSR without query IDs is
    rejected; None preserves the existing traversal. Encoding/geometry validation
    occurs once; each query/reference is scored once
    under the existing kernel, with GIL-released bounded workers. Memory is bounded
    by chunk_size, labels and cutoffs, never Q*labels. Retained chunks own their data.
    """
    q, r = list(queries), list(refs)
    metadata = _grouped_metadata(q, r, thresholds, reference_target_offsets,
        reference_target_ids, target_peptide_ids, reference_exclusive_peptide_ids,
        query_gene_ids, reference_gene_ids, chunk_size)
    go, ge, cube, width, threads = _batch_options((q, r), matrix, gap_open, gap_extend, gap_prior, threads)
    geometry = _grouped_geometry(q, r, position_weights_by_length, query_group_ids,
        reference_group_ids, group_distances, query_position_weights, reference_position_weights, feature_offsets, score_quantum)
    if return_hits or query_target_ids is not None or query_reference_ids is not None:
        if not hasattr(geometry, "return_hits"):
            raise RuntimeError("sparse hits require native return_hits support")
        geometry.return_hits = bool(return_hits)
        geometry.max_hit_bytes = _batch_integer(max_hit_bytes, "max_hit_bytes", 12)
        if query_target_ids is not None:
            geometry.query_target_ids = [_batch_integer(x, "query target ID", 0) for x in query_target_ids]
        if query_reference_ids is not None:
            geometry.query_reference_ids = [_batch_integer(x, "query reference ID", -1) for x in query_reference_ids]
    _additional_geometry(geometry, additional_feature_offsets)
    _alignment_options(geometry, q, r, alignment_mode, alignment_scale, trim_left, trim_right,
        matrix, gap_prior, position_weights_by_length, query_position_weights, reference_position_weights)
    withheld = _withheld_metadata(q, query_withheld_peptide_ids,
                                 reference_peptide_offsets, reference_peptide_ids)
    return _gapblock_grouped_count_batch(q, r, *metadata, alphabet, matrix, go, ge, cube, width,
                                       threads, exclude_exact, geometry,
                                       query_withheld_peptide_ids=withheld[0],
                                       reference_peptide_offsets=withheld[1],reference_peptide_ids=withheld[2])


def grouped_paired_sum_count_batch(queries_a, queries_b, refs_a, refs_b, thresholds, *,
        reference_target_offsets, reference_target_ids, target_peptide_ids,
        reference_exclusive_peptide_ids, query_gene_ids, reference_gene_ids,
        chunk_size=64, matrix=None, gap_open=None, gap_extend=1, gap_prior=None,
        alphabet="aa", threads=0, exclude_exact=False,
        position_weights_by_length_alpha=None, position_weights_by_length_beta=None,
        query_group_ids_alpha=None, query_group_ids_beta=None,
        reference_group_ids_alpha=None, reference_group_ids_beta=None,
        group_distances_alpha=None, group_distances_beta=None,
        query_position_weights_alpha=None, query_position_weights_beta=None,
        reference_position_weights_alpha=None, reference_position_weights_beta=None,
        feature_offsets_alpha=None, feature_offsets_beta=None,
        query_withheld_peptide_ids=None, reference_peptide_offsets=None, reference_peptide_ids=None, score_quantum_alpha=1, score_quantum_beta=1,
        alignment_mode="gapblock", alignment_scale=1, trim_left=0, trim_right=0,
        additional_feature_offsets_alpha=None, additional_feature_offsets_beta=None,
        gap_prior_alpha=None, gap_prior_beta=None):
    """Grouped buffers under existing linked sum geometry; see grouped_count_batch.

    Composite full-key exclusion requires both lanes equal. Canonical paired gene
    identities are caller-encoded tuple IDs, with equality requiring both genes.
    Shared matrix/prior and lane-specific weights/group/feature offsets retain the
    paired_sum_count_batch geometry. Counts, sizes and raw exact counts use uint32.
    """
    qa, qb, ra, rb = map(list, (queries_a, queries_b, refs_a, refs_b))
    if len(qa) != len(qb) or len(ra) != len(rb):
        raise ValueError("paired query/reference axes must agree")
    metadata = _grouped_metadata(qa, ra, thresholds, reference_target_offsets,
        reference_target_ids, target_peptide_ids, reference_exclusive_peptide_ids,
        query_gene_ids, reference_gene_ids, chunk_size)
    go, ge, cube, width, threads = _batch_options((qa, qb, ra, rb), matrix, gap_open, gap_extend, gap_prior, threads)
    alpha = _grouped_geometry(qa, ra, position_weights_by_length_alpha, query_group_ids_alpha,
        reference_group_ids_alpha, group_distances_alpha, query_position_weights_alpha,
        reference_position_weights_alpha, feature_offsets_alpha, score_quantum_alpha)
    beta = _grouped_geometry(qb, rb, position_weights_by_length_beta, query_group_ids_beta,
        reference_group_ids_beta, group_distances_beta, query_position_weights_beta,
        reference_position_weights_beta, feature_offsets_beta, score_quantum_beta)
    _additional_geometry(alpha, additional_feature_offsets_alpha)
    _additional_geometry(beta, additional_feature_offsets_beta)
    _lane_prior(alpha, gap_prior_alpha, width, qa, ra)
    _lane_prior(beta, gap_prior_beta, width, qb, rb)
    _alignment_options(alpha, qa, ra, alignment_mode, alignment_scale, trim_left, trim_right,
        matrix, gap_prior if gap_prior_alpha is None else gap_prior_alpha, position_weights_by_length_alpha, query_position_weights_alpha,
        reference_position_weights_alpha)
    _alignment_options(beta, qb, rb, alignment_mode, alignment_scale, trim_left, trim_right,
        matrix, gap_prior if gap_prior_beta is None else gap_prior_beta, position_weights_by_length_beta, query_position_weights_beta,
        reference_position_weights_beta)
    withheld = _withheld_metadata(qa, query_withheld_peptide_ids,
                                 reference_peptide_offsets, reference_peptide_ids)
    return _gapblock_grouped_count_batch(qa, ra, *metadata, alphabet, matrix, go, ge, cube, width,
                                       threads, exclude_exact, alpha, beta, qb, rb,
                                       query_withheld_peptide_ids=withheld[0],
                                       reference_peptide_offsets=withheld[1],reference_peptide_ids=withheld[2])


class GapBlockIndex:
    """Search a reference set under the single-gap-block model, reusing the Hamming engine.

    Refs *shorter* than the query are reached by Hamming-matching the query's deletion
    variants against the ordinary index (the Hamming path only ever terminates on refs of
    the query's length, so no length partitioning is needed). Refs *longer* than the query
    are reached by pre-indexing the refs' own deletion variants, one auxiliary index per
    block length.

    Building costs ``O(d_max * total_residues)`` extra index entries -- roughly 14x the base
    index for CDR3 at ``d_max=1``. Build once, query many.

    Profiled over the bundled 250k control at ``d_max=3``: 91% of query time is the *first*
    branch (the query's own deletion variants against the base index) and only 9% the auxiliary
    indices, despite those holding 9.8M entries. Netting the prior out of each variant's budget
    already cuts that branch from ~15 sub-searches per query to 2.5. Deduplicating variants
    would touch 7-10% of them before pruning and fewer after, and bucketing the auxiliary
    indices by reference length saves no memory -- neither is worth the code.
    """

    def __init__(self, refs: Iterable[str], alphabet: str = "aa", d_max: int = 1):
        if d_max < 0:
            raise ValueError("d_max must be >= 0")
        self.refs = list(refs)
        self.d_max = d_max
        self.alphabet = alphabet
        self._base = Index.build(list(self.refs), alphabet)
        # For each d >= 1: an index over every d-deletion variant of every ref, plus the
        # (ref_id, block_position) each variant came from.
        self._var: dict[int, tuple[Index, list[tuple[int, int]]]] = {}
        for d in range(1, d_max + 1):
            variants: list[str] = []
            owner: list[tuple[int, int]] = []
            for rid, r in enumerate(self.refs):
                if len(r) < d:
                    continue
                for i, v in deletion_variants(r, d):
                    variants.append(v)
                    owner.append((rid, i))
            self._var[d] = (Index.build(variants, alphabet), owner) if variants else (None, [])

    def __len__(self) -> int:
        return len(self.refs)

    def search(
        self,
        query: str,
        max_penalty: int,
        matrix: SubstitutionMatrix | None = None,
        gap_open: int | None = None,
        gap_extend: int = 1,
        gap_prior: GapPrior | None = None,
    ) -> list[tuple[int, int, int, int]]:
        """All refs within ``max_penalty`` under the gap-block score.

        Returns ``(ref_id, score, block_length, block_position)`` per ref, best score kept,
        sorted by ascending score. ``block_position`` indexes the shorter of the two.
        """
        if gap_open is None:
            gap_open = _default_gap_open(matrix)
        if max_penalty < 0:
            raise ValueError("max_penalty must be >= 0")
        zero: GapPrior = lambda i, d, m: 0  # noqa: E731
        mat = matrix if matrix is not None else ""
        best: dict[int, tuple[int, int, int]] = {}

        def offer(rid: int, score: int, d: int, i: int) -> None:
            if score <= max_penalty and (rid not in best or score < best[rid][0]):
                best[rid] = (score, d, i)

        for d in range(0, self.d_max + 1):
            g = gap_cost(d, gap_open, gap_extend)
            budget = max_penalty - g
            if budget < 0:
                continue
            prior = gap_prior if (gap_prior is not None and d > 0) else zero

            # Refs shorter than the query (the block sits in the query, the longer sequence):
            # delete d from the query.
            if d <= len(query):
                for i, qv in deletion_variants(query, d):
                    extra = prior(i, d, len(query))
                    if budget - extra < 0:
                        continue
                    for h in self._base.search(qv, self._params(budget - extra, matrix=mat, qlen=len(qv))):
                        offer(h.ref_id, h.score + g + extra, d, i)

            # Refs longer than the query (the block sits in the ref, of length len(query) + d):
            # the refs' variants were pre-deleted, so match the full query against them.
            if d >= 1:
                idx, owner = self._var[d]
                if idx is None:
                    continue
                for h in idx.search(query, self._params(budget, matrix=mat, qlen=len(query))):
                    rid, i = owner[h.ref_id]
                    offer(rid, h.score + g + prior(i, d, len(query) + d), d, i)

        return sorted(((rid, s, d, i) for rid, (s, d, i) in best.items()), key=lambda t: (t[1], t[0]))

    @staticmethod
    def _params(budget: int, matrix, qlen: int) -> SearchParams:
        # budget == 0 must mean "exact only". Passing max_penalty=0 would instead be read as
        # "no explicit budget" and, in matrix mode, resolve to an unbounded ball -- so cap the
        # substitution count to 0 in that case and let the caps do the work.
        if budget <= 0:
            return SearchParams(max_subs=0, matrix=matrix, engine="seqtm")
        return SearchParams(max_subs=qlen, max_penalty=budget, matrix=matrix, engine="seqtm")
