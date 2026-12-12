# Changelog

All notable changes to `seqtree`. Dates are release dates. From 1.0.0 the project follows semantic
versioning: breaking changes need a **major** bump.

## 1.6.0

- Let ranked targets share a control pool. Pass the pool once in `controls`, one
  `control_groups` index per target, and in `control_excluded` the positions inside the
  pool that the target does not compete against. A control aggregate counts pool keys at
  or inside each radius, so it decomposes into the shared count less the excluded keys:
  one scan of a pool now serves every target drawing on it, and the numbers are identical
  to describing each target its own pool. Shared pools take no per-pool weights, and a
  tapered control mass keeps the per-target path.

## 1.5.2

- `SubstitutionMatrix.with_penalties(grid)` sets search penalties independently of the raw alignment similarities and preserves the original matrix.

## 1.5.1

- Add batched float64 gap-block scoring with residue-specific endpoint costs
  and position weights. The endpoint scorer preserves fractional costs through
  gap placement and returns floating-point distances.

## Unreleased

## 1.5.0

- Apply pool-specific exact-hit masks within fixed ranked target and control pools.
- Provide bounded control rank bins for callers that preserve their existing weighted reductions.

## 1.4.0

- Add a native grouped ranked-neighborhood reducer with tie-inclusive radii,
  fixed target and competitor pools, optional weights, and bounded output.

## 1.3.4

- Clamp oversized CPU/thread requests to the available budget instead of aborting.
  Preserve automatic selection, explicit smaller budgets and bounded native workers.

## 1.3.3

- Cap automatic native CPU budgets at 16 allocated CPUs; preserve larger explicit
  requests within the allocation and serial inner kernels in sample workers.

- Reject unknown setup flags before creating an environment or installing packages.
- Keep native bindings in the reviewed nanobind 2.x range.
- Build documentation from declared extras on master/dev and pull requests;
  deploy master only, without development builds cancelling release documentation.

## [1.3.1] — 2026-10-19

### Changed

- Gap-prior lookup preparation evaluates pure callbacks only for input lengths,
  avoiding cubic callback work for absent lengths while preserving exact scores,
  count reductions and lane-specific priors. Equal-length/empty axes do not
  evaluate unused priors. The dense native lookup layout is unchanged.

## [1.3.0] — 2026-10-19

### Added

- Bounded complete-query hit consumers for single and coordinated two-index
  searches, with owned numeric buffers, explicit byte budgets and worker cleanup.
- Optional empty query axes in coordinated search retain original query offsets
  and supported marginal evidence without creating a query for the missing axis.

## [1.2.0] — 2026-10-17

### Fixed

- Exact exclusion masks matching hits without shrinking model populations or
  supplied annotation counters, including withheld-label models.

### Added

- Fixed query/reference partitions for native group audits.
- Bounded sparse grouped radius-hit output with deterministic ordering and explicit memory-cap failures.
- Optional grouped geometry compatible with the supported nanobind 2.5 floor.

- Generic float64 global-alignment target maxima with numeric annotation CSR,
  group offsets, explicit matrix symbols and independent candidate edit budgets.
- Optional aggregate insertion/deletion limits for batched edit histograms;
  omitted and redundant limits preserve the existing count paths.

## [1.1.0] — 2026-10-11

### Added

- Native batched edit-count histograms, with an exact bit-vector fast path for bounded unit-cost searches.
- Gap-block length profiles and symmetric per-input positional weights, optional group penalties,
  exhaustive balls, linked sum-distance counts, integer linear mass, and streaming group audits.
- TextIndex E-values and per-query mismatch cutoffs using distinct-record counts, with native
  reduction of repeated offsets and rejection of truncated results.

### Fixed

- Stable small Poisson tails and tiny expectation probabilities.
- Shared native batches respect detected CPU allocations and reject oversubscribed
  worker counts; serial budgets execute inline and all pools close before returning.
- Setup combines requested test and benchmark extras and propagates installation errors.
- Local agent instructions, planning notes and scratch scripts are excluded from distributions.

### API details

- **E-values for substring hits.** `text_evalues` and `text_threshold_for_evalue`
  calibrate a `TextIndex` hit against a background text, the way `evalues` already
  does for an `Index`:

  ```python
  proteome = seqtree.TextIndex.build(records, "aa", k=5)
  decoy    = seqtree.TextIndex.build(shuffled, "aa", k=5)
  for q, r in zip(peptides, seqtree.text_evalues(proteome, decoy, peptides, max_subs=2)):
      if r["p_enrichment"] < 0.01:
          ...
  ```

  The arithmetic is `evalue.evalue_result` unchanged; what is specific to text search
  is two counting choices. **Counts are per distinct record, not per
  offset**: one query typically hits a record at several overlapping offsets, those
  events are strongly dependent, and counting them separately gives the
  over-dispersed compound-Poisson count `appendix/evalue.tex` collapses away by
  counting unique clonotypes rather than reads. `N` and `M` are `num_refs`. **The ball
  is `max_subs`, never `TextResult.score`**: that score is a similarity, `0` at an
  exact match and more negative for a worse one, the opposite sign to the
  non-negative penalty `thetas_from_scores` inverts; `n_subs` is non-negative,
  integer and monotone in the scope, so it nests the way the proof requires.

  Two limits, both refusals rather than partial answers. A search whose hits were
  capped by `max_hits` raises, because a truncated count is a floor and an E-value
  computed from it is simply wrong. And there is no `load_control` for texts: the
  background must be composition- and length-matched to the target, that assumption
  is what the whole calibration rests on, and nothing in the library can check it, so
  it stays the caller's explicit choice.

- **Bounded exhaustive gapblock reductions.** `topk_batch` keeps
  stable `(score, ref_id)` top-k rows without a dense score matrix; `count_batch`
  counts all ties at arbitrary per-query thresholds. Linked two-view variants use
  the maximum lane penalty and preserve both lane scores. Exact identity exclusion
  precedes selection and removes only both-view identity for linked inputs.
  `Index.ref_seqs()` retrieves stored reference strings in ID order in one native
  call. All scoring reuses the existing single-gap-block cell; no calibration,
  domain payload or runtime dependency is introduced.

- **`TextIndex` searches with insertions and deletions.** `search_batch` takes `max_indels`
  alongside `max_subs`, capped independently — `max_subs=2, max_indels=1` accepts two
  substitutions *and* one gap, not three edits of any kind.

  ```python
  res = ix.search_batch(peptides, max_subs=1, max_indels=1, threads=0)
  h = res[0][0]
  ix.ref_seq(h.ref_id)[h.offset : h.offset + h.length]   # the matched text
  h.n_subs, h.n_ins, h.n_dels
  ```

  **The index, the build and the probe enumeration are unchanged.** With
  `b = max_subs + max_indels + 1` disjoint blocks the total edit count cannot reach the block
  count, so the same pigeonhole argument still leaves a **zero-error** block — and a zero-error
  block matches the text exactly whether or not the occurrence carries gaps, so the existing
  exact seed lookup finds it. Verified before any of this was written: 2,800 planted
  occurrences with random insertions and deletions, **recall 1.000** from the unmodified exact
  lookup.

  What changes is verification. A seed no longer pins the start — the prefix before the block
  may have gained or lost up to `max_indels` residues — so every start in
  `[pos - base - max_indels, pos - base + max_indels]` is aligned by a banded DP over the states
  `(query position, net offset, indels spent)`. An alignment must begin and end on an aligned
  pair: a gap at either edge would stretch the reported interval over a residue that matches
  nothing, and a leading gap is the same occurrence starting one residue over, so allowing it
  would report one match several times.

  `TextHit` gains `n_ins`, `n_dels` and **`length`** — a gapped match is no longer `len(query)`
  residues wide, and `length` is `len(query) + n_dels - n_ins`. `TextResult.arrays()` gains the
  three matching columns.

  Two limits, both refusals rather than partial answers. Every seed block must be exact, so a
  query must be at least `(max_subs + max_indels + 1) * k` long — at `k = 4` with
  `max_subs=1, max_indels=1` that is 12 residues — and a shorter one raises with the bound in
  the message. And `mismatches` is empty on this path, with `matrix=` ignored: recovering which
  columns were substituted needs an alignment traceback the verifier does not keep.

  Measured on a synthetic 5,000,000-residue corpus at `k = 4`, one thread, against the same
  queries with `max_indels = 0`:

  | query length | `max_subs` | ms/query, no indels | ms/query, `max_indels=1` |
  |--:|--:|--:|--:|
  | 16 | 1 | 0.001 | 0.028 |
  | 16 | 2 | 0.001 | 0.043 |
  | 20 | 3 | 0.002 | 0.065 |
  | 24 | 3 | 0.002 | 0.067 |

  25–37× an ungapped search at the same length and `max_subs`, and still under 0.1 ms/query.
  An early exit when every banded state has already breached a cap is worth 2.5–3× of that; the
  DP was otherwise walking all L rows on candidates the Hamming path rejects after two residues.

  Completeness is held to the same standard as the substitution path: **set equality against an
  independent brute force**, over `k` ∈ {3, 4, 5} × `max_subs` 0–3 × `max_indels` 1–2,
  **6,732 occurrences, zero missing and zero extra**. `max_indels=0` is byte-identical to the
  previous substitution path, hit for hit, and pays none of the cost.

## [1.0.1] — 2026-10-09

### Fixed

- A one-thread batch executes on the calling thread instead of launching a worker.
- Worker scratch-allocation exceptions propagate to the caller rather than terminating the process.
- A partially started worker pool joins its running workers if thread creation fails.

## [1.0.0] — 2026-09-06

### Added

- **`TextIndex` — exact k-mismatch search over a concatenated reference text, with one index
  for every query length.** `Index` builds a trie over reference *strings*, so asking a text
  question with it means enumerating every length-`L` window of the text as its own string —
  and again for every distinct query length. The human proteome has **68,389,335** nine-mer
  windows, so one such index costs several gigabytes; a query set spanning **45 distinct
  lengths** costs 45 of them. That is what ran **> 2 h 10 m without finishing** and filled
  **225 GB** of index cache downstream. `TextIndex` keys on a k-mer seed table over the flat
  text, so **`k` belongs to the index, not to the query**: one build answers every length and
  every `max_subs`.

  ```python
  ix  = TextIndex.build(records, alphabet="aa", k=4, group_ids=gene_id_per_record)
  res = ix.search_batch(peptides, max_subs=2, best_only=True, group_by=True, threads=0)
  ```

  **One search scheme**, not a special case per query shape. Split the query into
  `b = min(max_subs + 1, L // k)` disjoint blocks of width `L // b >= k`, and probe block `j`'s
  leading k-mer at radius `c_j` — every k-mer within `c_j` substitutions of it. That is
  **lossless exactly when `sum(c_j) >= max_subs - b + 1`**: the lightest error vector that could
  evade every block is `e_j = c_j + 1`, of weight `sum(c_j) + b`, so nothing within `max_subs`
  can hide below that threshold. Probing at radius `c` costs `N(c) = sum(C(k,i)(A-1)^i, i <= c)`,
  whose increments climb steeply and are the same for every block, so the cheapest legal scheme
  takes as many blocks as fit and spreads `r = max(0, max_subs - b + 1)` budget units evenly.
  `b = max_subs + 1` recovers plain pigeonhole (one exact seed per error) and `b = 1` a single
  substitution ball over `q[0:k]`; **the useful schemes are in between**, which is where short
  queries live: at `L = 8, max_subs = 2, k = 4` two disjoint 4-mers fit, so `c = (0, 1)` probes
  **94** variants where a one-block ball probes **3,267**.

  Two details are not incidental. Spare budget units go on the **last** blocks, worth a further
  **1.4x**: a candidate already matches its own block's k-mer, so left-to-right verification
  meets the unconstrained prefix first and rejects after a residue or two — and the high-budget
  block contributes nearly all the candidates. And a start that two blocks both reach is
  returned **once**, emitted by the lowest-indexed block that could have produced it, a test read
  straight off the mismatch positions verification has already computed — so deduplication needs
  no sort and no hash set, which also removed the candidate sort from the all-exact path.

  The framing is the search scheme of Kianfar, Pockrandt, Torkamandi, Luo & Reinert,
  *Optimum Search Schemes for Approximate String Matching Using Bidirectional FM-Index*,
  [arXiv:1711.02035](https://doi.org/10.48550/arXiv.1711.02035). Only the partition-and-budget
  half transfers: a direct-addressed seed table has no bidirectional extension, so there is no
  search *order* to optimise over.

  **None of this is a heuristic**, and that is checked rather than asserted: `tests/cpp/
  test_text_index.cpp` compares against an independent brute-force scan over query length 6–30
  × `max_subs` 0–3 × `k` ∈ {3, 4, 5}, requiring **set equality** of `(ref_id, offset, n_subs)`
  *and* of the mismatch detail — not merely that hits were found — plus a case straddling every
  block boundary, and a separate case asserting the answer is *identical* across `k`, so a
  dispatch bug cannot pass by agreeing with itself. `bench/bench_text_index.py` repeats the
  `k`-invariance check on the real proteomes, where hit counts match cell for cell. A missed hit
  does not degrade the caller's answer, it changes it, from ambiguous to confidently wrong.

  Measured on the human proteome (UP000005640, 147,506 records / **69,578,135 residues**), one
  thread, Apple M-series, `bench/bench_text_index.py`. The last column is the two-path dispatch
  this scheme replaced, on the same benchmark:

  | `L` | `max_subs` | `k = 4` | `k = 5` | two-path dispatch |
  |--:|--:|--:|--:|--:|
  | 8 | 2 | **1.468** | 4.694 | 34.505 |
  | 9 | 2 | **1.334** | 4.526 | 35.453 |
  | 10 | 2 | 1.298 | **0.129** | 40.940 |
  | 11 | 2 | 1.138 | **0.108** | 30.196 |
  | 12 | 2 | **0.097** | 0.126 | 0.148 |
  | 10 | 3 | 3.595 | **0.347** | 423.762 |
  | 12 | 3 | 1.567 | **0.394** | 415.578 |
  | 15 | 3 | 1.514 | **0.138** | 400.484 |

  ms/query, single-threaded, and hit counts identical across `k` in every cell — the benchmark
  asserts that rather than reporting it. So **24–32x at `L = 8–11, max_subs = 2`, and 87–1,221x
  at `max_subs = 3`**. Against the design document's acceptance targets of <= 0.5 ms/query at
  `L >= 12` and <= 1.0 at `L = 8–11`: with `k` chosen by the `L = 2k` crossover, **every target
  from length 10 up is met with an order of magnitude of margin**, and lengths 8–9 land at
  1.33–1.47 ms — 1.4x over, down from 35x over. Build is 0.55 s at `k = 4` and 0.59 s at
  `k = 5`, so a corpus spanning both regimes can hold both indexes.

  Threads, human proteome, `L = 12`, `max_subs = 2`, 50,000 queries: 0.103 ms/query on one,
  0.013 on eight (**7.8x**), 0.008 on all cores (**12.6x**). The ratio is now bounded by the
  serial CSR flatten rather than by the search, which is why it is short of linear; the flatten
  preallocates from the workers' actual output instead of growing nine vectors by doubling.

  Results come back as flat CSR arrays rather than one object per hit — a 445 k-query run
  returns a handful of arrays. `res[i]` materialises `TextHit` objects for one query on demand,
  `res.arrays()` gives zero-copy buffer views, and `res.to_numpy()` gives numpy views, with
  numpy imported **on the call** so seqtree keeps its empty dependency list. Order is
  `(n_subs, ref_id, offset)`, stable across runs and across thread counts.

  Beyond a position: each mismatch is the **pair** `(pos, query_aa, text_aa)`, so a caller
  ranking by chemistry can tell `L→I` from `L→D` without re-fetching the window. `matrix=`
  attaches a substitution score to a hit the Hamming predicate has already accepted and never
  changes which hits return. `best_only=True` walks the distance upward, stops at the first
  non-empty shell and returns **all** of it, from one index. `group_ids` labels records with
  arbitrary integers — gene ids, species, clusters — and `group_by=True` folds hits onto them,
  which makes **a tie between nearest parents a first-class output** rather than something each
  caller re-derives. `max_hits` caps a query *after* sorting, so the best hits survive, and
  always sets `res.truncated[i]`: a cap that is invisible is a recall bug wearing a performance
  costume.

  Saved files are flat with their arrays at known aligned offsets, so `TextIndex.load(path)`
  **maps** rather than parses and several processes share one copy of the pages — the human
  `k = 4` index is **348.2 MB** and maps in **0.1 ms** regardless (0.12 s to read it instead,
  0.46 s to save it). That is 5.0x the text, and 79 % of it is `post_ids`: one `uint32` per
  in-record k-mer start, every one of which has to be addressable for the answer to be exact.
  A `.sti` is treated as untrusted input — the header's record, bucket and posting counts are
  cross-checked against each other and against the file length before any of them sizes an
  allocation or indexes into the mapping.

- **The alphabet is handled asymmetrically, on purpose.** A residue outside the codec in the
  **text** — 36 `U` in the human proteome, 33 in mouse — becomes a hole that no seed spans and
  no hit crosses, and is counted in `ix.num_unknown`; refusing the build over them would make
  the class unusable on the very reference data it exists for. The same residue in a **query**
  raises, naming the query: `queries[42] ('CASSUGQYF'): symbol 'U' is not in the alphabet`.
  `B`/`Z`/`X`/`*` are real symbols, not wildcards — `X` matches only `X`. The hole marker is
  also what separates records, so a hit spanning a record boundary is structurally impossible
  rather than prevented by a check that could be forgotten.

- **Limits that would otherwise be silent are now refused.** A query longer than 65,535 residues
  raises rather than wrapping its 16-bit mismatch positions. A `.sti` whose header disagrees with
  itself or with the file length is rejected before any field sizes an allocation or indexes into
  a mapping — on the `mmap` path there is no short read to catch it, so it has to be explicit.
  `TextIndex.ref_seq` documents that it renders an out-of-alphabet residue as `'X'`, which is
  lossy and where `'X'` is itself a real symbol: it reports what the index holds, not what was
  handed to `build`. And the seed table's two counting-sort passes now assert that they visited
  the same positions, since a disagreement would silently overrun a bucket into its neighbour.

- **`TextIndex.search_batch` no longer terminates the process on an allocation failure.** Its
  workers were exempted from the tree's `exception_ptr` plumbing on the grounds that queries are
  validated up front — true, but they still allocate, and a `std::bad_alloc` escaping a
  `std::thread` entry function calls `std::terminate`, which is an uncatchable `SIGABRT` from
  Python. It now captures and rethrows after the join, like every other batch entry point.

- **`_core.pyi`.** The package has shipped `py.typed` since the beginning while providing no
  stubs at all, so every C++ symbol resolved to `Any`. nanobind generates them at build time.

### Changed

- **The bindings moved from pybind11 to nanobind.** Smaller module, lower per-call overhead,
  and stub generation. Externally visible behaviour is unchanged, including the two things that
  needed work to keep: `ScoreMatrix`'s buffer protocol, which nanobind has no equivalent for
  (`Py_bf_getbuffer` is now wired by hand via `nb::type_slots`, so `numpy.asarray(sm)` and
  `memoryview(sm)` still both wrap it without copying), and the exception mapping that
  `test_pairwise.py` pins by message text. nanobind's implicit-conversion pass was checked
  rather than assumed: `threads=1.0` still raises `TypeError` rather than truncating, so none
  of the ~60 scalar arguments needed `noconvert`.

- **`Development Status` is now `5 - Production/Stable`**, and from this release the project
  follows semantic versioning — breaking changes need a major bump. The `docs` extra no longer
  lists `nbsphinx`, which was in neither `docs/conf.py` nor `docs/requirements.txt`.

### Audit pass before release

A code and documentation audit run against the finished 1.0.0 tree. Nothing here changes an API:
it removes duplication, documents what was already public, and corrects two doc claims that no
longer matched the code.

#### Documentation and API surface

- **`engine="auto"` is documented correctly.** `docs/engines.rst` claimed `auto` "chooses per
  query" and "routes matrix-weighted budgets to `seqtrie`". It has never done either since the
  dispatch was removed: `auto` always resolves to `seqtm`, because `seqtrie` ignores the
  per-type caps and would silently widen the ball. A reader following the old text and writing
  `SearchParams(matrix="blosum62", max_penalty=12)` got **1 hit where naming `seqtrie` gives 3**,
  with nothing in the result to say why. The page now says so and shows both.
- **`gap_open` in the first example a reader meets.** `docs/getting-started.rst` and the README
  Quickstart paired BLOSUM62 with `gap_open=8`, against the library's own rule of
  `2 * matrix.scale()` = **28** for BLOSUM62. At 8 a gap is cheaper than a substitution, which is
  the exact failure the rule exists to prevent.
- **README leads with install and a runnable Quickstart**, then a "Which piece do I need?" routing
  table, then the feature detail — which previously ran ~90 lines before the first `pip install`.
  The Quickstart gained `TextIndex`, which the feature list advertised but no example used.
- **`docs/api.rst` is grouped by task** rather than one flat section per class: searching a set,
  searching a text, scoring, dense matrices, seed-and-extend, significance. `ScoreMatrix` was
  public, exported and referenced from `docs/distance.rst` but had **no entry on the API page at
  all**; it has one now. Page titles that described a comparison rather than a capability
  ("Pairwise alignment without BioPython") or over-narrowed a payload-agnostic feature
  ("E-values for TCR hits") were renamed, and the toctree order now runs
  install → concepts → examples → reference → capabilities.

#### Fixed in the same pass

- **59 members of the C++ binding surface had no docstring** — every field of `SearchParams`,
  `Hit`, `Alignment`, `TextHit` and `Candidate`, and most `SubstitutionMatrix` factories. `api.rst`
  autodocs with `:undoc-members:`, so each rendered as a bare name rather than failing the build.
  All 59 are documented, and `tests/python/test_doc_coverage.py` now gates the `_core` classes the
  way it already gated the Python modules — plus a test that executes the README Quickstart
  verbatim.
- **`ArrayView.format` was a `static thread_local char[2]` scratch buffer** that each `getbuffer`
  overwrote, so two live views of different dtypes on one thread both reported the last format.
  It is a per-instance member now.

#### Internal

- **One `parallel_for` replaces seven hand-rolled copies** of the atomic cursor / adaptive chunk /
  `exception_ptr` / rethrow-after-join scaffold (`include/seqtree/parallel.hpp`). The copies had
  drifted: `gapblock.cpp` carried no exception plumbing at all, and the chunk cap was 1024 in four
  places and 256 in a fifth. Per-worker scratch is still allocated once per thread, via a
  `make_local` factory. No measured change: perf gate within 1.11x on every metric, gapblock
  `score_matrix` 481–521 M pairs/s across three runs against the 532.7 M on record.
- **`psutil` is out of the `[bench]` extra.** Two of the six copies of peak-RSS used it, and
  reported *current* RSS rather than peak — a different quantity from the four stdlib `resource`
  copies beside them. One `bench/_common.py` now holds `peak_rss_mb`, `peak_rss_gb` and `mutate`.
- `seqtree.evalue.evalue_result` is public: the six-key E-value record, shared by `evalues` and
  `pmhc_evalue.homolog_evalue`, which had rebuilt it from the identical formula.
- `control._NoLock` is `contextlib.nullcontext`; `searcher.cpp`'s single-caller `pick_engine()` is
  inlined to `p.engine != Engine::SeqTrie`.

## [0.7.0] — 2026-08-16

### Added

- **`seqtree.distance` now enumerates a Hamming ball, not just scores one.**
  `neighbourhood(seq, r=1, alphabet=None, include_self=True, shell=False)` lists the members of
  the closed ball (`19·L + 1` at `r = 1` over the 20 standard residues);
  `neighbourhood_union(seqs, ...)` takes the union over many centres, emitting each distinct
  sequence **once**; `union_size(seqs, ...)` returns the cardinality without building or sorting
  the result list. `shell=True` returns the sphere at exactly `r` from the *nearest* centre —
  a per-shell quantity has to be estimated per shell.

  Substitution only, fixed length: Hamming distance is undefined across lengths (`hamming`
  already raises), and indels are `gapblock`'s problem. Deduplication happens during a
  multi-source breadth-first walk, so the `Σ 19·L_i` multiset is never materialised — which is
  the point, since near-duplicate centres overlap heavily. For 200 length-14 junctions all within
  distance 1 of a common centre, the per-sequence balls double-count **41.7%** (53,400 → 31,122);
  at spread 2, 4.5%; at spread ≥ 3, nothing.

  Pure Python, measured before being written in C++: 300 junctions of length 14 at `r = 1` is
  80,100 distinct sequences in **23 ms** on one M3 core (11 ms for `union_size`). `r = 2` over
  the same input is 9.9 M sequences, 6.8 s and ~1.8 GB.

  `alphabet=None` defaults to the 20 standard amino acids — `amino_acids()` **minus** the
  ambiguity codes `B`/`Z`/`X` and the stop `*`, which that function does include.

  Shells **partition** the closed ball exactly: shells `0..r` are pairwise disjoint, their union
  is the ball, and every member sits at distance exactly `d` from its *nearest* centre. A
  per-shell quantity therefore sums back to the per-ball one. Pinned by a test that checks the
  distance with the C++ `hamming`, not with the generator's own bookkeeping.

  `neighbourhood_union` and `union_size` **raise `TypeError` on a single string** rather than
  iterating it. A `str` is iterable, so `union_size("CASSLGQYF")` would otherwise take the
  sequence's 8 distinct *characters* as the centres and answer `20` instead of `172` — a
  plausible integer, no error, no way to notice. Pass `["CASSLGQYF"]`, or call `neighbourhood`.

- **`seqtree.__version__`.** Read from the installed distribution metadata, so `pyproject.toml`'s
  `project.version` is the single source and a release that bumps it cannot leave a stale literal
  behind. Asserted against the distribution metadata *and* against `pyproject.toml` by a test.

### Fixed

- **The documentation build stamped every page `0.6.1` while the package was `0.7.0`.**
  `docs/conf.py` hand-copied the version into `release`/`version` and the 0.7.0 bump touched only
  `pyproject.toml`. Both now read `seqtree.__version__`, which the docs job already installs.

## [0.6.1] — 2026-07-30

### Fixed

- **`gapblock_matrix`'s out-of-alphabet error named only the bad symbol**, not which sequence it
  came from (`"symbol '_' is not in the alphabet"`) — unhelpful when a single malformed row (e.g.
  a `junction_aa` containing a legacy out-of-frame marker) is buried in a batch of hundreds of
  thousands. The message now names the side, index, and offending string:
  `"queries[42] ('CASSIRS_YEQYF'): symbol '_' is not in the alphabet"`. No change to which symbols
  are accepted (still the standard 20 + B/Z/X/* for `alphabet="aa"`).

## [0.6.0] — 2026-07-17

### Fixed

- **`structural` scored A–N contacts as if they did not interact, because the source table is
  corrupted there.** The Miyazawa–Jernigan A–N contact energy was transcribed as `0.00` — the
  generator's comment excused it as a pair the source left unlisted. It is not unlisted. In
  `MJ_Keskin_potentials.csv` the lower triangle runs `A-A`, `R-A`, `R-R`, `[N-A]`, `N-R`, …, and
  the `N-A` slot reads `V,1` (mirrored `1,V`), where `1` is a mangled residue symbol. The true
  value is **0.15**. It is not a stray duplicate of `V-N` either — the V row separately lists
  `N = 0.12`.

  Substituting `0.00` for `0.15` understated A's interaction strength and overstated N's
  (`q(A)` −0.04100 → −0.03350, `q(N)` +0.04350 → +0.05100). Since `structural` is rank-1 by
  construction — every cell is a function of the 20 per-residue strengths — this moved the
  strong→weak ordering that the matrix exists to encode, swapping N and P:
  `FWCLYMIVHGAT`**`NP`**`RSQDEK` → `FWCLYMIVHGAT`**`PN`**`RSQDEK`.

  Four cells of the 24×24 grid change: `A-W`/`W-A` 6 → 5, and `B-C`/`C-B` 4 → 3 (`B` is
  `mean(N, D)`, so N's shift carries into it). **Scores from `structural()` change for sequences
  containing A, W, or B**; all other matrices are untouched. N and P were near-tied, which is why
  a real correction to the ordering moves so few cells.

- **The same comment claimed the source is "near- but not perfectly symmetric".** It is perfectly
  symmetric — 0 asymmetric directed pairs across all 400. The symmetrisation in
  `structural_grid()` is a no-op guard, not a repair, and is now documented as such.

## [0.5.0] — 2026-07-16

### Added

- **`seqtree.distance` — plain Hamming and Levenshtein distances, in C++, without a dependency.**
  The *unweighted* corner of the library: unit costs, no substitution matrix, no gap model, no
  alphabet. When all you need is "how many edits apart are these two strings", you should not have
  to build a `SubstitutionMatrix` or add `python-Levenshtein` / `rapidfuzz`. seqtree still needs
  nothing at runtime.

  | | |
  |---|---|
  | `distance.hamming(a, b)` | differing positions; **equal length only** (raises `ValueError` otherwise) |
  | `distance.levenshtein(a, b)` | insertions + deletions + substitutions, each cost 1, `O(min(m,n))` memory |
  | `distance.hamming_matrix(a, b, threads=0)` | dense `len(a) × len(b)` int32, GIL released, zero-copy numpy |
  | `distance.levenshtein_matrix(a, b, threads=0)` | same, for mixed-length sequences |

  Comparison is **case-sensitive**, byte for byte — the one place the library does not fold case,
  since a generic string distance should report the difference it is asked about. For a *weighted*
  alignment (a matrix, affine gaps, local mode) use `seqtree.pairwise` instead. Checked against
  pure-Python oracles over random data in `tests/python/test_distance.py`.

## [0.4.0] — 2026-07-11

### Added

- **`seqtree.pairwise` — Needleman-Wunsch and Smith-Waterman, so ordinary protein alignment no
  longer needs BioPython.** Everything else in seqtree *minimises a non-negative penalty*, which
  is what a search ball and an E-value need. These **maximise a raw log-odds similarity**, the way
  BLAST and BioPython do, because that is what a pairwise alignment means.

  | | |
  |---|---|
  | `pairwise.score(q, r, matrix, mode=...)` | optimal score, `O(min(m,n))` memory |
  | `pairwise.align(...)` | plus the aligned strings and ops |
  | `pairwise.score_matrix(queries, refs, ...)` | dense `n × K`, GIL released, zero-copy numpy |
  | `pairwise.dist_matrix(...)` | `d = s(a,a) + s(b,b) − 2·s(a,b)`: non-negative, zero on the diagonal |

  `mode="global"` is Needleman-Wunsch, `mode="local"` Smith-Waterman, and **`gap_open == gap_extend`
  gives linear gaps** — no separate mode. A gap run of length `L` costs `gap_open + (L-1)·gap_extend`,
  and global charges end gaps (true NW, not semi-global).

  **It is a drop-in.** `tests/python/test_pairwise.py` runs it against `Bio.Align.PairwiseAligner`
  as an oracle over three matrices × ten gap/mode settings × sixty sequence shapes — **zero
  disagreements**, including on real germline V genes. BioPython is a *test-only* dependency;
  seqtree still has **zero required runtime dependencies** and never imports it.

  Measured on an M3 (all-against-all, BLOSUM62, global, 11/1):

  | sequence length | seqtree, 1 thread | seqtree, 16 threads | BioPython | speedup |
  |---|---|---|---|---|
  | 15 (a junction) | 1.7 M pairs/s | **20.1 M pairs/s** | 0.31 M pairs/s | **65×** |
  | 90 (a germline V gene) | 72 k pairs/s | **893 k pairs/s** | 10 k pairs/s | **87×** |

- **`SubstitutionMatrix.similarity(a, b)`** — the raw signed log-odds, alongside the existing
  non-negative `penalty(a, b)`. The Gram transform `pen = s(a,a) + s(b,b) − 2·s(a,b)` is **lossy**:
  it forces the diagonal to zero and destroys `s(a,a)`, so a similarity cannot be recovered from a
  penalty. Both views are now stored.

- **`SubstitutionMatrix.blosum45()` and `.blosum80()`**, and the names `"BLOSUM45"` / `"BLOSUM80"`
  wherever a matrix name is accepted. Shallower and deeper than BLOSUM62 — for remote and close
  homologs respectively.

## [0.3.1] — 2026-07-10 (never published; folded into 0.4.0)

> Tagged but not released to PyPI. Everything below ships in **0.4.0**, so upgrading from 0.3.0
> straight to 0.4.0 picks it all up. Kept as its own section because it is a distinct set of fixes.


### Fixed

- **A cold cache shared by concurrent processes could hand back a half-written index.**
  `Index::save` wrote straight into the destination, so for the whole duration of the write the
  file existed but was truncated. A second process that checked `os.path.exists(cache)` in that
  window loaded a stub and raised `RuntimeError: truncated or corrupt index`. On a 45 MB control
  index the window is ~55 ms, and a reader racing a writer hit it **10 times out of 10**.

  This is the first-use-only failure of any multi-process fan-out sharing `~/.cache`: pytest-xdist,
  a Snakemake or Nextflow pipeline calling `load_control` in parallel, a `multiprocessing` pool.
  Once the cache is warm it is read-only and was always safe. CI matrix jobs were never affected —
  separate runners, separate caches.

  `Index::save` and `KmerIndex::save` now serialize into a uniquely-named temporary beside the
  destination and `rename` it into place. Rename is atomic on the same filesystem, on POSIX and
  Windows alike, so a reader sees either the previous complete file or the new complete file and
  never a partial one. A failed save cleans up its temporary and leaves any pre-existing index
  intact.

- **A corrupt or stale cache now rebuilds instead of raising.** A file truncated by a full disk,
  left by a killed process, or written by an older seqtree sent `load_control` into an exception;
  it now falls back to rebuilding. The cache was always best-effort and now behaves that way.

- **The control cache is content-addressed, so a stale cache can no longer be served silently.**
  The key was `control_{name}_{size}.sqtree`, which named neither the **alphabet**, nor the
  **seed**, nor the **source data**. Three consequences, all live:

  - Two calls differing only in `seed` — which must draw *different* reservoir samples — shared one
    cache file, so the second silently received the first's sequences. Same for `alphabet`.
  - An upgrade that changed the bundled control kept the same filename, so a warm cache served the
    **previous release's** control. This is exactly how 0.3.0's corrected (uniform) control could be
    masked by a stale 0.2.0 (abundance-head) cache — and why 0.3.0's notes had to ask people to
    `rm ~/.cache/seqtree/control_*.sqtree` by hand.

  The key now carries a fingerprint of the bundled asset's own bytes (or, on the download path, the
  source and seed), so a control that changed simply misses the old cache. Superseded caches,
  including pre-fingerprint ones from earlier releases, are deleted on the next build.

  **You no longer need to clear `~/.cache/seqtree` when upgrading.** Doing so is harmless.

### Added

- **`load_control` takes an inter-process lock around build-and-save when `filelock` is available**
  (it arrives with `huggingface_hub`). This is an optimisation, not the fix: correctness comes from
  the atomic rename and holds with no lock at all. What the lock saves is work — without it, a cold
  fan-out of N workers has every worker build the same 250k-clonotype index and discard N−1 of them.
  seqtree still has **zero required runtime dependencies**; the import is guarded.

## [0.3.0] — 2026-07-10

Gap-block alignment, calibrated cutoffs, seed significance — the removal of several engine paths
that returned confident wrong answers, and a corrected background control that changes every
E-value.

### Breaking

- **The bundled control is a different set of sequences.** It was the *abundance head* of the
  upstream repertoire — the 250,000 most expanded clonotypes — because both `gen_control.py` and
  `_download` took the first `size` unique rows of a count-descending table. `appendix/evalue.tex`
  (`ass:indep`) assumes the control's unique clonotypes are i.i.d. from `P₀`. Measured against a
  uniform sample of the same size, the head is **25.8× more self-similar** (P(Hamming≤2 | equal
  length) 3.11×10⁻³ vs 1.20×10⁻⁴) and carries **3.1× the ball mass** at a BLOSUM62 budget of 40
  (mean n_C 110.1 vs 35.5). Both are now uniform reservoir samples over unique **productive**
  clonotypes, seeded and shuffled so any prefix is itself a valid sub-sample.

  **Every E-value moves.** Delete `~/.cache/seqtree/control_*.sqtree` after upgrading — a warm
  cache from 0.2.0 would otherwise be served in place of the corrected control. (Fixed in 0.3.1:
  the cache is now content-addressed and a stale one simply misses. Upgrading straight from 0.2.0
  to ≥0.3.1 needs no manual step.) Numbers derived from the control are corrected throughout this
  file, `seeds.py`, `SKILL.md` and the appendix.
- **Controls are filtered to productive clonotypes.** VDJtools marks out-of-frame rearrangements
  with `_` and in-frame stops with `*`; 13.7% of the mouse TRB table is out of frame. `_` cannot be
  repaired at the amino-acid level — VDJtools collapses a *run* of untranslatable positions into one
  character, so the residue count is already gone — and out-of-frame junctions escape thymic
  selection, making them an estimator of `P_gen`, which `lem:hierarchy` says is not `P₀`.
  `load_control("mouse_trb_aa")` previously raised on `_`; it now yields 694,241 clonotypes.
- **`engine="auto"` now always resolves to `seqtm`.** It previously routed matrix-plus-indel
  searches to `seqtrie`, whose budget defaults to `INT_MAX/4`, so
  `SearchParams(max_subs=1, max_ins=1, matrix="BLOSUM62")` silently returned **every reference in
  the index**. `seqtrie` ignores per-type edit caps and can never honour them; `auto` will not pick
  it. Passing a matrix to `seqtrie` without an explicit `max_penalty` now raises.
- **`Mode::Local` / `mode="local"` deleted.** It was a no-op: the field was stored and never read,
  with zero call sites across `seqtree`, `vdjmatch` and `mhcmatch`.
- **`GapPrior` takes `(block_start, block_length, longer_length)`** instead of
  `(block_start, shorter_length)`. `central_prior`'s output is bit-identical
  (`|2i − (m−d)| == |2i + d − m|`), and a frozen table pins that.
- **`gap_extend` is now honoured.** `Index.align` is a real Gotoh affine alignment; previously
  `gap_extend=1` and `gap_extend=99` produced identical scores and ops.

### Fixed

- `pairwise_batch` silently inverted `n_ins`/`n_dels` when transposing, but only when
  `len(a) >= len(b)` — a size-dependent inversion.
- `Index.align` did not validate the query alphabet (unlike `search_into`), and accepted negative
  gap costs.
- `Limits::max_hits` was set and never read; in `mode="all"` it truncated an **unsorted** list.
- Stale docstring on `SubstitutionMatrix.from_similarity` (claimed `max(s_aa, s_bb) − s_ab`; the
  code is the Gram form `s_aa + s_bb − 2·s_ab`).

### Added

- **`SubstitutionMatrix.scale()`** — the median mismatch penalty (BLOSUM62 → 14). Gap costs must
  live on the matrix's scale; the old `gap_open=1` default made gaps ~14× cheaper than
  substitutions, so `align()` would gap an equal-length pair rather than substitute. Use
  `gap_open = 2 * matrix.scale()`.
- **`seqtree.gapblock`** — single-contiguous-gap-block alignment for anchored junction loops.
  `gapblock_score` is the exact `O(min(m,n))` optimum (0 mismatches in 55,727 pairs against
  brute-force layout enumeration). `GapBlockIndex` reuses the existing Hamming engine over
  deletion variants; no new C++.
- **Gap priors** — `central_prior(lam)`, `profile_prior(lam, w)`, `frame_prior(lam, c)` and
  `embed_in_frame(seq, width, c)`. A sequence score alone cannot place the block: a hard central
  pin agrees with the flat, score-only choice on only 10.6% of pairs.
- **`gapblock.score_matrix` and `ScoreMatrix`** — the dense `n × K` counterpart of
  `GapBlockIndex.search`, for prototype-distance embeddings, where nothing can be pruned because
  the distance to every reference *is* the output. C++, GIL released, one thread per core. On an
  M3 against 3,000 prototypes: **51.3 M pairs/s** single-threaded, **532.7 M** on 16 cores, versus
  0.41 M for pure-Python `gapblock_score` — while evaluating all `L+1` block positions, not a
  fixed shortlist. The prior is flattened once into an `[m][d][i]` cube, so the kernel never
  re-enters Python. `ScoreMatrix` carries the CPython buffer protocol: `numpy.asarray` wraps it
  without copying, and seqtree keeps its zero runtime dependencies.
- **`gapblock.positions_prior(starts)`** — restrict the block to a fixed set of starts, negative
  values counting from the end, reproducing the `gap_positions=(3, 4, -4, -3)` convention that
  other junction aligners hardcode. Shipped for interoperability, not as a recommendation: at a
  matched false-positive rate on human TRB, candidate starts reach precision 0.156 against 0.414
  for a single hard-pinned centre.
- **`gapblock.IslandProfile`** — a per-island position weight matrix whose column penalty is
  measured against the column's own consensus, `pen(j, a) = round(lam·log(p_max_j / p_j(a)))`. A
  textbook log-odds score is signed and therefore not a ball; this one is `>= 0`, zero on the
  consensus, and flows through `thetas_from_scores` unchanged. The frame column defaults to the
  entropy-optimal one, which is modal at `c = 6` on real islands — where crystal structures put
  the block.

  Whether it beats scoring against every member **depends entirely on the cutoff**, which moves
  with `N`: the E-value's `k = floor(e_target·M/N)` is how many control neighbours the cutoff may
  admit, so the FPR is `k/M`. Over 108 calibrated VDJdb islands of ≥10 members (human TRB, three
  held-out splits, paired bootstrap over islands, 250k control negatives):

  | regime | FPR | min-over-members | `IslandProfile` | difference [95% CI] |
  |---|---|---|---|---|
  | loose reference | 1% | **99.5%** | 99.1% | −0.40 [−1.09, +0.14] |
  | per-epitope islands (`N`= group, median 88) | 0.0568% | 88.3% | **89.3%** | +0.93 [−0.80, +2.79] |
  | repertoire annotation (`N`≈20k) | 0.0012% | 37.6% | **48.5%** | +10.90 [+7.69, +14.21] |

  So: **no significant difference while building the islands**, a large one when using them to
  annotate a repertoire (on islands ≥50 members, 9.8% vs 22.6%). At `N≈20k` and `e_target=0.05`,
  `k=0` and `thetas_from_scores` returns `-1` — the rule of three certifies no `E` below
  `3N/M = 0.236`, and that is the cutoff the third row uses.

  It does **not** generalise: same-epitope junctions in a different island are recovered by
  neither representation. Nor is it a compression — 1,176 B against 182 B of member strings,
  break-even at 84 members.
- **`threshold_for_evalue` / `thetas_from_scores`** — invert `Ê = (N/M)·n_C` into the score cutoff
  that achieves a target E, **per query**. Exact rather than a root-find, because scores are
  integers. Returns `-1` where `e_target < 3N/M`, i.e. where the control is too small to certify
  the bar.
- **`seqtree.seeds`** — `core_kmers` and `SeedIndex` give control-calibrated E-values for shared
  core k-mers. A shared rare central k-mer is ~4× enriched among co-specific pairs, but covers only
  ~0.5% of them: seeds buy precision, not recall.
- **`bench/bench_gapblock.py`** — the gap-freedom ladder, from a hard central pin through priors to
  unrestricted affine.

### Measured

Numbers that constrain the API, all reproducible from `bench/` and the downstream repos:

- **One gap block is enough.** Against a model-independent structural oracle (iterative
  superposition + unrestricted affine DP) over 3,049 crystal junction pairs from 199 unique
  sequences, the true correspondence is a single contiguous block in **95.2–100%** of cases for
  every `d = 1..4`. Forcing one block costs no median CA-RMSD.
- **The restriction is free where it applies, and protective where it does not.** At
  `gap_open = 2*scale`, gap-block equals unrestricted affine on **98.8%** of related pairs (one
  indel + 0–2 substitutions). On *unrelated* pairs affine undercuts it by a median of **106**
  penalty units — affine inventing an alignment that does not exist. Extra gap freedom buys
  manufactured similarity.
- **A fixed score cutoff is not a calibrated cutoff.** Building islands on human TRB by union-find
  at `gapblock_score ≤ 60`, **31.7%** of size-matched *random control* junctions land in a component
  of ≥5 — structure invented by the threshold. Per-query E-value edges at `E* = 0.05` cut that to
  **0.000** while raising the real signal: 2.334 edges per node against 0.021 for the control, which
  forms 19,248 singletons, 223 pairs, three components of size 3–4, and nothing larger. The control
  arm's realised edge rate lands on `E*`, which is the check that the calibration is honest.
- **Mouse replicates it.** Against the mouse TRB control (694,241 productive clonotypes), 5 epitopes
  and 1,692 TCRs give 5.856 calibrated edges per node against 0.019 for the control, which again
  forms nothing larger than a pair. At a fixed θ=40 the control still lands 18.3% of its nodes in
  components of ≥5.
- **Constraining the block is what buys precision.** Compared at a *matched* false-positive rate —
  each rung given the cutoff at which its own ball admits `E*` chance neighbours, since a freer rung
  finds lower scores and a fixed budget would reward it for that — retrieval precision on the
  length-different fraction of VDJdb human TRB same-epitope pairs (2,000 queries, `E* = 0.1`):

  | rung | layouts | precision |
  |---|---|---|
  | fixed centre | 1 | **0.414** |
  | central prior λ=21 | ~1–2 effective | 0.336 |
  | flat (score alone) | L+1 | 0.176 |
  | candidates (after 3–4, before last 3–4, centre) | 5 | 0.156 |

  Trying several plausible positions and keeping the best score is worse than not trying: the score
  picks the structurally correct layout about a tenth of the time, so each extra candidate is mostly
  an opportunity to be wrong. Mouse replicates the ordering at `E* = 1.0` but its length-different
  stratum holds only 24–79 true positives, too few to separate the rungs.
- **Performance.** 91% of `GapBlockIndex.search` time is the query-deletion-variant branch, 9% the
  9.8M-entry auxiliary indices. Netting the prior out of each variant's budget cuts that branch
  from ~15 sub-searches to 2.5. Variant dedup (7–10% of variants before pruning, fewer after) and
  length-bucketing are **not** built. At budget 40 over 250k references, `d_max=2` gap-block search
  costs 2,562 µs/query — less than the plain Hamming ball at the same budget (3,051 µs/query).

### Docs

- Public API surface, invariants, and gotchas are documented in `docs/api.rst` and the API guides.
- `docs/gapblock.rst` — a worked guide: why one gap block, how to choose its position, why a
  placement rule is a column frame, and why a fixed score cutoff is not a calibrated one.
- README corrected: `seqtrie` is a full-width DP that ignores per-type caps, not a banded one, and
  `auto` does not choose between engines.
- `appendix/evalue.tex` gains §"The score model: one gap block, placed by a prior" (the appendix
  derived a theory of balls without ever saying what the score was) and a remark inverting the
  E-value into a per-query cutoff. The pMHC section is compacted from ~110 lines of prose to ~50,
  deferring to the `mhcmatch` appendix, which specialises this one rather than repeating it. Its
  empirical tables stay: they are this repo's own `bench/bench_mhc_guess.py` output.
- Test coverage: `gapblock.py`, `evalue.py` and `seeds.py` at **100%**; package total 88%. A new
  `tests/python/test_doc_coverage.py` fails the build if a public symbol is undocumented, missing
  from `__all__`, or unreachable from any docs page.

## [0.2.0]

- `structural` substitution matrix: Miyazawa–Jernigan interaction-strength similarity.
- Built-in matrix list: `identity`, `BLOSUM62`, `PAM250`, `PAM100`, `structural` (dropped PAM50).

## [0.1.0]

- `SubstitutionMatrix.penalty(a, b)` exposed to Python.

## [0.0.3]

- Reproducible table→plot benchmark pipeline with oracle + perf regression.
- pMHC non-binder E-value filter; class-II promiscuity notes.
