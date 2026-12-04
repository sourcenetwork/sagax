# Plan: performance by conformance to the master plan

Parent: [sagax.md](sagax.md). Evidence: [performance-conformance-audit.md](performance-conformance-audit.md).
Decisions taken while running it: [../decs/performance-conformance_DECS.md](../decs/performance-conformance_DECS.md).

## Problem

The first like-for-like runs against a columnar engine (`benches/datafusion`, provisional, 1M and
10M rows) show sagax 3x to 50x behind at one thread on five analytical queries. A warm filter run
allocates per chunk. The audit of 2026-12-03 read sections 2.3, 2.4, 2.5, 2.9, 2.12 and 5 of the
master plan against the code and found that every large per-row or per-chunk cost sits where the
code does something other than what the plan specifies. No magnitude in the audit is measured.

The operator's direction (2026-12-03): fix all of it in the crates; zero copy and zero allocation
on every hot path; sagax defines no threading; never diverge from the master plan; the comparison
stays a pure like-for-like on analytical queries at 100M rows; DefraDB stays the primary consumer
and its row-page path must gain, never regress; no Arrow crate anywhere outside
`benches/datafusion`.

## Approach

Make the code do what the plan already says. Nothing here adds a mechanism the plan rejects. Each
phase names the plan text it restores, ships with tests that fail before it, and reports
before-and-after numbers from `benches` (in-repo) and `benches/datafusion` (comparison), plus
allocation counts. A phase is done when the gate, the property suites and the comparison crate's
tests are green and the numbers are recorded in the status table.

Nothing regresses (operator, 2026-12-04): a step is not merged while any line of the in-repo
benches or of the comparison crate is slower than its base outside the run-to-run spread. Base and
change are measured interleaved on a machine doing nothing else; a slower line is profiled and
fixed before the step lands.

Formal artefacts move with the code (operator, 2026-12-03): every phase that changes a state
machine updates or adds its TLA+ model in `proofs/tla`, with a green config and a red config that
must violate, and every phase that changes an encoding, an order or a data structure law adds its
Lean statement in `proofs/lean`, with no `sorry`, `admit` or `axiom`. Each spec has a "Formal
artefacts" section naming the files, invariants and theorems; `just tla` and `just lean` are part
of a phase's gate.

Two structures carry most phases and are designed first:

- Borrowed columns: a lent column batch is read in place (2.3). The interpreter's primitives take
  slices and a selection, so a chunk can point at the host's buffers for the length of one
  `resume`.
- The kept-row store: rows an operator keeps across pages are copies of the kept columns in pages
  addressed by page number and offset (2.3 copy table, 2.12 group table), charged to the ledger in
  blocks (2.9). Sort, top-k, join build, group members, rows pending after a yield and blocking
  output all use it. Output leaves as chunks of at most 1,024 rows of views (2.3, 2.12).

## Phases

| # | Phase | Plan text restored | Spec |
|---|---|---|---|
| 0 | Correctness defects from the audit (rows lost mid-batch, partial `emit_chunk`, one hash function per table, native fixed decode, swallowed spill errors, panics) | 2.4, 2.5 "both tiers are the same function" | brief only |
| 1 | Scan and filter path: lent columns and validity read in place; pooled chunks; no second copy of survivors; arguments borrowed; registers and parameter tables per run, not per chunk; scan bounds once per scan; continuation inside a page without copying its rest | 2.3 columns, copy table; 2.4 | [perf/1-scan-path.md](perf/1-scan-path.md) |
| 2 | Kept-row store and output: blocking results and pending rows as kept columns; output as chunks of views; row budget honoured without falling back to owned rows | 2.3 copy table "rows kept", "output"; 5 | [perf/2-kept-rows-and-output.md](perf/2-kept-rows-and-output.md) |
| 3 | Sort and top-k on the store: one byte-string key per row from the dialect encoder, prefix for long strings, std sort over keys, bounded heap for top-k, budgeted finish | 2.12 keys, hashing and sorting; 2.4 long internal work | same file as 2 |
| 4 | Join: rows stored together, slot directory with one-byte tag, one hash primitive per column, vectorized probe, packed chunks before the probe, output in chunks | 2.12 | [perf/4-join-and-group.md](perf/4-join-and-group.md) |
| 5 | Group: open addressing with the hash beside the slot, keys and accumulators in pages, vectorized update for every key shape, arrival order | 2.12 | same file as 4 |
| 6 | Primitives: selection-aware compare and arithmetic on every CPU tier; string equality, prefix, LIKE and IN over views; fused shapes; bitmap or selection chosen from the previous chunk | 2.12 primitives, vectors | [perf/6-primitives.md](perf/6-primitives.md) |
| 7 | Row decode: one walk per stage, stop when the wanted fields are found, long values stay in the page (DFV1, tagged, fixed, key tuple) | 2.3 rows | [perf/7-row-decode.md](perf/7-row-decode.md) |
| 8 | Native tier: a kernel class is compiled only where it is measured faster, per input form; generated code calls the shared primitives; compile policy from running averages; calls count | 2.5, 2.12 compiling, Phase 5 gate | [perf/8-native-tier.md](perf/8-native-tier.md) |
| 9 | Ledger: grants in blocks per run from the `Workspace`, charged before the allocation, nothing shared written per row | 2.9, 5 | folded into 2 |

Order of implementation: 0, 1, 2, 3, 7, 6, 4, 5, 8. Phase 7 moves up because row decode is the
first cost on DefraDB's path. Phases touch the same driver files, so they are implemented one after
another; specs are written ahead.

## Status

| # | State | Commit | Numbers |
|---|---|---|---|
| 0 | done | 662b71d to 996e6c6 | Results fixed, not speed. In-repo benches on a loaded machine: all lines inside the run-to-run spread except `dfv_row_pages` at 1% and 10% selectivity, min 5 to 9% slower, cause not found; to be measured again on an idle machine before phase 1 numbers are read |
| 1 | steps 1 to 7 done; 8 to 13 in work | c3f32df to 9bcafc8 | "Every bench target at f5b9cfb" below: no line slower than base under both builds. DefraDB row pages 12 to 26% faster, the 3 predicate lines 18 to 22%, the one-row request 9 to 11% |
| 2 | steps 1 and 2 done (bounded sort key writer, borrowed compare, borrowed cell and row access); 3 and 4 in work; the rank gate of step 10 landed ahead of it | 3bfa19f to 443cde8 | Top-k of 50k rows 25 to 29% faster; top-k over lent batches of 1M rows 3.7 ms against 27.6 ms; comparison crate top-k at 100M rows 0.44 s against 2.6 s on one thread and 0.049 s against 0.18 s on 36 |
| 3 | spec written (with 2): bounded keys, ties settled on full values read in place, merge of per-worker parts | | |
| 4 | spec written and decided | | |
| 5 | spec written (with 4) and decided | | |
| 6 | spec written and decided; ahead of the phase, every filter kernel (scalar, SSE2, AVX2, AVX-512, NEON, simd128) picks the comparison kind once per call | 0342334 to ea9e3c6 | Scalar and SSE2 tier lines 29 to 32% faster than base, AVX2 23 to 34%, bitmap selection lines 11 to 34% |
| 7 | steps 1 and 2 done (bench and reference decoder; misses reported without building a message); step 3 written and held until step 4 | 20c285b to 3840b62 | before-numbers at 386a29b in the spec, "Before"; the row page lines above carry the gain so far |
| 8 | spec written | | |

### Phase 1, steps 1 to 5

Tip 8eb0f31 against base 5af86cb, both built from the same bench source, 2026-12-04, Xeon W-2295,
pinned to one core, base and tip interleaved, median of the per-round minimum (5 rounds for
`scan_filter`, 7 for `workload_e2e`). Each side is built twice: with the bench workspace's flags,
and with `-C llvm-args=-x86-branches-within-32B-boundaries` added, because code placement alone
moves these loops by several percent on this CPU. A line counts as slower only when it is slower
under both builds. Times in ms; ratio is tip over base, below 1 is faster.

| Line | Base | Tip | Ratio | Base, aligned | Tip, aligned | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| dfv_row_pages_100k, 1% kept | 12.30 | 9.23 | 0.75 | 12.84 | 9.70 | 0.76 |
| dfv_row_pages_100k, 10% kept | 13.72 | 10.41 | 0.76 | 14.36 | 10.90 | 0.76 |
| dfv_row_pages_100k, 45% kept | 12.90 | 9.74 | 0.76 | 13.44 | 10.20 | 0.76 |
| dfv_row_pages_100k, all kept, output decoded late | 35.43 | 28.81 | 0.81 | 35.34 | 28.61 | 0.81 |
| lent_col_batch_100k, 1% kept | 1.88 | 1.85 | 0.98 | 1.89 | 1.89 | 1.00 |
| lent_col_batch_100k, 10% kept | 2.63 | 2.59 | 0.99 | 2.75 | 2.67 | 0.97 |
| lent_col_batch_100k, 45% kept | 2.23 | 2.19 | 0.98 | 2.28 | 2.20 | 0.97 |
| lent_col_batch_100k, all kept, output decoded late | 13.76 | 13.54 | 0.98 | 14.17 | 14.12 | 1.00 |
| col_batch_100k, 3 Int64 predicates, interpreter | 0.543 | 0.507 | 0.93 | 0.518 | 0.477 | 0.92 |
| col_batch_100k, 3 Int64 predicates, native code | 0.545 | 0.504 | 0.93 | 0.519 | 0.475 | 0.92 |
| e2e_filter_project_10k | 0.887 | 0.864 | 0.97 | 0.853 | 0.833 | 0.98 |
| e2e_groupby_sum_10k | 2.49 | 2.44 | 0.98 | 2.46 | 2.43 | 0.99 |
| e2e_hash_join_5kx2k | 8.77 | 8.67 | 0.99 | 8.51 | 8.63 | 1.01 |
| e2e_topk_25_of_10k | 0.913 | 0.904 | 0.99 | 0.881 | 0.878 | 1.00 |
| e2e_warm_workspace_1row_hot_hit (us) | 1.41 | 1.23 | 0.87 | 1.40 | 1.27 | 0.91 |

What these numbers are not: the lent batch, group, join and top-k lines are level, not faster;
their work is in phases 1 (steps 8 to 12), 2, 3, 4 and 5. The hash join line reads 1% slower under
the aligned build and 1% faster under the other, which is inside its round-to-round spread (8.49
to 8.78 ms). Allocation counts per run are pinned by `tests/tests/zero_alloc_*.rs` and are not in
this table. One regression was found and removed before this table was taken: sizing decode
targets once per chunk had sent every appended value through a second type test, which cost the
owned-row lines 5 to 8%; 27bcfde folds it back into one table. A lent batch whose columns carry
validity still allocates per chunk (2 allocations at 4 pages, 16 at 32) until steps 10 and 12.

### Every bench target at 733a4f8

The table above covers two of the nine in-repo bench targets and not the comparison crate. The
rest was measured after 733a4f8 was pushed, which is too late: a merge check now runs every
in-repo target under both builds and the comparison crate's filter, group and top-k rows, base
against tip, before a push. Same machine and method; base 5af86cb.

Comparison crate, base against tip, 100M rows, sagax interpreter, two alternating runs per side,
the median seconds of each run:

| Query | Threads | Base | Tip | Change |
|---|---:|---:|---:|---|
| filter | 1 | 1.980, 1.970 | 1.884, 1.884 | 5% faster |
| filter | 36 | 0.156, 0.144 | 0.139, 0.134 | faster, inside the spread of base |
| groupby | 1 | 5.676, 5.848 | 5.903, 5.794 | level |
| topk | 1 | 2.582, 2.547 | 2.821, 2.797 | 9.5% slower |
| topk | 36 | 0.175, 0.176 | 0.228, 0.212 | 25% slower |

Cause of the top-k rows, from CPU counters on a 20M-row top-k on one thread: the tip executes
fewer instructions than base (47.78 against 48.19 billion) in more cycles (19.08 against 17.72
billion), with 2,127 million loads blocked by a 4K address alias against 51 million on base. The
top-k sink writes each row's key into a scratch buffer and then byte-compares it with the heap's
worst key; on the tip the two buffers' addresses share their low 12 bits, so every row's compare
waits for the store. No top-k code changed; the allocation order did. Base already pays about
2.4 blocked store forwards per row for the same write-then-compare. Fix in work: a single
fixed-width key is rejected in registers before any key byte is written (decision log).

In-repo targets not in the table above (`analytics_ops`, `plan_cache`, `simd_kernels`,
`sgax_persistence`, `phase0_derisking`; 5 interleaved rounds per side, both builds). Lines slower
under both builds, each with its cause:

| Line | Normal | Aligned | Cause |
|---|---:|---:|---|
| lower_verify_encode_simple, _medium_3pred, _complex_agg_topk | 1.07 to 1.11 | 1.08 to 1.12 | Real: the AND split lowered every filter part twice. Fixed at 351cbc7: 1.02, 1.03, 1.11 normal and 0.97, 1.04, 1.06 aligned on lines of 1 to 4 microseconds; instruction samples in lowering, verifying and encoding went from 934 (base) and 956 (733a4f8) to 867 |
| e5_tier_Scalar and e5_tier_Sse2, all chunk sizes | 1.02 to 1.03 | 1.33 to 1.35 | Not a code change: the kernel's machine code is byte-identical in base and tip under both builds; only its address differs (offset within a 64-byte line: 0x30 against 0x20 normal, 0x00 against 0x20 aligned). At 351cbc7, which touches no kernel, the normal build reads 1.25 to 1.27 |
| filter_i64_param_64k_host_simd | 1.13 | 1.05 | Same: `sagax-simd` is unchanged between base and tip |
| cranelift_compile_fixed_decode_6cols, sgax_restart_recovery_and_verify_16_plans | 1.08 | 1.05 to 1.10 | `sagax-jit` unchanged; the whole target runs 0.2% more instructions (the double lowering above) in the same cycles (32.7M against 32.5 to 32.8M) |

Other lines: `analytics_ops` reads 1.00 to 1.02 normal and 1.01 to 1.02 aligned on group, join,
sort and top-k while executing 0.6% fewer instructions than base (6.194 against 6.233 billion);
`engine_prepare_cold_miss_full_compile` reads 1.02 normal and 1.09 aligned at 351cbc7 on a line
whose rounds spread 30%, with the whole target's instruction count equal to base within 0.001%.
The two DFV row decode lines of `phase0_derisking` are faster under both builds (0.67 and 0.71
normal, 0.74 and 0.76 aligned at 733a4f8; 0.79 and 0.82 normal, 0.75 and 0.74 aligned at 351cbc7,
a commit that touches no decode code: the decode loop still moves with placement under the normal
build). Its kernel lines read between 0.65 and 1.35 on unchanged code and say nothing about the
change.

What this is not: a line whose machine code is identical and which moves with its address is
recorded, not explained away; the scalar and SSE2 filter kernels swing by a quarter with placement
alone and that sensitivity is open. The join and sort rows of the comparison crate at 733a4f8 are
not measured yet.

Comparison crate at 733a4f8 on an idle machine, filter, group and top-k rows only, same settings
as the baseline below:

| Query | Threads | DataFusion (s) | sagax interpreter (s) | Ratio | sagax with native code loaded (s) | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| filter | 1 | 0.579 | 1.876 | 0.31x | 2.362 | 0.25x |
| filter | 36 | 0.046 | 0.136 | 0.34x | 0.158 | 0.29x |
| groupby | 1 | 0.732 | 5.828 | 0.13x | no kernel for this plan | |
| groupby | 36 | 0.058 | 0.349 | 0.17x | no kernel for this plan | |
| topk | 1 | 0.106 | 2.767 | 0.04x | no kernel for this plan | |
| topk | 36 | 0.015 | 0.216 | 0.07x | no kernel for this plan | |

Baseline, comparison crate at e1487f3 (phase 0 in, no speed work), 2026-12-04: 100M order rows,
1M customer rows, pages of 8,192 rows, 5 samples per row, medians, release with lto, one codegen
unit, `target-cpu=native`, mimalloc; Xeon W-2295, 36 threads. Every row agreed with the other
engine on row count and checksum. Ratio is the other engine's median over sagax's (above 1 means
sagax is faster). Peak resident memory of the whole run: 34.1 GiB; wall time 56:42.

| Query | Threads | DataFusion (s) | sagax interpreter (s) | Ratio | sagax with native code loaded (s) | Ratio |
|---|---:|---:|---:|---:|---:|---:|
| filter | 1 | 0.621 | 2.156 | 0.29x | 2.612 | 0.24x |
| filter | 36 | 0.050 | 0.146 | 0.34x | 0.162 | 0.31x |
| groupby | 1 | 0.782 | 6.595 | 0.12x | no kernel for this plan | |
| groupby | 36 | 0.060 | 0.366 | 0.16x | no kernel for this plan | |
| join | 1 | 2.660 | 70.897 | 0.04x | 71.329 | 0.04x |
| join | 36 | 0.668 | 6.176 | 0.11x | 6.142 | 0.11x |
| sort | 1 | 44.266 | 189.849 | 0.23x | no kernel for this plan | |
| sort | 36 | 6.572 | 13.640 | 0.48x | no kernel for this plan | |
| topk | 1 | 0.107 | 2.695 | 0.04x | no kernel for this plan | |
| topk | 36 | 0.016 | 0.189 | 0.09x | no kernel for this plan | |

What this run is not: the machine was a desktop in use, and a compile on other cores overlapped
the filter, groupby and one-thread join rows for some minutes, so those rows carry more noise than
their min to max spread shows. Allocations and bytes copied per run are not in the table yet. The
run is repeated on an idle machine before any phase's gain is read against it.

### Every bench target at 351cbc7

The merge check for 351cbc7 (each filter part lowered once), base 5af86cb: the seven in-repo
targets that build at base (114 lines, 5 interleaved rounds per side, both builds) and the
comparison crate's filter, group and top-k rows.

Faster under both builds, 14 lines (normal, aligned):

| Line | Normal | Aligned |
|---|---:|---:|
| DefraDB row pages, 100k rows, 1%, 10%, 45% kept | 0.85 to 0.86 | 0.77 to 0.78 |
| DefraDB row pages, every row kept, output decoded late | 0.88 | 0.82 |
| e0_proxy_dfv_row_pages_100k_10pct, e5_dfv_generic_layout_decoder_3fids_100k | 0.82, 0.79 | 0.76, 0.74 |
| 3 Int64 predicates, interpreter and native code | 0.91, 0.90 | 0.93, 0.92 |
| Lent column batch, 1% and 45% kept; e0_proxy_lent_col_batch_100k_10pct | 0.98, 0.98, 0.97 | 0.98, 0.96, 0.98 |
| Filter and project, 10k owned rows | 0.97 | 0.97 |
| One-row request on a warm workspace | 0.87 | 0.89 |
| filter_f64_param_64k_scalar (unchanged code) | 0.85 | 0.92 |

Slower under both builds, 13 lines, each with its evidence:

| Line | Normal | Aligned | Evidence |
|---|---:|---:|---|
| e5_tier_Scalar and e5_tier_Sse2, all chunk sizes (10 lines) | 1.26 to 1.27 | 1.33 to 1.35 | All 150 `sagax-simd` functions are byte-identical in base and tip under both builds; the lines call the kernels through the dispatch table and run no engine code. Root cause of the sensitivity, from the disassembly: the scalar kernels decide the comparison kind per row through an indirect jump, then branch on the result and push with a capacity test. The fix is in work (decision log) |
| e5_sel_indices_01pct | 1.07 | 1.13 | Same kernels, called directly. Base rounds spread 0.024 to 0.032 ms; the line read 0.65 at 733a4f8, which touches no kernel either |
| e5_ship_5pred_sel1pct_avx512_simd | 1.09 | 1.04 | Same kernels plus bench-local code. Tip rounds (0.040 to 0.046 ms) lie inside the spread of base (0.035 to 0.049 ms) |
| sort_full_50k_rows_desc | 1.06 | 1.03 | Tip rounds (26.6 to 30.6 ms) overlap base (26.2 to 30.0 ms). The whole target executes 0.7% fewer instructions than base (6.189 against 6.233 billion, equal across three runs) in overlapping cycles (2.85 to 2.97 against 2.88 to 2.90 billion) |

Not flagged: `lower_verify_encode_simple`, `_medium_3pred`, `_complex_agg_topk` read 0.97, 1.02,
1.00 normal and 1.02, 1.04, 1.08 aligned on lines of 1 to 3 microseconds (1.07 to 1.11 before the
fix). `hash_join_50k_orders_x_10k_customers` reads 1.07 normal and 1.02 aligned with base rounds
spread over 12%. Group, join and top-k of `workload_e2e` read 0.97 to 0.98 normal and 0.99 to 1.01
aligned.

Comparison crate, 100M rows, base against tip, medians in seconds of each run. Filter rows: two
runs of the three-query slice and four filter-only runs per side; group and top-k: the slice.

| Query | Threads | Base | Tip | Reading |
|---|---:|---|---|---|
| filter, interpreter | 1 | 1.996, 2.001, 1.983, 1.992, 1.965, 1.964 | 1.932, 1.962, 1.924, 1.933, 1.955, 1.937 | 2 to 3% faster |
| filter, interpreter | 36 | 0.141, 0.155, 0.145, 0.141, 0.148, 0.144 | 0.153, 0.141, 0.139, 0.140, 0.144, 0.154 | level |
| filter, native code loaded | 1 | 2.452, 2.458, 2.456, 2.431, 2.426, 2.447 | 2.457, 2.413, 2.422, 2.415, 2.451, 2.504 | level |
| filter, native code loaded | 36 | 0.158, 0.158, 0.160, 0.160, 0.160, 0.158 | 0.174, 0.188, 0.157, 0.155, 0.173, 0.174 | not settled, see below |
| groupby | 1 | 5.690, 5.759 | 5.743, 5.821 | level |
| groupby | 36 | 0.330, 0.326 | 0.354, 0.328 | level |
| topk | 1 | 2.724, 2.562 | 2.699, 2.658 | inside the spread of base |
| topk | 36 | 0.179, 0.188 | 0.205, 0.206 | 10 to 15% slower, the open top-k item above |

The native filter row on 36 threads is not settled. Over nine runs the tip read 0.155 to 0.158
four times and 0.170 to 0.188 five times (the six above and 0.157, 0.170, 0.158 with counters
on); base read 0.158 to 0.160 in all six runs and 733a4f8 read 0.155 to 0.159 in eight. The
earlier pair of slice runs at 733a4f8 read 0.158 and 0.165 for base and 0.167 and 0.161 for that
tip. What is shown:

- Code: between 733a4f8 and this tip the only `sagax` functions of the comparison binary whose
  instructions differ are plan lowering (`lower_open`, one closure, `flatten_and_conjuncts`),
  which runs once per prepare; 1,139 others are byte-identical. Eleven more are reported as
  different (the cache open, a type checker helper, nine sort instances); the three inspected
  differ only in trailing padding or in the label the disassembler prints for an unnamed constant.
- Counters over whole runs (three of the tip, four of 733a4f8): the instruction count is equal
  (582.3 billion in each). The tip's slow run has neither more user-mode cycles (383.2 billion
  against 384.3 and 385.6 in its two fast runs) nor more loads blocked by a 4K alias (586 million
  against 668 and 809).

So the extra time is not work the engine does in user mode: a worker waits, in the kernel or off
its core. Which of the two, and why this binary shows it more often, is not shown yet; page fault
and kernel cycle counters are read with the next tip. The row is recorded as open, not as noise.

### Every bench target at f5b9cfb

The merge check for f5b9cfb, 2026-12-04: the seven in-repo targets (114 lines, 5 interleaved
rounds per side, both builds), three sides each: base 5af86cb, the published tip 51ab72d and this
tip. A line counts only if it moves by more than 2% under both builds. Against base 45 lines are
faster and none is slower. Against the published tip 40 are faster and 2 read slower; both are
below with their evidence.

Faster than base under both builds (time ratio, normal build then aligned build):

| Line | Normal | Aligned |
|---|---:|---:|
| DefraDB row pages, 100k rows, 1%, 10%, 45% kept | 0.88 | 0.74 to 0.75 |
| DefraDB row pages, every row kept, output decoded late | 0.87 | 0.80 |
| e0_proxy_dfv_row_pages_100k_10pct, e5_dfv_generic_layout_decoder_3fids_100k | 0.70, 0.67 | 0.76, 0.72 |
| 3 Int64 predicates over a lent batch, interpreter and native code | 0.79, 0.79 | 0.82, 0.81 |
| e0_proxy_lent_col_batch_100k_10pct | 0.97 | 0.94 |
| Top 50 of 50k rows; top 25 of 10k | 0.72, 0.76 | 0.75, 0.80 |
| One-row request on a warm workspace | 0.89 | 0.91 |
| e5_tier_Scalar and e5_tier_Sse2, all chunk sizes (10 lines) | 0.68 to 0.70 | 0.70 to 0.71 |
| e5_tier_Avx2, all chunk sizes (5 lines); e5_tier_Avx512_chunk_256 | 0.66 to 0.69; 0.85 | 0.71 to 0.77; 0.97 |
| e5_sel_bitmap, 1% to 90% kept (9 lines) | 0.66 to 0.67 | 0.88 to 0.89 |
| e5_sel_indices at 20% and 75% kept | 0.92, 0.84 | 0.97, 0.88 |
| e5_ship, 1, 2, 3 and 5 predicates at 1% kept, AVX-512 | 0.71 to 0.88 | 0.85 to 0.96 |
| filter_i64_param_64k_scalar, filter_f64_param_64k_scalar | 0.15, 0.24 | 0.16, 0.27 |

The top-k over lent batches of 1M rows has no base line in the swept targets (its bench line is
newer than base); against base built with the line added it reads 3.73 ms against 27.61 ms normal
and 4.06 ms against 27.57 ms aligned.

Slower than the published tip under both builds, 2 lines:

| Line | Against published tip | Against base | Evidence |
|---|---:|---:|---|
| cranelift_compile_key_hash | 1.09, 1.10 | 0.99, 1.10 | The line has two levels, about 140 us and about 153 us, on every side: base read 160, 140, 142, 154, 155 normal; the published tip 140 five times normal and 152 once aligned; this tip 140, 155, 154, 142, 153 normal. Of the 5,511 compiler functions in the binary (`sagax_jit`, Cranelift, the register allocator) 5,510 are instruction-identical in the two tips under both builds; the one that differs is the drop of an optional compiler, same length. No source on the path changed |
| lower_verify_encode_simple | 1.08, 1.03 | 0.99, 0.97 | A line of 1.2 to 1.3 us. No source of plan decoding, lowering, the verifier or the encoder differs between the two tips. Of the 25 functions of that path that exist out of line, 5 differ in machine code under the normal build and 4 under the aligned one (four verifier functions and the encoder entry; `check_param_type` is 79 instructions against 136 and makes the same calls), so the compiler laid the same source out differently. The two larger plans through the same functions (`_medium_3pred`, `_complex_agg_topk`) are level with the published tip normal (2.65 against 2.66 us, 3.33 against 3.35 us) and 2 to 4% faster aligned |

Not slower under both, read against the published tip: the DefraDB row page lines 1.01 to 1.02
normal and 0.96 to 0.99 aligned; the one-row request 1.00 normal and 1.03 aligned. The one-row
request was profiled at d6718a5 because it read 2.5% more cycles than the published tip there
(5,524 against 5,387 per request, with fewer instructions: 11,613 against 11,674). No function
gained more than 1% of the request. What the profile did show: 22% of the request's cycles (about
1,250 of 5,640) are `memcpy` of the run's buffers, moved by value on start, on return to the host
and on recycle (1.9 KB of scratch, a 2.9 KB driver, a 3.2 KB run). The plan has a run take "the
pipeline state and buffers" from its worker's `Workspace`; passing them as one pointer is in work.

Found on the way and fixed in this batch:

- At d6718a5 the AVX2 and AVX-512 tier lines read 3 to 15% slower than the published tip under
  both builds: the scalar kernel fix had left the vector kernels choosing the comparison kind per
  row. They now take it as a const parameter, matched once per call (the AVX2 lines above).
- The NEON kernels did not compile for aarch64 (a vector type conversion that does not exist), and
  no gate built that target. The gate and CI now lint `sagax` and the `sagax-simd` tests for
  aarch64; the NEON not-equal arm is fixed. The NEON bodies are still not run by any gate.

Comparison crate, 100M rows, two interleaved runs per side, medians in seconds:

| Query | Threads | DataFusion | Base | Published tip | This tip | Against DataFusion |
|---|---:|---|---|---|---|---:|
| filter, interpreter | 1 | 0.573 to 0.628 | 1.966, 1.954 | 1.913, 1.975 | 1.875, 1.903 | 0.31x, 0.33x |
| filter, interpreter | 36 | 0.044 to 0.046 | 0.141, 0.141 | 0.141, 0.139 | 0.130, 0.132 | 0.34x, 0.34x |
| filter, native code loaded | 1 | | 2.433, 2.413 | 2.405, 2.421 | 2.326, 2.353 | 0.25x, 0.27x |
| filter, native code loaded | 36 | | 0.160, 0.161 | 0.159, 0.156 | 0.146, 0.151 | 0.30x, 0.30x |
| groupby | 1 | 0.676 to 0.693 | 5.709, 5.726 | 5.737, 5.722 | 5.735, 5.724 | 0.12x, 0.12x |
| groupby | 36 | 0.054 to 0.060 | 0.329, 0.336 | 0.334, 0.349 | 0.325, 0.326 | 0.18x, 0.18x |
| topk | 1 | 0.103 to 0.115 | 2.667, 2.540 | 2.628, 2.658 | 0.437, 0.448 | 0.26x, 0.24x |
| topk | 36 | 0.014 to 0.015 | 0.177, 0.193 | 0.205, 0.214 | 0.049, 0.049 | 0.30x, 0.30x |

The DataFusion column is the range of its medians over the six runs; the last column is its
median over this tip's in the same run. sagax is behind DataFusion on every row. Top-k is 5.7 to
6.1 times faster than base on one thread and 3.6 to 3.9 times on 36: a row is rejected by a rank
word before any key is encoded, which also removes the 36-thread loss of the last check. Filter
is 3 to 5% faster than base on one thread and 6 to 9% on 36; group is level (its phase has not
started). Join and sort were not run at this tip; their last numbers are the baseline table.

The native filter row on 36 threads read 0.146 and 0.151 at this tip. The second level seen at
351cbc7 (0.170 to 0.188 in five of nine runs) did not appear in these two runs; its cause is
still not found and the item stays open.

## Needs the operator: the plan neither specifies nor rejects these

Not implemented until decided. Each is listed with its closest plan text in the audit, list 3.

- Late materialization, a runtime filter from join build to probe-side scan, partitioned or radix
  join and aggregate.

Decided by the operator (2026-12-04), so in scope: functions that merge per-worker partial
aggregates and sorted runs when a host runs one plan on several workers. The host owns every
thread and chooses the worker that calls them; sagax starts none. Sorted runs are specified with
phase 3, partial aggregates with phase 5.

Also decided by the operator (2026-12-04): mixed Int64 and Float64 operands use a cast primitive
followed by the Float64 primitive for arithmetic, and a compare of a column against an argument is
rewritten once per run into an exact Int64 compare; a compare of two columns of different type
keeps the per-row path. No promotion inside a primitive.

Treated as specified, so in scope: a division and remainder primitive (2.12 "arithmetic"),
string and IN primitives (2.12 "one primitive per part"), a kernel gate per input form (Phase 5
gate), ledger grants in blocks (2.9).

Open after the independent review of the specs for phases 4, 6 and 8 (2026-12-04): 31 questions,
each with its options, the nearest plan text and the steps it blocks, in the section "Open
questions for the operator" of the spec.

| Spec | Questions | Steps that wait for no answer |
|---|---:|---|
| `perf/4-join-and-group.md` | 11 | 1 to 10 (bench lines, Sum, the scalar and SIMD hash, key column hashing, aggregate primitives, the non-copying pack, the join table); 11 to 21 wait |
| `perf/6-primitives.md` | 10 | 1 and 5a on today's tree; 24 more follow earlier steps of phases 1, 2 and 7, with AVX-512 and NEON bodies built but off |
| `perf/8-native-tier.md` | 10 | 3 and 4 on today's tree; 1, 2 and 5 to 9 follow steps of phases 1, 4, 6 and 7 |

Open after the run's buffers moved behind one pointer (2026-12-04):

- A run dropped without `recycle_into` frees its buffers, and the next start on that workspace
  allocates them again (so did the code before). The plan's fixed-cost gate names "`prepare`,
  `start`, one `resume` and the drop" with no allocation. Either the run borrows the `Workspace`
  and hands the buffers back when it is dropped, which changes the type of `QueryRun`, or
  `recycle_into` stays the contract a host must follow. Today: the second.
- `PipelineDriver::new_with_scratch` and `into_scratch`, public in `sagax-vm` and re-exported by
  `sagax`, now take and return `Box<DriverScratch>`. Nothing outside the `sagax` crate calls them.

## Deferred, named by the master plan

Prefetch probing, racing primitive versions against a timer, execution on dictionary or
run-length columns, sorted `NeedKeys` requests.
