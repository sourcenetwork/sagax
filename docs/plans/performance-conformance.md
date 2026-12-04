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
| 1 | spec written and decided; steps 1 to 3 in progress | | |
| 2 | spec written; waits for phase 1 | | |
| 3 | spec written (with 2): bounded keys, ties settled on full values read in place, merge of per-worker parts | | |
| 4 | spec written and decided | | |
| 5 | spec written (with 4) and decided | | |
| 6 | spec written and decided | | |
| 7 | spec written | | |
| 8 | spec written | | |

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

## Deferred, named by the master plan

Prefetch probing, racing primitive versions against a timer, execution on dictionary or
run-length columns, sorted `NeedKeys` requests.
