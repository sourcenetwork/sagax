# sagax-vs-datafusion

SAGAX against Apache DataFusion on five queries (filter, group-by, join, sort, top-k) over
`orders` (100 million rows by default) and `customers` (`orders / 100`). Standalone crate: its
own workspace and lockfile, so DataFusion appears nowhere else in the repository.

## Run

```
just bench-datafusion            # or: cd benches/datafusion && cargo bench
SAGAX_BENCH_ROWS=10000000 just bench-datafusion
cargo test                       # small-scale agreement, determinism and allocation tests
```

Exit status is 1 if any configuration disagrees with the first one of its query.

## Knobs (environment)

| variable | default | meaning |
|---|---|---|
| `SAGAX_BENCH_ROWS` | 100000000 | orders rows, at most 2^27 |
| `SAGAX_BENCH_THREADS` | available parallelism | threads of the multi-thread configuration (1T always runs too) |
| `SAGAX_BENCH_SAMPLES` | 3 | timed runs per row, after one untimed validating run |
| `SAGAX_BENCH_PAGE_ROWS` | 8192 | rows per page, a multiple of 8 |
| `SAGAX_BENCH_QUERIES` | all | comma list of `filter,groupby,join,sort,topk` |
| `SAGAX_BENCH_EXPLAIN` | off | `1` prints each DataFusion physical plan once |

## Like for like

- One copy of the bytes. Data is generated once as Arrow arrays (seeded per segment, identical
  for any thread count) and cut into zero-copy pages. DataFusion scans them through a `MemTable`;
  SAGAX reads the same buffers through `ColumnBatch` views precomputed before any timer starts.
- Same partitions. N threads means contiguous page ranges `[t*P/N, (t+1)*P/N)`: N `MemTable`
  partitions for DataFusion, one range per thread for SAGAX.
- Same settings. `lto`, one codegen unit, `target-cpu=native`, mimalloc, for both engines.
  DataFusion runs with defaults except `target_partitions` (1 on a current-thread runtime, N on
  a multi-thread runtime with N workers). SAGAX runs an interpreter-only engine and a default
  engine; the default engine gets a "native" row only if its plan compiled a native kernel.
- Memory. Neither engine spills: DataFusion's default pool is unbounded and SAGAX's spill budget
  is raised out of reach.
- Timed region. DataFusion: execute and consume every output batch (the physical plan is built
  untimed each iteration). SAGAX: run creation to the last row consumed, including thread spawn
  and the host combine step. `prepare` is outside.
- Validation. Both sides use one checksum module: a row hash over every output column, summed
  (unordered queries) or weighted by position with a descending sort-key check (ordered ones).
  Row counts and checksums must match exactly across every configuration. No tolerance.
- Rates are orders rows per second at the median; speedup is DataFusion median over the row
  median at the same thread count.

## SAGAX host combine step (bench code, not engine)

- filter, join: sum per-thread row counts and checksums. Every join thread serves all
  customer pages to its own build table.
- group-by: threads run a partial plan (COUNT, SUM); the calling thread runs a second SAGAX
  plan over the gathered partials (SUM of both, then SUM / COUNT through a projected `Div`).
  One thread runs the full plan with AVG.
- sort: each thread sorts its range into preallocated columns; the host k-way merges them
  (binary heap) into the ordered checksum. One thread streams straight into the checksum.
  The merge is bench code and is inside the timed region.
- top-k: each thread runs TopK 50; the same prepared plan runs again over the gathered rows.

Hot paths of the harness do not allocate: sinks read typed columns through the selection,
collectors and the merge heap are sized before the timer, and DataFusion batches are hashed in
place. `tests/zero_alloc.rs` pins the remaining allocations of a warm run, all inside the engine.
