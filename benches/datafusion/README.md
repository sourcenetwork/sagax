# sagax-vs-datafusion

SAGAX against Apache DataFusion on five full-table queries (filter, group-by, join, sort, top-k) over
`orders` (100 million rows by default) and `customers` (`orders / 100`), plus four request rows
(see "Request rows"). Standalone crate: its
own workspace and lockfile, so DataFusion appears nowhere else in the repository.

## Run

```
just bench-datafusion            # or: cd benches/datafusion && cargo bench
SAGAX_BENCH_ROWS=10000000 just bench-datafusion
cargo test                       # small-scale agreement, determinism and allocation tests
```

The bench prints every attempted configuration as a row with an `outcome` (`ok`, `MISMATCH`
or `ERROR: ...`) and exits non-zero if any row is not `ok`. Only `ok` rows get a ratio. Measured
results are not included here; they are added from a full 100 million row run.

## Knobs (environment)

| variable | default | meaning |
|---|---|---|
| `SAGAX_BENCH_ROWS` | 100000000 | orders rows, at most 2^27 |
| `SAGAX_BENCH_THREADS` | available parallelism | threads of the multi-thread configuration (1T always runs too) |
| `SAGAX_BENCH_SAMPLES` | 5 | timed runs per row, after one untimed validating run |
| `SAGAX_BENCH_PAGE_ROWS` | 8192 | rows per page, a multiple of 8 |
| `SAGAX_BENCH_QUERIES` | all | comma list of `filter,groupby,join,sort,topk,req_one,req_point,req_filter,req_topk` |
| `SAGAX_BENCH_REQUEST_ROWS` | 10000 | rows of the request collection, at least 1 |
| `SAGAX_BENCH_REQUESTS` | 1000 | requests per timed sample of a request row, at least 1 |

## Reading the report

- Each row shows min, median and max of its samples. The ratio is the DataFusion median over
  the row median at the same thread count (above 1 is faster than DataFusion).
- The DataFusion physical plan of every query at every thread count is printed before its
  rows, outside any timed region, so the join mode (CollectLeft or Partitioned) is on record
  next to the numbers. Join thresholds are DataFusion defaults.
- The join SQL names `customers` first, so customers is the build side by the query's own
  order, as in the SAGAX plan, without relying on DataFusion's statistics-driven input swap.
- Two DataFusion rows run the join. `datafusion` uses DataFusion's defaults, under which a
  dense integer build key is replaced by a direct array lookup instead of a hash table.
  `datafusion (hash table)` sets `perfect_hash_join_small_build_threshold` to 0 and
  `perfect_hash_join_min_key_density` to `f64::MAX`, which switches that lookup off so the join
  probes a hash table as SAGAX does. Both rows are checked against the SAGAX answer; the ratio
  column compares with the default row only.
- SAGAX rows: `sagax interp` is `LoadMode::InterpreterOnly`. `sagax jit-loaded` is the default
  engine, run only when a kernel was compiled for the plan (`PreparedPlan::has_native_code()`).
  Whether that kernel executes on a given input path is not observable through the public API
  today, so the label claims only that native code was loaded. The default engine is the
  jit-loaded configuration.

## Like for like

- One copy of the bytes. Data is generated once as Arrow arrays (seeded per segment, identical
  for any thread count), each page with its own compact buffers, so DataFusion's batch
  statistics are the page's real size. DataFusion scans the pages through a `MemTable`; SAGAX
  reads the same buffers through `ColumnBatch` views precomputed before any timer starts. Both sides validate strings once, when the data is built
  (`StringArray::new` checks offsets and UTF-8; SAGAX's `ColumnBatch::checked` does the same).
- The dataset depends on `SAGAX_BENCH_PAGE_ROWS`, so checksums differ across page sizes.
- Same partitions. N threads means contiguous page ranges `[t*P/N, (t+1)*P/N)`: N `MemTable`
  partitions for DataFusion, one range per thread for SAGAX.
- Same settings. `lto`, one codegen unit, `target-cpu=native` (from `.cargo/config.toml`; a
  user-set `RUSTFLAGS` overrides that file and drops it), mimalloc, for both engines.
  DataFusion runs with defaults except `target_partitions` (1 on a current-thread runtime, N on
  a multi-thread runtime with N workers).
- Memory. Neither engine spills: DataFusion's default pool is unbounded and SAGAX's spill budget
  is raised out of reach.
- Timed region. DataFusion: execute and consume every output batch (the physical plan is built
  untimed each iteration). SAGAX: the start messages to the persistent workers to the last row
  consumed, including the host combine step. `prepare`, the worker pool and its workspaces are
  created outside.
- Validation. Both sides use one checksum module: a row hash over every output column, summed
  (unordered queries) or weighted by position with a descending sort-key check (ordered ones).
  Row counts and checksums must match exactly across every configuration. No tolerance.
- Rates are orders rows per second at the median.

## Request rows

A request row runs one small query over a small in-memory collection, many times back to back,
the shape of one request served on one core. One timed sample is `SAGAX_BENCH_REQUESTS` complete
executions; the report shows the median sample divided by that count as the time per request,
next to the sample median. Request rows always run at one thread, once, whatever
`SAGAX_BENCH_THREADS` says.

- Collections. `docs` is the first `SAGAX_BENCH_REQUEST_ROWS` rows of `orders` (all of them if the
  table is smaller); `one` is the first row. Both are zero-copy slices of the main pages, so both
  engines read the same buffers. Each request row is registered in its own one-partition session
  as table `orders`, and the SAGAX side reads the same slices as pages checked once.
- `req_one`: `SELECT id, dept, amount FROM orders WHERE id = '<key>'` over `one`; one row in, one
  row out, so it shows the per-request overhead of each engine. `req_point`: the same query over
  `docs`; request `i` asks for the id of row `(i * 7919) % rows`, so every request returns exactly
  one row. Neither engine has an index: both read every row of the collection. `req_filter`: the
  filter query above over `docs`. `req_topk`: the top-k query with `LIMIT 25` over `docs`.
- Timed, on both sides: executing the prepared request and folding every output row into the
  shared checksum. Not timed on either side: parsing, planning, optimizing, preparing. DataFusion
  builds one fresh physical plan per request before the clock starts, and the timed region is one
  runtime entry that executes the plans one after another (one partition, so each stream is
  consumed directly, with no task per request). SAGAX prepares the plan once and runs it once per
  request with that request's id as a parameter. Each request is checked on its own and the
  outcomes are added, so the agreement check covers every request.
- No shortcut. None of the four queries is a bare aggregate, so nothing can be answered from
  row-count statistics. The harness fails a DataFusion row unless its plan, executed once, has
  no `PlaceholderRowExec` or `EmptyExec`, has exactly one leaf (the memory source) with no limit
  pushed into it and an exact row statistic equal to the collection size. The memory source
  records no row metric, so the check is structural for every row and measured through the
  filter's input count for the three filter rows; the top-k row has no measured input count. On
  the SAGAX side the row fails unless the run statistics (`RunStats::total_rows_in`) report every
  row read by one request. `SAGAX_BENCH_REQUESTS` is at most 100000 (one plan per request is held).
- Scope. These rows measure one request on one core over an in-memory columnar collection. They
  do not measure the row-encoded pages a document database keeps, which DataFusion cannot read.

## SAGAX host orchestration (bench code, not engine)

The engine has no intra-query parallel operators, so the N-thread runs are orchestrated by the
harness: a pool of N worker threads per prepared plan, each owning its workspace and sinks, and
a host step that combines their outputs. The host step is inside the timed region.

- filter, join: sum per-thread row counts and checksums. Every join thread serves all
  customer pages to its own build table.
- group-by: threads run a partial plan (COUNT, SUM); the calling thread runs a second SAGAX
  plan over the gathered partials (SUM of both, then SUM / COUNT through a projected `Div`).
  One thread runs the full plan with AVG.
- sort: each thread sorts its range into host-owned columns; the host k-way merges them
  (binary heap) into the ordered checksum. One thread streams straight into the checksum.
- top-k: each thread runs TopK 50; the same prepared plan runs again over the gathered rows.
- The sort collectors are allocated and first touched in the warm-up and reused by every timed
  run, while DataFusion allocates its sorted output inside every timed run. This design
  difference favours SAGAX by a small amount.
- Per-worker sinks are owned by their worker thread while a run is in flight (moved there and
  back by message), so no state written per row is shared between threads.

## Allocation

Sinks read typed columns through the selection, collectors and the merge heap are sized before
the timer, and DataFusion batches are hashed in place. `tests/zero_alloc.rs` covers only the
1-thread interpreter filter run: it pins the allocations of one warm run, all inside the
engine, counted per 1024-row chunk. It says nothing about join, sort, aggregate or N-thread
runs.
