# Changelog

## 0.2.0

### Added

- **Identity-agnostic bitmask access control (`PlanNode::AccessGate`, `StageOp::AccessGate`,
  `Step::NeedAccessMask`, `AccessMaskRequest`, `ResumeInput::AccessMask`,
  `ResumeInput::MaskedPage`, `AccessGateMode`).** Plans stay free of caller identity and policy
  state so one compiled artifact (bytecode and native code) is shared across all identities. Each
  run selects `AccessGateMode::Filter` (default, fail-closed), `AccessGateMode::AllowAll`, or
  `AccessGateMode::DenyAll` before the first `resume` via `set_access_mode` (which returns
  `Err(SagaxError::Protocol)` if called mid-run). `AccessGateMode::DenyAll` denies rows on every
  plan, whether or not it contains an `AccessGate`. `AccessGate` exposes active candidate row IDs
  via `pending_access_ids()` and `AccessMaskRequest` (`pipeline_idx`, `op_index`, `id_col`,
  `row_count`) and filters chunks with a bitmask.
- **Binding scan-level pre-masking via `ResumeInput::MaskedPage`.** A page mask supplied by the
  host is always applied at scan decode before layout decoding and excludes masked-out rows from
  scan `Limit`/`Offset` counts. When a pipeline has a scan-level `_version` `AccessGate` reachable
  without crossing a `Limit`, join, unnest, host step, or fallible expression, `MaskedPage` in
  `Filter` mode skips that gate while every other `AccessGate` in the plan still runs.
- **`PreparedPlan::eval_single_doc_with_access` and `KeptPlan::eval_single_doc_with_access`.**
  Evaluate gated (and ungated) plans against a single `RowEntry` with an explicit `AccessGateMode`
  and gate callback, while `eval_single_doc` fails closed with a typed protocol error on gated
  plans.
- **`Engine::close` and `QueryCache::close` release the cache directory without waiting.**
  A `.sgax` directory is held by an advisory `flock` on `<dir>/.sgax.lock` for as long as its cache
  lives, so a host that closed a database could not reopen its own directory in the same process:
  the second open failed with `cache directory is locked by another process`. `close` returns a
  `CloseOutcome`: when no job holds the segment store it drops the store, releases the directory
  lock, clears cached plans, returns their ledger bytes, flushes retired native kernels and drains
  deferred releases before returning `Closed`; when a background store job holds the store it
  returns `HandedOff` at once and the job's guard finishes the same close on its own thread, so
  `close` called from a callback inside that job never waits on itself. `is_closed` becomes true
  only in the final state, once the directory lock is released and the cache is empty; `close` is
  idempotent. A run holds no executable mapping across resume calls: a run paused across `close`
  finishes on the interpreter with the same rows, and a resume already inside a native call keeps
  its mapping alive, and charged to the ledger, until that call returns and `run_job` drains it.
- **A closed engine refuses further work with `SagaxError::CacheClosed`.** `prepare`,
  `prepare_workspace`, `import_plan_artifact`, `eval_single_doc`, and starting a `KeptPlan` that
  outlived its engine return a typed error rather than panicking, and `run_job` runs no normal jobs
  after `close` while still draining late deferred mapping releases.

### Changed

- **`SagaxError` is now `#[non_exhaustive]` and `Clone`.** Adding future error variants will no
  longer break exhaustive matches in downstream crates, and a run can keep the error it returned.
- **Host-facing plan/execution enums are `#[non_exhaustive]` and `BYTECODE_VERSION` is bumped
  from `2` to `3`.** Added `#[non_exhaustive]` to `PlanNode`, `StageOp`, `Step`, `ResumeInput`,
  `AccessGateMode`, and `AccessMaskRequest`, and bumped `BYTECODE_VERSION` for the new
  `PlanNode::AccessGate` and `StageOp::AccessGate` wire tags.
- **A run that returned an error is over.** Every later `resume` returns the same error, emits
  nothing and does no work; start a new run to go on. Before, a host could retry the failed page
  and the run went on from the state the error left, which could finish `Done` with the rows of
  earlier pages missing. `QueryRun::resume` and `PipelineDriver::resume` document it.
- **`ExecutionKnobs::chunk_cap` outside `1..=1,024` is refused when a run starts** with the new
  `SagaxError::InvalidKnobs`, where it was clamped without a word. `effective_chunk_cap` is gone:
  the cap is the one given.
- **Owned executable mappings and shared `Arc<SegmentReservation>` lifetimes (`sagax-jit`,
  `sagax-cache`).**
  - `SegmentReservation::map_readonly_file_at` now takes `&Arc<Self>` and rejects overlapping
    `MAP_FIXED` ranges so reservations stay mapped until the last live mapping drops and cannot be
    overwritten or double-unmapped.
  - Removed raw pointer helpers `ExecutableMapping::into_raw` and `ExecutableMapping::unmap_raw`,
    and removed `SegmentStore::notify_mapping_released`.
  - Replaced `ArrayQueue<MappingRelease>` with the lossless `ReleaseQueue` (fast ring plus
    unbounded overflow spill) and updated `SegmentMapping::new`, `SegmentMapping::new_with_copied`,
    `SegmentStore::open`, `SegmentStore::load_from_disk`, `SegmentStore::write_batch`, and
    `MappingRelease` to carry owned `ExecutableMapping` handles and RAII ledger /
    `SegmentDiskRetirement` accounting.
  - `QueryCache::close` and `Engine::close` hand off to an in-flight background store job rather
    than waiting for it, `store_poisoned_refusals` counts store acquisitions refused after a job
    panicked while holding the store, `run_job` flushes and drains any retired kernels when a job
    ends so an idle job thread never holds retired code, and `ReleaseQueue` uses `kovan-queue`'s
    unbounded `SegQueue` for its overflow instead of a hand-written stack.
  - `PlanRecord::publish_kernel` returns a `Result`: a kernel with an entry outside its mapped code
    is refused, and its plan runs on the interpreter.
- **`RunStats` is `#[non_exhaustive]` and records `max_blocking_chunk_rows`.**
- **Per-stage `Limit` counters and scoped termination.** Stacked `Limit` operators maintain
  independent `(seen, emitted)` counters, `LIMIT 0` pipelines (without an earlier `HostStep` or
  fallible expression) short-circuit before scanning while preserving blocking sinks, and an
  exhausted `Limit` stops only stages below it so upstream joins above the limit emit all matches.

### Fixed

- **A filtered blocking pipeline no longer overflows the chunk cap, drops join-end packed rows,
  or releases spilled join reader pages under a live final chunk.**
  A filter that keeps few rows packs its survivors before a blocking operator, and the pack was
  handed on only after it had passed the chunk cap; it now goes on before the chunk that would
  take it past the cap, and `ColumnVector::has_long_view_from` now inspects nested `List` columns
  too. Rows emitted during `finish_joins` (spilled join passes and unmatched build rows of Right
  and Full outer joins) are flushed from the sparse pack before each join table is released, and
  spilled join finalization keeps its reader pages and large buffers live across the final
  non-empty chunk until the next call releases them.
- **A stage that makes several rows of one no longer hands later stages a chunk wider than the
  chunk cap.** Unnest, a lookup join, a host step and the probe of a hash join (in memory or
  spilled, and its drain of unmatched build rows) emit at most `chunk_cap` rows per chunk and keep
  the rest, in order, for the next chunk, across work budgets and calls, so a chunk of 1,024
  rows or more, or of 65,536 or more, never exists. Before, such a chunk was a wrong sum (a
  selection vector addresses 65,536 rows) or an error, and one document whose list held more than
  1,024 values could not be read. A chunk wider than the cap that reaches a blocking sink anyway
  is an `Execution` error, never a wrong read.
- **A run that never packs no longer resets its pack at its end.** Only a run that wrote a pack
  pays to reset it.

## 0.1.1

### Fixed

- **A build without the `jit` feature has no Cranelift in it.** `sagax` and `sagax-cache` took
  `sagax-jit` with its default features, so `default-features = false` on `sagax` still compiled
  the code generator, on wasm too. They now take it without, and `jit` alone turns it on.
- **`sagax-jit` compiles without its `jit` feature.** One module of the compiler was not behind
  the feature.

### Changed

- Tests that need machine code run only with the `jit` feature, so the test suite passes without
  it. `just no-jit` (in `just gate` and in CI) builds and tests that configuration and fails if
  Cranelift is in its dependency graph.

## 0.1.0

The first release. SAGAX compiles query plans once, runs them vector-at-a-time on your own
threads, and swaps in Cranelift machine code once a plan gets hot. It is a library, not a runtime:
the host owns storage, layouts, transactions and threads.

### Added

- **`sagax`**: the engine. `prepare` a plan once, run it many times, each run a sequence of
  `resume` calls that ask the host for pages and emit rows to a sink.
- **`sagax-core`**: the core types, the error enum and the plug traits a host implements.
- **`sagax-plan`**: typed query plans, the plan builder, plan keys, the type checker and the
  reference evaluator.
- **`sagax-data`**: string views, validity bitmaps, selection vectors, row layouts, column batches
  and normalized sort keys.
- **`sagax-simd`**: the per-CPU-tier primitives shared by the interpreter and the native tier
  (scalar, SSE2, AVX2, AVX-512, NEON, simd128).
- **`sagax-vm`**: the register bytecode, its verifier and lowerer, the vectorized interpreter, the
  blocking operators with spill, and the resumable driver.
- **`sagax-jit`**: the Cranelift native tier, its checker and the executable memory loader.
- **`sagax-cache`**: the shared lock-free query cache, its segment files, crash recovery and
  eviction.
