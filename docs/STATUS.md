# Delivery Status: sagax

Root tracker: [../status.md](../status.md).
Master plan: [plans/sagax.md](plans/sagax.md).
Summary table: [plans/STATUS.md](plans/STATUS.md).
Updated: 2026-12-02 (Step 3 Complete).

---

## Workspace Crates & Dependencies

- [x] `crates/sagax-core`: core types (`DataType`, `ScalarValue`, `JsonValue`, `ParamValue`), errors, `Catalog`, `Dialect` (`StandardDialect`), `Ledger` (`CappedLedger`, `UnlimitedLedger`, `MemoryGrant`), `SpillStore` (`MemorySpillStore`), `JobNotifier`, `RunStats`, `OpCounters`.
- [x] `crates/sagax-plan`: canonical single-pass `PlanBuilder` / `decode_plan`, `PlanKey`, `PlanSpec` IR, `TypeChecker`, and `ReferenceEvaluator` mathematical oracle.
- [x] `crates/sagax-data`: 16-byte `StringView` (inline <= 12B prefix + heap/arena pointer), `ChunkArena`, `ValidityBitmap`, `SelectionVector`, `DataChunk` (`reset_for_schema`), `ColumnBatch` / `ColumnBufferRef`, declarative `LayoutRegistry` (`TaggedPartList` for `DFV\x01`, `FixedTuple`, `KeyTuple`) with staged decode + `FallbackDecoder`, and order-preserving `SortKeyEncoder`.
- [x] `crates/sagax-simd`: per-CPU-tier dispatch (`SimdTable::detect`, `SimdTier::{Scalar, Sse2, Avx2, Avx512, Neon, Simd128}`) for `i64`/`f64` arithmetic, flat/bitmap filters (with SSE2 `i64` routed to scalar per E5), reductions, bitmap logical ops, and `f32` embedding distance (`dot`, `euclidean`, `cosine`).
- [x] `crates/sagax-vm`: target-independent bytecode + serializer + full `BytecodeVerifier` (def-before-use + cross-pipeline schemas), `PlanLowerer` (staged decode scheduling, fused ops, pipeline cutting), vectorized interpreter (`bitmap_threshold=0.32`, `PreparedParamTables` for `InList`/`Like`, `Dialect::eval_vector`, adaptive filter reordering, SIMD dispatch, `NativeHooks::multi_filter`), streaming blocking operators (`ExternalSort` k-way merge, `BoundedTopK`, 16-partition `ExternalHashGroupBy`, Grace-hash `HashJoinTable`, `NestJoinState`, `DistinctState`, `SetOpState`, `RankFusionState`), and resumable `PipelineDriver` with `DriverScratch`.
- [x] `crates/sagax-jit`: Cranelift `0.138.0` tier (`MultiFilter` over `Int64`/`Float64`/`Bool`/`StringView` + null bitmaps, multi-column `KeyHash`, `FixedDecode`, `TaggedPartList` varint decode + fallback guard), `opt_level=speed` + `regalloc_algorithm=backtracking`, hard zero-relocation and zero-trap-site compile gate, full `CodeTag` (`flags.iter()`), `HelperTable` (`catch_unwind` FFI guards + `cmp_canon_f64`), `SegmentReservation` (`PROT_NONE` + `MAP_FIXED`), optional `mlock`, Linux `aarch64` `sys_membarrier` (`SYNC_CORE` + expedited fallback), `probe_load_mode_with_reason`, and zero-warning `--target wasm32-unknown-unknown --no-default-features`.
- [x] `crates/sagax-cache`: `kovan` wait-free query cache (`HopscotchMap`, `Atom`, `AtomOption`, `ArrayQueue`), `.sgax` segment file store with `0o700`/`0o600` perms, `posix_fallocate` (+ zero-chunk fallback), BLAKE3 keyed MAC + encrypted plan storage, lazy `VerifyDiskCode`, stale-tag background recompilation, hottest-first compile priority, batched `write_batch` (1 `sync_file`/segment), `Copied` ledger release tracking, and carry-over segment eviction.
- [x] `crates/sagax`: unified top-level facade (`Engine`, `EngineBuilder` with `.key_bounds`/`.shadow`/`.force_jit_multi_filter`, zero-alloc `Workspace` / `prepare_workspace` / `start_in_workspace` / `recycle_into`, `PreparedPlan`, `QueryRun` with bidirectional step-boundary tier switch & active `ShadowConfig`, `EngineMetricsSnapshot`, re-exports of all workspace crate APIs).
- [x] Top-level workspace dependencies normalized once in [Cargo.toml](../Cargo.toml) on latest compatible versions:
  - `kovan 0.2.6`, `kovan-map 0.2.6`, `kovan-queue 0.2.6`
  - `cranelift-codegen 0.138.0`, `cranelift-frontend 0.138.0`, `cranelift-native 0.138.0`
  - `blake3 1.8.9`, `rapidhash 4.5.1`, `thiserror 2.0.21`, `libc 0.2.191`, `ephyra 0.0.1` (`pbt/`).

---

## Phase-by-Phase Delivery Checklist

### Phase 0: De-Risking Experiments (E0 to E8)

- [x] **E1 (partial: Linux x86_64)**: verified Cranelift `0.138.0` emits `0` relocations and `0` trap sites across `MultiFilter`, `KeyHash`, and `FixedDecode` (`sagax-jit` + `benches/sgax_persistence`).
- [x] **E2 (partial: Linux x86_64)**: verified `LoadMode::FromFile` execution from synced read-only `.sgax` cache segments (`sagax-jit`, `sagax-cache`, `benches/sgax_persistence`).
- [x] **E3 (local)**: verified torn, zeroed, reordered, and bit-flipped `.sgax` segment records are rejected by digest checks (`sagax-cache`, `pbt/cache_crash`, `pbt/sgax_file`).
- [x] **E4 (local)**: measured plan lowering + Cranelift compile latency (`59.7 us` to `173.1 us` on host; cold `Engine::prepare` `2.88 us`).
- [x] **E5 (local matrix)**: benchmarked `SimdTier` x86_64 sweeps (`Scalar`, `Sse2`, `Avx2`, `Avx512`) vs Cranelift native kernels and locked `bitmap_threshold = 0.32`, SSE2 `i64` scalar fallback, and Phase 5 ship policy ([decs/phase0-derisking.md](decs/phase0-derisking.md)).
- [x] **E7 (in-repo zero-alloc)**: eliminated all warm hot-hit heap allocations via `Workspace` scratch pooling (`ws_prepare_hit_only` `134.4 ns` / `0.00 allocs`, `0.0 B`; `ws_full_1row_hit` `1,743.8 ns` / `0.00 allocs`, `0.0 B` vs baseline `51 allocs` / `2,052 B`).
- [x] **E8 (local headless runtimes)**: benchmarked `Node.js v26.13.1`, `wasmtime 47.0.3`, `wasm-opt 130` with `wasm32 +simd128` (locked D16 Interpreter-only on wasm32, D17 `opt-level=3 +simd128`).
- [ ] **E0**: profile `defradb.rs` (`query_e2e`, `filter`, `document_read`) in host repo to split parse/decode/await/eval breakdown (requires `defradb.rs` workspace).
- [ ] **E1 (aarch64)**: run zero-reloc / zero-trap verification on Linux `aarch64` / macOS `arm64`.
- [ ] **E2 (multi-OS / security policies)**: test `FromFile` vs `Copied` on Linux `aarch64`, `noexec` mounts, 16/64 KiB page kernels, SELinux enforcing, and macOS Hardened Runtime entitlements.
- [ ] **E5 (in-host)**: benchmark `sagax` vectorized filter directly inside `defradb.rs` against existing filter implementation, plus physical NEON / browser sweeps.
- [ ] **E6**: compare `regolith 0.2.5` `TxnCursor::next_page`, single-buffer cursor, and batched `multi_get` allocation counts (requires `regolith` repo / D7 decision).
- [ ] **E7 (in-host)**: compare 1-document end-to-end cost against `defradb.rs` (requires `defradb.rs`).
- [ ] **E8 (browser UI)**: measure wasm32 interpreter in live browser engines beyond local Node.js V8 / wasmtime.

### Phase 1: Plan IR, Types, Canonical Key, Dialect & Reference Evaluator

- [x] Parameter-free canonical `PlanSpec` IR (`Expr::Param(u16)` slots only; no literal argument values in plan bytes).
- [x] Scalar, JSON (`JsonValue`), `List`, `Timestamp`, and `FixedVector` types with total ordering and deterministic hashing.
- [x] Single-pass `PlanBuilder` writing directly into reusable worker scratch memory + verified `decode_plan`.
- [x] Digest-backed `PlanKey` combining catalog version, layout digest, dialect digest, and canonical plan bytes.
- [x] `TypeChecker` validating field bounds, nullability, operators, casts, JSON ops, distances, and nested joins.
- [x] Pluggable `Dialect` trait + `StandardDialect` built-ins.
- [x] Full row-at-a-time `ReferenceEvaluator` oracle over `ReferenceHost`.
- [ ] Lean proof of canonical plan encoding injectivity and round-trip.

### Phase 2: Layouts, Row Pages, Column Batches, Views & Vectors

- [x] 16-byte `StringView` (4B prefix + 8B inline tail or pointer) with prefix-first equality/ordering and `ChunkArena` storage.
- [x] `ValidityBitmap`, `SelectionVector` (`Indices` and `Bitmap` modes), `ColumnVector`, and `DataChunk` compaction.
- [x] Lent Arrow-compatible `ColumnBatch` / `ColumnBufferRef` zero-copy loader (`Utf8`, `Binary`, `Int64`, `Float64`, `Bool`, `Timestamp`, `FixedVector`, `Json`).
- [x] Declarative `LayoutRegistry` supporting `TaggedPartList` (`DFV\x01`-compatible), `FixedTuple`, and `KeyTuple`.
- [x] Staged decoding + `scatter_dense_col` + bounds-checked decoding routing malformed payloads safely to `FallbackDecoder`.
- [x] `SortKeyEncoder` producing lexicographic byte keys preserving `NullsFirst`/`NullsLast` and `Asc`/`Desc` across all types.
- [ ] Lean round-trip proof per layout primitive.

### Phase 3: Bytecode, Interpreter, SIMD, Effect Driver, Engine & In-Memory Cache

- [x] Target-independent `u16`-slot `BytecodeProgram`, canonical encode/decode, and `BytecodeVerifier`.
- [x] `PlanLowerer` with pipeline cutting, predicate-before-output staged decode scheduling, and fused register opcodes.
- [x] Vectorized `eval_filter_stage` with non-fallible segment drop-rate predicate reordering, zero-alloc SIMD / `StringView` fast paths, and Cranelift `NativeHooks::multi_filter` dispatch.
- [x] Per-CPU-tier `SimdTable` implementations (`scalar`, `sse2`, `avx2`, `avx512`, `neon`, `wasm32 simd128`).
- [x] Resumable `PipelineDriver` (`resume` -> `Step::{NeedPage, NeedKeys, Host, Yield, Done}`) with `pending_chunks` slice continuation and monotonically scoped `page_cursor`.
- [x] Shapes required by document stores: nested `NestJoin` (sorted + limited child lists), `KeptInput`, `Unnest` (`List` and `Json`), JSON path/contains/has_key, distance metrics, host sources (`HostSource`, `HostStep`), lookup joins (`Inner`, `Left`, `Semi`, `Anti`), reverse scans, `OpCounters`, `RunStats`.
- [x] Lock-free `Engine` / `Workspace` + `kovan` wait-free query cache lookup and worker-offloaded job queue (`AddRecord`, `CompileNative`, `FlushSegment`, `VerifyDiskCode`, `RetireMapping`).
- [x] TLA+ model of `PipelineDriver` effect protocol and `kovan` cache find-or-add protocol (`formal/tla/PipelineDriver.tla`, `CacheFindOrAdd.tla`, TLC green + red checks pass).

### Phase 4: Persistent `.sgax` Disk Cache, Recovery & Eviction

- [x] Bounded `CacheConfig::dir` builder enforcing `MIN_SEGMENTS = 4`, `max_bytes`, `max_memory`, and page-aligned segment sizing.
- [x] `.sgax` segment header, record framing, BLAKE3 content + optional keyed integrity MAC, and optional plan encryption at rest.
- [x] Startup directory recovery, newest-first deduplication, `warm_on_open` full code digest verification, and stray file cleanup.
- [x] Memory and disk cap eviction with generation pinning and `kovan` epoch-protected `SegmentMapping` retirement (`ArrayQueue` deferred unmap off workers).
- [x] TLA+ model of write, load, evict, release, and recover protocol (`formal/tla/CacheDiskLifecycle.tla`, TLC green + red checks pass).
- [ ] Cross-target identical bytecode digest CI assertion across `x86_64`, `aarch64`, macOS, iOS, and `wasm32`.

### Phase 5: Cranelift Native Compilation Tier

- [x] Cranelift `0.138.0` compilation for `MultiFilter`, `KeyHash`, and `FixedDecode`.
- [x] Hard rejection of any compiled artifact emitting `> 0` relocations or `> 0` trap sites.
- [x] Full `CodeTag` (epoch, bytecode version, ISA, pointer size, page size, CPU features, Cranelift settings, helper table digest) verification before execution.
- [x] Hot-plan compilation scheduling, asynchronous step-boundary tier switch, and executable loader probing (`FromFile` vs `Copied` vs `InterpreterOnly`).
- [x] Empirical x86_64 benchmark comparison (`col_batch_100k_3pred_i64`: AVX-512 SIMD interpreter `1.08 ms` / `92.24 M/s` vs native 3-term `MultiFilter` `1.28 ms` / `78.35 M/s`, verifying when short-circuiting AVX-512 interpreter outperforms mask-materializing native code).

### Phase 6: Blocking Operators, Spill, Joins & Set Operations

- [x] `ExternalSort` on `SortKeyEncoder` byte keys with k-way run merging backed by `Ledger` + `SpillStore`.
- [x] `BoundedTopK` heap bounded by `limit + offset`.
- [x] `ExternalHashGroupBy` open-addressed hash table with arrival order preservation, optional group member row storage, `CountDistinct`, `Sum`, `Avg`, `Min`, `Max`, and spill replay.
- [x] `HashJoinTable` with 1-byte top-hash fingerprint tags and zero-alloc `probe(&[ScalarValue])`.
- [x] `NestJoinState`, `DistinctState`, `SetOpState` (`Union`, `UnionAll`, `Intersect`, `Except`), and `RankFusionState` (reciprocal rank fusion + tiebreak).
- [x] TLA+ model of the spill protocol (`formal/tla/SpillProtocol.tla`, TLC green + red checks pass).
- [ ] Lean proofs of accumulator merge laws.

### Phase 7: Hardening, Property Tests, Benchmarks & Gate

- [x] Shadow verification mode (`ShadowConfig`) + `report_shadow_mismatch` automatic native fallback.
- [x] `EngineMetricsSnapshot` covering cache hits/misses, memory/disk usage, compile counts/rejections, dropped jobs, write failures, load mode, SIMD tier, and shadow mismatches.
- [x] 26/26 workspace integration & unit tests passing across all 8 crates (`cargo test --workspace --offline`).
- [x] 18/18 `ephyra` property-based test suites passing in release mode (`pbt/`).
- [x] 5 real-life benchmark suites running cleanly in top-level [benches/](../benches/Cargo.toml).
- [x] All workspace gates green: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --offline -- -D warnings`, `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --offline`, `--no-default-features` build check, <= 1,000 lines per source file (max `793` lines), zero `std::sync::Mutex`/`RwLock` in `crates/`.

### Phase 8: Host Integration (`defradb.rs` & `regolith`)

- [ ] Host design package in `defradb.rs` (`reqs/`).
- [ ] Single typed query plan shared between `defradb.rs` execution and explain paths.
- [ ] Whole-page async read API returning `RowEntry` pages + `_doc_id`, `_deleted`, `_version` per await.
- [ ] Batched point reads (`lookup_keys`) replacing per-document awaited reads.
- [ ] Worker `Workspace` ownership + blocking pool job runner for `Engine::run_job`.
- [ ] Parity verification against `defradb.rs` existing engine and Go `testo` corpus.

---

## Deferred Items (Post-0.1)

- [ ] Windows target support (directory locking, unlinking open mapped files, unwind table registration).
- [ ] Browser secondary compiled Wasm module tier (open decision D16 / experiment E8).
- [ ] Alternative narrower-entitlement macOS copied-code JIT path.
- [ ] Plan variant selection by cardinality/selectivity histogram.
- [ ] Shipping & cross-node `.sgax` cache pack import/export (open decision D12) and content-derived per-entry plan keys.
- [ ] Request-byte lookup skipping parsing/planning (open decision D13).
- [ ] Direct execution over dictionary / RLE compressed columns without host expansion.
- [ ] Batch matching across many `KeptPlan` subscriptions simultaneously.

---

## Real-Life Benchmark Snapshot (Host: Linux x86_64, `Avx512`, `FromFile`)

Measured via `cargo bench --manifest-path benches/Cargo.toml --offline`:

| Benchmark | p50 Latency | Throughput |
|---|---|---|
| `plan_builder_canonical_encode` | `79.9 ns` | `12.51 M plans/s` |
| `engine_prepare_kovan_hit_1t` | `86.1 ns` | `11.61 M prepares/s` |
| `engine_prepare_kovan_hit_8t_concurrent` | `136.43 ms` (`800k` ops) | `5.86 M prepares/s` |
| `engine_prepare_cold_miss_full_compile` | `2.88 us` | `346.62 K compiles/s` |
| `dfv_row_pages_100k_sel_~1pct` | `16.58 ms` | `6.03 M rows/s` |
| `lent_col_batch_100k_sel_~1pct` | `6.58 ms` | `15.20 M rows/s` |
| `dfv_row_pages_100k_sel_~10pct` | `18.49 ms` | `5.41 M rows/s` |
| `lent_col_batch_100k_sel_~10pct` | `7.99 ms` | `12.52 M rows/s` |
| `col_batch_100k_3pred_i64_simd_interp` | `1.08 ms` | `92.24 M rows/s` |
| `col_batch_100k_3pred_i64_cranelift_native` | `1.28 ms` | `78.35 M rows/s` |
| `sum_i64_64k_scalar` vs `host_simd` | `9.21 us` vs `6.72 us` | `7.11 G/s` vs `9.75 G/s` |
| `dot_f32_4096x768d_scalar` vs `host_simd` | `3.45 ms` vs `736.69 us` | `1.19 M/s` vs `5.56 M/s` |
| `agg_groupby_50k_rows_1k_groups_3aggs` | `9.27 ms` | `5.39 M rows/s` |
| `hash_join_50k_orders_x_10k_customers` | `34.64 ms` | `1.44 M rows/s` |
| `sort_full_50k_rows_desc` | `21.34 ms` | `2.34 M rows/s` |
| `topk_50k_rows_limit_50_desc` | `9.35 ms` | `5.35 M rows/s` |
| `cranelift_compile_fixed_decode_6cols` | `59.74 us` | `16.74 K/s` |
| `cranelift_compile_multi_filter_3terms` | `173.09 us` | `5.78 K/s` |
| `sgax_restart_recovery_and_verify_16_plans` | `268.44 us` | `59.60 K/s` |
