# SAGAX Delivery Status

Status of [plans/sagax.md](plans/sagax.md) and [plans/coverage-defradb.md](plans/coverage-defradb.md).
Top-level live tracker: [../status.md](../status.md).

## Component & Phase Delivery Checklist

- **Phase 0 (De-risking Experiments E1-E8 in [decs/phase0-derisking.md](decs/phase0-derisking.md))**: Measured empirically on local `x86_64` (`Intel Xeon W-2295`, `Avx512`, `FromFile`, `cranelift 0.138.0`, `Node.js v26.13.1`, `wasmtime 47.0.3`): `DEFAULT_CHUNK_CAP=1024`, `compact_threshold=0.25`, `bitmap_threshold=0.32`, SSE2 `i64` routed to scalar, Cranelift `opt_level=speed` + `regalloc_algorithm=backtracking`, D16/D17 wasm32 Interpreter + `+simd128`, Phase 5 ship policy, E7 `0.00 allocs / 0.0 B` warm 1-row hit.
- **Phase 1 (`sagax-core`, `sagax-plan`, `proofs/lean/SagaxProofs/CanonicalPlan.lean`)**: All core IDs/scalars/canonical `f64` & JSON total order, `Catalog` + `MemoryCatalog`, `Dialect` + `StandardDialect`, `Ledger`/`SpillStore`/`KeyBounds`/`JobNotifier`, canonical `PlanBuilder`/`decode_plan`, `PlanKey` with 76-byte prefix header, `TypeChecker`, `ReferenceEvaluator`, plus Lean 4 `encodeNode_injective` & `encodePlanKey_injective` (`3` crate tests + `5` core tests + `4` top-level integration tests passing).
- **Phase 2 (`sagax-data`, `proofs/lean/SagaxProofs/LayoutRoundtrip.lean`)**: Zero-copy `StringView` (`16 B`), `ChunkArena`, `ValidityBitmap`, `DataChunk::reset_for_schema` buffer reuse, `SelectionVector` with `bitmap_threshold=0.32`, staged `LayoutDecoder` (`TaggedPartList`, `FixedTuple`, `KeyTuple`, `FallbackDecoder`), zero-copy `ColumnBatch`, `SortKeyEncoder`, plus Lean 4 primitive layout round-trips (`5` crate tests + `4` top-level tests passing).
- **Phase 3 (`sagax-simd`, `sagax-vm`)**: `SimdTable` (Scalar/SSE2/AVX2/AVX-512/NEON/wasm-simd128 with SSE2 `i64` scalar fallback), complete `BytecodeVerifier`, `PlanLowerer`, `PipelineDriver` with `InList`/`Like`/adaptive filter/`StringView`/`ListPred`/`TupleCmp`/`TimeBucket`, streaming `ExternalSort`, 16-partition `ExternalHashGroupBy`, Grace-hash `HashJoin` (all 6 `JoinKind`s), `NestJoin`, `RankFusion`, `SetOp`, `Distinct`, `Unnest(List/JsonLeaves/Tokens)`, `DocIdSink`, `KeySink`, byte-split composite `encode_prefixed_sort_key` (`1` SIMD test + `3` VM tests + `7` Phase 3/6 top-level tests passing).
- **Phase 4 (`sagax-cache`)**: Wait-free `QueryCache::lookup` (`HopscotchMap`), bounded `ArrayQueue` jobs, `0o700`/`0o600` `.sgax` segments with `posix_fallocate`, `SegmentReservation`, `Copied` ledger accounting & release, carry-over eviction, lazy `VerifyDiskCode`, `RecompileStaleTag`, hottest-first queue prioritization, `load_mode_reason` (`4` crate tests + `2` top-level tests passing).
- **Phase 5 (`sagax-jit`)**: Cranelift `0.138.0` native compiler (`opt_level=speed`, `regalloc=backtracking`), zero relocations/zero traps verification, `MultiFilter` (`Int64`/`Float64`/`Bool`/`StringView` + nulls), `KeyHash` (multi-column), `FixedDecode` + `TaggedPartList` varint decode + fallback code `1`, full `CodeTag` (`flags.iter()` + `page_size`), `mlock` option, `aarch64` `sys_membarrier` `SYNC_CORE`, `probe_load_mode_with_reason`, wasm32 stub compatibility (`3` crate tests + `4` Phase 0 / `2` Phase 5 top-level tests passing).
- **Phase 6 & 7 (`sagax`, `tests/`, `pbt/`, `benches/`, `proofs/`)**: `Engine`, `Workspace`, zero-alloc warm 1-row hot hit (`0.00 allocs / 0.0 B` verified via both `phase0_alloc` bench and `#[global_allocator]` test `zero_alloc_hot_hit`), active `ShadowConfig`, bidirectional step-boundary tier switch, `27` top-level integration tests (including all `46` DefraDB computations and 1/4/16/64 thread parity), `20` `ephyra` PBT suites in release mode, `8` `benches/` binaries, `4` TLC-verified TLA+ specs in `proofs/tla/` (`24` / `846` / `7,872` / `17` distinct states green; 4 red configs fail as intended), and `4` Lean 4.36.0 modules in `proofs/lean/` (`CanonicalPlan`, `LayoutRoundtrip`, `AccumulatorLaws`, `SortKeyOrder`, 12 Lake jobs, `0` `sorry`s).

## Benchmark Summary (Release, Latest Measured)

| Benchmark | Result |
|---|---|
| `phase0_alloc::ws_prepare_hit_only` | `132.9 ns/iter`, `0.00 allocs`, `0.0 B` |
| `phase0_alloc::ws_full_1row_hit` | `1,687.6 ns/iter`, `0.00 allocs`, `0.0 B` |
| `workload_e2e::e2e_filter_project_10k` | `1.11 ms` p50 (`8.97 M rows/s`) |
| `workload_e2e::e2e_groupby_sum_10k` | `3.23 ms` p50 (`3.09 M rows/s`) |
| `workload_e2e::e2e_hash_join_5kx2k` | `10.11 ms` p50 (`494.79 K rows/s`) |
| `workload_e2e::e2e_topk_25_of_10k` | `2.05 ms` p50 (`4.87 M rows/s`) |
| `workload_e2e::e2e_warm_workspace_1row_hot_hit` | `1.68 us` p50 (`595.68 K/s`) |

## Out-of-Repo / Environment Exclusions

- **DefraDB Host Wiring (`Phase 8`, `E0`, `E5` in-host, `E6`, `E7` in-host)**: Depends on external `defradb.rs` and `regolith 0.2.5` repositories outside `/home/vcq/projects/sagax`.
- **Physical Non-x86_64 OS Hardware Matrix**: Local machine is Linux `x86_64`; `aarch64`/macOS/iOS/SELinux hardware validation requires native CI hardware (cross-check for `wasm32-unknown-unknown` is green locally).
