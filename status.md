# SAGAX Delivery Status

Live status tracker for [docs/plans/sagax.md](docs/plans/sagax.md) and [docs/plans/coverage-defradb.md](docs/plans/coverage-defradb.md).
Detailed phase breakdown: [docs/STATUS.md](docs/STATUS.md) and [docs/plans/STATUS.md](docs/plans/STATUS.md).
Updated: 2026-12-03 (Step 4 Complete).

## Execution Roadmap & Current State

| Step / Milestone | Status | Details & Verified Artifacts | Commit |
|---|---|---|---|
| **Baseline & Workspace Hygiene** | Done | 8 crates (`sagax-core`, `sagax-plan`, `sagax-data`, `sagax-simd`, `sagax-vm`, `sagax-jit`, `sagax-cache`, `sagax`), offline Cargo, clippy `-D warnings` | `90dc207` |
| **Phase 0: De-Risking (E1-E8)** | Done (in-repo) | Empirically measured on `Intel(R) Xeon(R) W-2295 CPU @ 3.00GHz` (`Avx512`, `FromFile`, `cranelift 0.138.0`, `Node.js v26.13.1`, `wasmtime 47.0.3`): `chunk_cap=1024`, `compact_threshold=0.25`, `bitmap_threshold=0.32`, SSE2 `i64` routed to scalar, Cranelift `opt_level=speed` + `regalloc=backtracking`, D16/D17 wasm32 Interpreter + `+simd128`, Phase 5 ship policy, E7 0-alloc warm 1-row hit (`0 allocs, 0 B`). Report: [docs/decs/phase0-derisking.md](docs/decs/phase0-derisking.md) | `90dc207` |
| **Step 2: `sagax-simd`, `sagax-data`, `sagax-vm`** | Done & Verified | SSE2 `i64` scalar routing, `DataChunk::reset_for_schema`, `bitmap_threshold=0.32`, full `BytecodeVerifier`, `InList`/`Like`/adaptive filter/SIMD dispatch/`StringView`/`ListPred`, streaming k-way `ExternalSort`, 16-partition `ExternalHashGroupBy`, Grace-hash `HashJoin`, `RankFusion`/`SetOp`/`NestJoin`, reusable `DriverScratch`, staged `ColumnBatch` & `LayoutDecode`, `UnnestMode::Tokens`. | `659acc2` |
| **Step 3: `sagax-jit`, `sagax-cache`, `sagax` + 0-alloc E7** | Done & Verified | `cranelift-0.138.0` tag + all `flags.iter()`, `SegmentReservation`/`mlock`/`aarch64` `sys_membarrier` (`SYNC_CORE`), `probe_load_mode_with_reason`, `MultiFilter` (`Int64`/`Float64`/`Bool`/`StringView` + nulls), multi-col `KeyHash`, `FixedDecode` + `TaggedPartList` decode, `posix_fallocate` + `0o700`/`0o600`, `Copied` ledger release, carry-over eviction, lazy verify + stale-tag recompile, active `ShadowConfig`, bidirectional tier switch, zero-alloc warm 1-row hot hit (`0.00 allocs, 0.0 B`). | `4a563f8` |
| **Step 4: Formal TLA+ Models & `wasm32`** | Done & Verified | 4 TLC-checked TLA+ specs in [formal/tla/](formal/tla/) (`PipelineDriver`: 24 distinct states, `CacheFindOrAdd`: 846 distinct states, `CacheDiskLifecycle`: 7872 distinct states, `SpillProtocol`: 17 distinct states) passing 0 errors on green configs & catching injected bugs (`RowSequenceValid`, `NoDuplicateEntries`, `UnmapSafety`, `LedgerBounded`) on red configs; `wasm32-unknown-unknown --no-default-features` compiles with 0 warnings. | Pending Step 4 push |
| **Step 5: Top-Level `tests/`, `pbt/`, `benches/`, `Justfile`** | Next | Workspace member `tests/` covering Phases 0-7, all 46 DefraDB computations, 0-alloc `#[global_allocator]` test, pinned-worker latency isolation, 1/4/16/64 worker scaling, 3-way & 2-input parity, crash recovery; expanded `pbt/` & `benches/`. | - |
| **Step 6: Final Verification Gate & `code_sync`** | Pending | Fresh runs of `fmt`, `clippy -D warnings` (workspace, `pbt`, `benches`), `doc -D warnings`, `--no-default-features`, `wasm32`, `cargo test --workspace`, `pbt --release`, `benches`, TLC (4 green + 4 red), hygiene checks (`<= 1,000` lines/file, zero `std::sync::Mutex`/`RwLock`), `code_sync`, final push. | - |

## Latest Verified Checks (Step 4)

- TLC green (`0` errors): `PipelineDriver` (`24` distinct states), `CacheFindOrAdd` (`846` distinct states), `CacheDiskLifecycle` (`7,872` distinct states), `SpillProtocol` (`17` distinct states)
- TLC red (invariant violations caught): `PipelineDriver` (`RowSequenceValid`), `CacheFindOrAdd` (`NoDuplicateEntries`), `CacheDiskLifecycle` (`UnmapSafety`), `SpillProtocol` (`LedgerBounded`)
- `cargo check --target wasm32-unknown-unknown -p sagax --no-default-features --offline`: pass (0 warnings)

## Out-of-Repo / Environment Boundaries

- **Phase 8 & Host Experiments (`E0`, `E5` in-host, `E6`, `E7` in-host)**: Require `defradb.rs` and `regolith 0.2.5` host repositories (outside `/home/vcq/projects/sagax`).
- **Lean 4 Proofs (`Phase 1`, `Phase 2`, `Phase 6`)**: `lean` / `lake` toolchain is not installed in this environment.
- **Physical Non-x86_64 OS Hardware Matrix (`E1`/`E2` on Linux `aarch64`, macOS Hardened Runtime, iOS, SELinux/`noexec`)**: Requires native physical hardware / CI runners; local environment is Linux `x86_64`.
