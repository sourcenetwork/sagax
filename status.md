# SAGAX Delivery Status

Live status tracker for [docs/plans/sagax.md](docs/plans/sagax.md) and [docs/plans/coverage-defradb.md](docs/plans/coverage-defradb.md).
Detailed phase breakdown: [docs/STATUS.md](docs/STATUS.md) and [docs/plans/STATUS.md](docs/plans/STATUS.md).
Updated: 2026-12-03 (All In-Repo Code, Tests, TLA+ & Lean 4 Proofs Verified & Pushed via SSH).

## Execution Roadmap & Current State

| Step / Milestone | Status | Details & Verified Artifacts | Commit |
|---|---|---|---|
| **Baseline & Workspace Hygiene** | Done | 8 crates (`sagax-core`, `sagax-plan`, `sagax-data`, `sagax-simd`, `sagax-vm`, `sagax-jit`, `sagax-cache`, `sagax`), offline Cargo, clippy `-D warnings` | `90dc207` |
| **Phase 0: De-Risking (E1-E8)** | Done (in-repo) | Empirically measured on `Intel(R) Xeon(R) W-2295 CPU @ 3.00GHz` (`Avx512`, `FromFile`, `cranelift 0.138.0`, `Node.js v26.13.1`, `wasmtime 47.0.3`): `chunk_cap=1024`, `compact_threshold=0.25`, `bitmap_threshold=0.32`, SSE2 `i64` routed to scalar, Cranelift `opt_level=speed` + `regalloc=backtracking`, D16/D17 wasm32 Interpreter + `+simd128`, Phase 5 ship policy, E7 0-alloc warm 1-row hit (`0.00 allocs, 0.0 B`). Report: [docs/decs/phase0-derisking.md](docs/decs/phase0-derisking.md) | `90dc207` |
| **Step 2: `sagax-simd`, `sagax-data`, `sagax-vm`** | Done & Verified | SSE2 `i64` scalar routing, `DataChunk::reset_for_schema`, `bitmap_threshold=0.32`, full `BytecodeVerifier`, `InList`/`Like`/adaptive filter/SIMD dispatch/`StringView`/`ListPred`, streaming k-way `ExternalSort`, 16-partition `ExternalHashGroupBy`, Grace-hash `HashJoin`, `RankFusion`/`SetOp`/`NestJoin`, reusable `DriverScratch`, staged `ColumnBatch` & `LayoutDecode`, `UnnestMode::Tokens`. | `659acc2` |
| **Step 3: `sagax-jit`, `sagax-cache`, `sagax` + 0-alloc E7** | Done & Verified | `cranelift-0.138.0` tag + all `flags.iter()`, `SegmentReservation`/`mlock`/`aarch64` `sys_membarrier` (`SYNC_CORE`), `probe_load_mode_with_reason`, `MultiFilter` (`Int64`/`Float64`/`Bool`/`StringView` + nulls), multi-col `KeyHash`, `FixedDecode` + `TaggedPartList` decode, `posix_fallocate` + `0o700`/`0o600`, `Copied` ledger release, carry-over eviction, lazy verify + stale-tag recompile, active `ShadowConfig`, bidirectional tier switch, zero-alloc warm 1-row hot hit (`0.00 allocs, 0.0 B`). | `4a563f8` |
| **Step 4: Formal Proofs (`proofs/tla/` & `proofs/lean/`) & `wasm32`** | Done & Verified | 4 TLC-checked TLA+ specs in [proofs/tla/](proofs/tla/) (`PipelineDriver`: 24 distinct states, `CacheFindOrAdd`: 846 distinct states, `CacheDiskLifecycle`: 7,872 distinct states, `SpillProtocol`: 17 distinct states) passing 0 errors on green configs & catching injected bugs (`RowSequenceValid`, `NoDuplicateEntries`, `UnmapSafety`, `LedgerBounded`) on red configs; 4 Lean 4.36.0 proof modules in [proofs/lean/](proofs/lean/) (`CanonicalPlan`, `LayoutRoundtrip`, `AccumulatorLaws`, `SortKeyOrder`, 12 Lake jobs, 0 `sorry`); `wasm32-unknown-unknown --no-default-features` compiles with 0 warnings. | `06f7e2b` + HEAD |
| **Step 5: Top-Level `tests/`, `pbt/`, `benches/`, `Justfile`** | Done & Verified | Top-level `sagax-tests` workspace member (`27` integration tests covering Phases 0-7, all 46 DefraDB computations, 0-alloc `#[global_allocator]` gate, pinned-worker isolation, 1/4/16/64 thread parity, crash recovery), `20` `ephyra` PBT suites (including new `parity_three_way` and `blocking_ops`), `8` `benches/` binaries (including `workload_e2e` and `phase0_alloc`), updated `Justfile`, plus byte-split composite prefix sort fix (`encode_prefixed_sort_key`). | `d72b144` |
| **Step 6: Final Verification Gate & `code_sync`** | Done & Verified | Fresh runs of `fmt`, `clippy -D warnings` (workspace, `pbt`, `benches`), `doc -D warnings`, `--no-default-features`, `wasm32`, `cargo test --workspace` (`53` passed), `pbt --release` (`20` passed), `benches` (`phase0_alloc`, `workload_e2e`, `--no-run`), TLC (4 green + 4 red), Lean 4 (`lake build` 12 jobs, 0 errors/warnings/sorries), hygiene (`<= 998` lines/file, 0 `Mutex`/`RwLock`, 0 em/en-dashes), `vertexia-code:code_sync`, SSH remote `origin` (`git@github.com:sourcenetwork/sagax.git`). | `HEAD` |

## Latest Verified Checks

- `cargo fmt --all -- --check`: pass
- `cargo clippy --workspace --all-targets --offline -- -D warnings`: 0 warnings
- `cargo clippy --manifest-path pbt/Cargo.toml --all-targets --offline -- -D warnings`: 0 warnings
- `cargo clippy --manifest-path benches/Cargo.toml --all-targets --offline -- -D warnings`: 0 warnings
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --offline`: 0 warnings
- `cargo check -p sagax --no-default-features --offline`: pass (0 warnings)
- `cargo check --target wasm32-unknown-unknown -p sagax --no-default-features --offline`: pass (0 warnings)
- `cargo test --workspace --offline`: **53 passed, 0 failed** (`26` crate tests across 8 crates + `27` top-level tests under `tests/`)
- `cargo test --manifest-path pbt/Cargo.toml --release --no-fail-fast --offline`: **20 passed, 0 failed** (all 20 PBT suites)
- `cargo bench --manifest-path benches/Cargo.toml --bench phase0_alloc --offline`: `ws_prepare_hit_only = 132.9 ns/iter | 0.00 allocs | 0.0 B`, `ws_full_1row_hit = 1687.6 ns/iter | 0.00 allocs | 0.0 B`
- `cargo bench --manifest-path benches/Cargo.toml --bench workload_e2e --offline`: `e2e_filter_project_10k = 1.11 ms p50`, `e2e_groupby_sum_10k = 3.23 ms p50`, `e2e_hash_join_5kx2k = 10.11 ms p50`, `e2e_topk_25_of_10k = 2.05 ms p50`, `e2e_warm_workspace_1row_hot_hit = 1.68 us p50`
- TLC green in [proofs/tla/](proofs/tla/) (`0` errors): `PipelineDriver` (`24` distinct states), `CacheFindOrAdd` (`846` distinct states), `CacheDiskLifecycle` (`7,872` distinct states), `SpillProtocol` (`17` distinct states)
- TLC red in [proofs/tla/](proofs/tla/) (invariant violations caught, exit `12`): `PipelineDriver` (`RowSequenceValid`), `CacheFindOrAdd` (`NoDuplicateEntries`), `CacheDiskLifecycle` (`UnmapSafety`), `SpillProtocol` (`LedgerBounded`)
- Lean 4.36.0 in [proofs/lean/](proofs/lean/) (`lake build`): `Build completed successfully (12 jobs)`, `0` warnings, `0` `sorry`s (`CanonicalPlan`, `LayoutRoundtrip`, `AccumulatorLaws`, `SortKeyOrder`)
- Code hygiene: max lines per `.rs` in `crates/*/src/` = `998` (`<= 1,000`); `0` `std::sync::{Mutex, RwLock}`, `todo!()`, `unimplemented!()`; `0` em/en-dashes
- **Step 7 (Hardening + `LD_PRELOAD` Crash Recovery + Single-Compile Dedup + `DFV\x01` + `TopK`/`GroupFast` + PINC)**: Added synchronous `register_or_get` & `compile_started` gate (16-worker concurrent test: `compiles == 1`), Linux `LD_PRELOAD` `power_cut.c` interposer tests (`_exit(137)` on torn writes `1B/17B/256B`, pre/post-`fdatasync`, corrupt unsynced code, mid-segment allocation, 4-round multi-crash recovery), `DFV\x01` zero-copy codec, `RowSink::emit_chunk`, `TopK` early reject, `group_fast`, `proptest` PBT, 3 new Lean 4.36.0 modules (`lake build` 20 jobs, 0 `sorry`), and 6 TLC-checked TLA+ specs (green + red).

## Out-of-Repo / Environment Boundaries

- **Phase 8 & Host Experiments (`E0`, `E5` in-host, `E6`, `E7` in-host)**: Require `defradb.rs` and `regolith 0.2.5` host repositories (outside `/home/vcq/projects/sagax`).
- **Physical Non-x86_64 OS Hardware Matrix (`E1`/`E2` on Linux `aarch64`, macOS Hardened Runtime, iOS, SELinux/`noexec`)**: Requires native physical hardware / CI runners; local environment is Linux `x86_64`.
