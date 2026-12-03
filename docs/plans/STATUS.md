# Status: sagax, a pluggable query compilation engine

Root tracker: [../../status.md](../../status.md).
Checkbox phase tracker: [../STATUS.md](../STATUS.md).
Source plan: [sagax.md](sagax.md). Coverage annex: [coverage-defradb.md](coverage-defradb.md).
Diagrams: [diagrams/](diagrams/README.md). Research:
[query-compilation-2026-12](../papers/query-compilation-2026-12/JUDGEMENT.md). Updated 2026-12-02 (Step 2 Checkpoint).
Legend: done | partial | not-started.

| Phase / workstream | Status | Done | Remaining |
|---|---|---|---|
| Plan approval | partial | Master plan, 12 diagrams, research (101 sources), and DefraDB 52-computation coverage annex complete; engine crates built against plan D1-D17 design | Formal operator signoff on open decisions D1-D17 |
| Research: query compilation | done | 101 sources summarized, platform matrix, DefraDB code analysis, and verdict per technique | All local benchmarks in `benches/`; cross-OS & host experiments remain in Phase 0 |
| Phase 0 (de-risk, E0 to E8) | partial | Local checks & empirical benchmarks complete for E1-E8 in [../decs/phase0-derisking.md](../decs/phase0-derisking.md) (chunk_cap=1024, bitmap_threshold=0.32, SSE2 i64 scalar route, Cranelift backtracking, D16/D17 wasm32, E7 baseline measured) | E0/E5/E6/E7 inside `defradb.rs`/`regolith`; E1/E2 physical `aarch64`/macOS/SELinux/`noexec`; Step 3 E7 0-alloc re-measurement |
| Phase 1: plan, types, key, dialect, reference evaluator | partial | Built and verified (`sagax-core`, `sagax-plan`): canonical single-pass encoding, `PlanKey`, `TypeChecker`, `StandardDialect`, `ReferenceEvaluator`, unit + PBT tests pass | Lean proofs of canonical encoding |
| Phase 2: layouts, row pages, column batches, views, vectors | partial | Built and verified (`sagax-data`): 16B `StringView`, `ChunkArena`, `ValidityBitmap`, `SelectionVector`, `DataChunk`, lent `ColumnBatch`, `DFV\x01` `LayoutRegistry`, `FallbackDecoder`, `SortKeyEncoder`, unit + PBT tests pass | Lean round-trip proofs per layout primitive |
| Phase 3: bytecode, verifier, interpreter, SIMD, effect driver, `Engine`, `Workspace`, `kovan` cache | partial | Built and verified (`sagax-simd`, `sagax-vm`, `sagax-cache`, `sagax`): `Avx512`/`Avx2`/`Sse2`/scalar/`Neon`/`Simd128` primitives, zero-alloc filter fast paths, `PipelineDriver` with `pending_chunks`, `Engine`, `Workspace`, wait-free `kovan` cache, job queue, unit + PBT + benchmarks pass | TLA+ model of driver & find-or-add |
| Phase 4: the cache on disk | partial | Built and verified (`sagax-cache`): `.sgax` segment store, BLAKE3 keyed integrity MAC, encrypted plan rest storage, startup recovery, torn-record rejection, bounded memory/disk eviction, `ArrayQueue` retirement | TLA+ model of write/load/evict/recover; cross-target bytecode digest CI check |
| Phase 5: Cranelift tier | done | Built and verified (`sagax-jit`, cranelift `0.138.0`): `MultiFilter`, `KeyHash`, `FixedDecode`, 0-reloc/0-trap gate, `CodeTag`, `HelperTable`, `FromFile`/`Copied`/`InterpreterOnly` loader, step-boundary tier switch, real benchmarks (`59.7 us` to `173.1 us`) | Additional target OS hardware validation (`aarch64`, macOS) |
| Phase 6: blocking operators with spill, joins, set operations | partial | Built and verified (`sagax-vm/blocking`): `ExternalSort`, `BoundedTopK`, `ExternalHashGroupBy` (`CountDistinct`), `HashJoinTable`, `NestJoinState`, `DistinctState`, `SetOpState`, `RankFusionState` with `Ledger` + `SpillStore` | TLA+ spill protocol model; Lean accumulator merge proofs |
| Phase 7: hardening, PBT, benchmarks and 0.1 | done | 26/26 workspace tests, 18/18 `ephyra` release PBT suites, 5/5 real-life `benches/` suites, `ShadowConfig`, `EngineMetricsSnapshot`, clean `fmt`/`clippy -D warnings`/`doc -D warnings` | Tag release & external CI matrix |
| Phase 8: defradb.rs integration | not-started | 52 computations mapped in [coverage-defradb.md](coverage-defradb.md); 8 read-path prerequisites named | Host-side design package and integration in `defradb.rs` / `regolith` |
| Property tests (`pbt/`, ephyra) | done | All 18 planned invariant suites implemented, running, and passing in `pbt/` under `ephyra 0.0.1` (`cargo test --manifest-path pbt/Cargo.toml --release --no-fail-fast`) | Ongoing fuzz/soak expansion in CI |

## Honest bottom line

The full 8-crate `sagax` workspace, 18-suite `ephyra` property-test suite, and 5-target real-life `benches/` suite are implemented, formatted, linted (`clippy -D warnings`), documented (`rustdoc -D warnings`), and passing on Linux `x86_64` (`Avx512`, `LoadMode::FromFile`, `rustc 1.100.0`, `cranelift 0.138.0`, `blake3 1.8.9`, `kovan 0.2.6`, `rapidhash 4.5.1`).

Verified on this host (2026-12-02, see [../STATUS.md](../STATUS.md) for measured numbers):
- `cargo check -p sagax --no-default-features --offline`: pass
- `cargo fmt --all -- --check`: pass
- `cargo clippy --workspace --all-targets --offline -- -D warnings`: pass
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --offline`: pass
- `cargo test --workspace --offline`: 26/26 integration & unit tests pass across all 8 crates
- `cargo test --manifest-path pbt/Cargo.toml --release --no-fail-fast --offline`: 18/18 property-test suites pass
- `cargo bench --manifest-path benches/Cargo.toml --offline`: all 5 benchmark binaries completed and measured

Still not executed / outside this repo:
- Formal Lean / TLA+ artifact verification.
- Cross-OS CI matrix (`aarch64`, macOS Hardened Runtime, iOS, `wasm32` browser, SELinux/`noexec` hosts).
- Phase 8 host-side integration inside `defradb.rs` and `regolith` (`E0`, `E5` in-host, `E6`, `E7` in-host).
