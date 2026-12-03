# Plans Status

Summary tracker for [sagax.md](sagax.md) and [coverage-defradb.md](coverage-defradb.md).
See [../STATUS.md](../STATUS.md) and [../../status.md](../../status.md) for detailed verified outputs.

| Plan / Deliverable | State | Verification |
|---|---|---|
| `sagax.md` Phase 0 (De-Risking E1-E8 in-repo) | Complete | `docs/decs/phase0-derisking.md` + `benches/phase0_derisking` & `phase0_alloc` (`0.00 allocs / 0.0 B`) + `tests/phase0_derisking.rs` (`4 passed`) |
| `sagax.md` Phases 1-7 (8 workspace crates + `tests/` + `pbt/` + `benches/` + `Justfile`) | Complete | `53` workspace tests (`26` crate + `27` top-level `tests/`), `20` release PBT suites, `8` bench binaries, `0` clippy/doc warnings, `wasm32` + `--no-default-features` clean |
| `coverage-defradb.md` (all 46 DefraDB computations on `sagax`) | Complete (in-repo) | `tests/phase7_coverage_and_stability.rs::all_46_defradb_computations_verified_end_to_end` (`ReferenceEvaluator` == `Engine`, `100%` of the 46 engine computations pass) |
| Formal TLA+ Safety & Liveness Suite (`proofs/tla/`) | Complete | All 4 green specs (`PipelineDriver`, `CacheFindOrAdd`, `CacheDiskLifecycle`, `SpillProtocol`) pass TLC with `0` errors; all 4 red configs trigger intended invariant violations |
| Formal Lean 4 Proofs (`proofs/lean/`) | Complete | All 4 modules (`CanonicalPlan`, `LayoutRoundtrip`, `AccumulatorLaws`, `SortKeyOrder`) compile cleanly with Lean `4.36.0` (`lake build`, 12 jobs, `0` warnings, `0` `sorry`s) |
| `sagax.md` Phase 8 & Host Experiments (`defradb.rs` / `regolith 0.2.5`), Physical ARM64/Apple CI | Excluded / External | External host repo (`defradb.rs`) and physical non-x86_64 OS hardware are outside this repository/environment |
