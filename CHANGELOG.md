# Changelog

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
