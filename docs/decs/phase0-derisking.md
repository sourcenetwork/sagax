# Phase 0 De-Risking Experiments & Engineering Decisions (E0 to E8)

Measured on: `Intel(R) Xeon(R) W-2295 CPU @ 3.00GHz` (36 CPUs, AVX-512F/DQ/BW/VL), Linux `x86_64`, `4096`-byte pages, `rustc 1.100.0`, `cranelift-codegen 0.138.0`, `Node.js v26.13.1` (V8), `wasmtime 47.0.3`, `wasm-opt 130`.

Reproducible harnesses:
- Native host E1-E6 + local E0 proxy: [`benches/benches/phase0_derisking.rs`](../../benches/benches/phase0_derisking.rs)
- E7 1-row hot-hit allocation profiler: [`benches/benches/phase0_alloc.rs`](../../benches/benches/phase0_alloc.rs)
- E8 WASM32 + V8/Wasmtime runner: [`docs/decs/e8_wasm/run_e8.mjs`](e8_wasm/run_e8.mjs)

---

## E1: Zero Relocations and Zero Hardware Trap Sites

Compiled 3-term `MultiFilter`, `KeyHash`, and 6-column `FixedDecode` kernels through Cranelift `0.138.0` with `opt_level=speed`, `regalloc_algorithm=backtracking`, checking `buffer.relocs().is_empty()` and `buffer.traps().is_empty()` across all three shipped native target triples:

| Target Triple | `MultiFilter(3)` Code Size | `KeyHash` Code Size | `FixedDecode(6)` Code Size | Relocations | Trap Sites | Compile Avg |
|---|---|---|---|---|---|---|
| `x86_64-unknown-linux-gnu` (`JitCompiler`) | `137 B` | `132 B` | `106 B` | `0` | `0` | `129.34 us` |
| `aarch64-unknown-linux-gnu` (cross ISA) | `108 B` | - | - | `0` | `0` | `111.46 us` |
| `aarch64-apple-darwin` (cross ISA) | `108 B` | - | - | `0` | `0` | `117.06 us` |

**Result**: Pass. Helper-table indirection (`*const HelperTable` context pointer) and explicit bounds guards eliminate every relocation and trap site across both `x86_64` and `aarch64`.

---

## E2: File-Backed (`FromFile`) RO-FD Execution, Concurrent Appends, and Pinned Worker Stall

1. Startup probe (`probe_load_mode`) on `/tmp`: resolved `LoadMode::FromFile`.
2. `libc::mprotect(ptr, 4096, PROT_READ | PROT_WRITE)` on the `MAP_SHARED` `PROT_READ | PROT_EXEC` mapping backed by a read-only descriptor returned `-1` (`EACCES: Permission denied`).
3. Concurrent execution + file appends: `10,923` native calls succeeded against page 1 of a `64 KiB` preallocated segment while a concurrent writer appended records to the back pages with `sync_data`.
4. Busy worker jitter: pinned worker thread on Core 0 (`sched_setaffinity`) measured tight-loop iterations while Core 1 performed `100` `FromFile` mappings + `100` `Copied` mappings + `200` `munmap` TLB shootdowns (`n = 20,545` samples):
   - `p50 = 65 ns`, `p95 = 75 ns`, `p99 = 76 ns`, `max = 20,078 ns`.

**Result**: Pass on Linux `x86_64`. `FromFile` mappings cannot be flipped writable via `mprotect`, concurrent appends do not disturb mapped code pages, and TLB shootdown tail latency on pinned workers remained under `20.1 us`.
**Not run locally**: Physical `aarch64` icache multi-core stress, `noexec` mount runtime probe, 16/64 KiB page kernels, SELinux enforcing, and macOS Hardened Runtime entitlements (those rely on startup `probe_load_mode` + `Copied` baseline fallback).

---

## E3: Crash-Resistant `.sgax` Segment Recovery

Harness: [`benches/benches/phase0_derisking/crash_recovery.rs`](../../benches/benches/phase0_derisking/crash_recovery.rs). Each fault is applied to a copy of a segment file holding one compiled record.

| Check | Fault | Faults | Refused by a digest | Accepted |
|---|---|---|---|---|
| A | Record zeroed from each sampled cut to its end; where that zeroes the length field, again with the field kept | `129` | `65` | `0` |
| B | One bit flipped in each byte of the `SegmentHeader` (`0..64`) and in sampled bytes of the record body and trailer | `194` | `130` | `0` |
| C | Record moved 8 bytes nearer the front | `1` | `0` | `0` |
| D | Engine recovery (`QueryCache::open` + `run_job`) of a torn body, a tear through the trailer, and a flipped digest byte | `3` | `2` | `0` |
| E | One native code byte flipped, then engine load | `1` | `1` | `0` |

- A: every cut that leaves the length field intact is refused by the record digest; with the length zeroed, the walk stops before decoding.
- B: the header check refuses the header flips; the record digest refuses the rest.
- C: the digest still matches, so the stored record offset is what refuses it.
- D and E first recover the intact file, which must give its record back (D) and load its code (E). E's damaged record is still recovered, but its code is not loaded.

**Result**: `328` faults tested, `0` corrupted records accepted. Kill criterion satisfied. The benchmark also fails if a length-kept cut in A is not refused by a digest, or if A, B, D or E stop reaching one.

---

## E4: Plan Lowering/Verify Latency, Cranelift Settings Matrix, and Host D17 Measurement

### Lowering + Bytecode Verification + Canonical Encoding

| Plan Complexity | Min | p50 | p95 | p99 | Throughput |
|---|---|---|---|---|---|
| Simple (1-pred scan filter) | `1.03 us` | `1.06 us` | `1.34 us` | `1.65 us` | `941.58 K/s` |
| Medium (3-pred mixed DFV scan + project) | `2.42 us` | `2.48 us` | `3.02 us` | `4.46 us` | `403.39 K/s` |
| Complex (2-pred scan + groupBy 2 aggs + TopK) | `2.79 us` | `2.87 us` | `3.98 us` | `4.89 us` | `348.37 K/s` |

### Cranelift Codegen Settings Matrix (`MultiFilter(3 terms)`, `x86_64`)

| `opt_level` | `regalloc_algorithm` | `enable_verifier` | Relocs / Traps | Code Size | Avg Compile |
|---|---|---|---|---|---|
| `speed` | `backtracking` | `false` | `0 / 0` | `137 B` | `120.45 us` |
| `speed` | `backtracking` | `true` | `0 / 0` | `137 B` | `163.70 us` |
| `speed` | `single_pass` | `false` | `0 / 0` | `334 B` | `96.90 us` |
| `none` | `backtracking` | `false` | `0 / 0` | `141 B` | `80.63 us` |
| `none` | `single_pass` | `false` | `0 / 0` | `362 B` | `52.69 us` |

### D17 Host Binary Optimization (`opt-level=3` vs `opt-level=s`)

| Metric | `opt-level=3` | `opt-level=s` | Delta |
|---|---|---|---|
| Stripped `phase0_derisking` binary | `7,857,240 B` | `6,285,272 B` | `-20.0%` (`-1.50 MiB`) |
| Cranelift 3-term compile (`speed/backtracking`) | `120.45 us` | `163.79 us` | `+36.0%` |
| `e0_proxy_dfv_row_pages_100k_10pct` p50 | `25.93 ms` | `48.78 ms` | `+88.1%` slower |
| `e0_proxy_lent_col_batch_100k_10pct` p50 | `14.26 ms` | `25.63 ms` | `+79.7%` slower |

**Decisions from E4**:
- Plan lower + verify takes `< 3 us`, so `Engine::prepare` does **not** need a yield budget.
- Cranelift codegen uses **`opt_level=speed`, `regalloc_algorithm=backtracking`, `enable_verifier=cfg!(debug_assertions)`**: `single_pass` expands machine code by `2.4x` (`137 B -> 334 B`) for only `23.5 us` compile savings on background jobs.
- Compile policy default: background compile threshold `compile_threshold_ns` tracks per-class compile cost (`~120 us` for filters); `50,000 ns` (`~2000` rows) or per-class running average avoids premature compilation on cold plans.
- D17 host: build Cranelift for size (`opt-level=s`) where host binary size is constrained (only adds `43 us` in background jobs), and **always build `sagax` crates with `opt-level=3`** (avoiding the ~`1.8x` execution slowdown measured on `opt-level=s`).

---

## E5: Vectorized Interpreter Sweeps, SSE2 Finding, Decoder Headroom, and Phase 5 Ship Gate

### 1. Untyped JSON Row Baseline vs Vectorized Filter (`100,000` rows, ~10% selectivity)

- Row-at-a-time untyped `JsonValue` 3-pred filter: **`2.36 ms`** (`42.30 M rows/s`)
- `sagax` AVX-512 3-pred vectorized filter: **`69.10 us`** (`1,447.18 M rows/s`, **34.1x speedup**)
- `sagax` Scalar 1-pred vectorized filter (chunk 1024): **`93.18 us`** (`1,073.21 M rows/s`)

### 2. CPU Tier x Chunk Size Sweep (`100,000` `i64` rows, 10% selectivity)

| Tier | `256` | `512` | `1024` | `2048` | `4096` |
|---|---|---|---|---|---|
| `Scalar` | `111.54 us` | `99.60 us` | `93.18 us` | `95.37 us` | `92.56 us` |
| `Sse2` | `184.48 us` | `177.08 us` | `190.78 us` | `216.46 us` | `196.57 us` |
| `Avx2` | `61.04 us` | `93.05 us` | `56.06 us` | `54.99 us` | `95.33 us` |
| `Avx512` | `37.61 us` | `35.61 us` | `33.33 us` | `32.55 us` | `32.76 us` |

**E5 Tier Decision (`Sse2` Regression Catch)**: SSE2 lacks native 64-bit integer comparisons (`pcmpgtq` arrived in SSE4.2), so the 2-lane emulated SSE2 `filter_i64_param` loop (`190.78 us`) is `2.05x` slower than LLVM's `Scalar` loop (`93.18 us`). Per Master Plan section 3.1, **`Sse2::filter_i64_param` and `Sse2::filter_i64_col` must delegate to `scalar`**, keeping SSE2 only on operations where it wins (`f64`, `dot_f32`, bitmaps). **Chunk cap stays `1024`** (`33.33 us` on AVX-512, within 2.4% of `2048` peak while keeping 8 columns inside L1D).

### 3. `Indices` vs `Bitmap` Selectivity Crossover (`Avx512`, `chunk_cap = 1024`)

| Selectivity | `Indices` p50 | `Bitmap` (+`bitmap_and`) p50 | Faster Mode |
|---|---|---|---|
| `1%` | `25.04 us` | `88.02 us` | Indices (`3.51x`) |
| `5%` | `24.45 us` | `53.33 us` | Indices (`2.18x`) |
| `10%` | `31.33 us` | `83.31 us` | Indices (`2.66x`) |
| `20%` | `44.55 us` | `51.58 us` | Indices (`1.16x`) |
| `30%` | `51.62 us` | `70.11 us` | Indices (`1.36x`) |
| `35%` | `65.06 us` | `51.71 us` | **Bitmap (`1.26x`)** |
| `50%` | `90.33 us` | `51.74 us` | **Bitmap (`1.75x`)** |
| `75%` | `130.52 us` | `52.84 us` | **Bitmap (`2.47x`)** |
| `90%` | `161.42 us` | `57.93 us` | **Bitmap (`2.79x`)** |

**Decision**: Exact empirical crossover lies between `30%` and `35%`. Set `ExecutionKnobs::default().bitmap_threshold = 0.32`. Keep `compact_threshold = 0.25` (packing at `<25%` keeps downstream dense operators in sequential vectors).

### 4. Generic `LayoutDecoder` vs Specialized Inline `DFV\x01` Decoder (`100k` rows, 3 `i64` fields)

- Generic `LayoutDecoder::decode_stage`: **`14.07 ms`** (`7.11 M rows/s`)
- Specialized inline decoder (standing in for JIT `LayoutDecode`): **`3.67 ms`** (`27.25 M rows/s`, **`3.83x` speedup**)

**Decision**: Compiling row layout decoding (`KernelClass::LayoutDecode`) yields a `3.83x` speedup and is the primary native target for row stores.

### 5. Phase 5 Native Ship Gate: AVX-512 SIMD Interpreter vs Scalar-Loop Cranelift `MultiFilter` (`100k` rows)

| Predicates | `1%` sel (SIMD vs Native) | `10%` sel (SIMD vs Native) | `50%` sel (SIMD vs Native) | `90%` sel (SIMD vs Native) |
|---|---|---|---|---|
| `1` | **`26.71 us`** vs `147.38 us` | **`34.37 us`** vs `140.87 us` | **`86.14 us`** vs `167.46 us` | `165.70 us` vs **`138.83 us`** |
| `2` | **`31.59 us`** vs `246.09 us` | **`51.49 us`** vs `217.71 us` | **`152.55 us`** vs `188.20 us` | `264.67 us` vs **`147.15 us`** |
| `3` | **`30.90 us`** vs `205.46 us` | **`69.10 us`** vs `239.66 us` | **`196.24 us`** vs `208.03 us` | `301.29 us` vs **`223.40 us`** |
| `5` | **`37.90 us`** vs `226.79 us` | **`143.24 us`** vs `217.57 us` | `288.21 us` vs **`275.76 us`** | `458.60 us` vs **`309.11 us`** |

**Phase 5 Ship Policy Decision**:
- On targets with wide integer SIMD (`Avx2` / `Avx512`) and low-to-medium selectivity (`<= 50%`) with `< 5` predicates, the short-circuiting SIMD interpreter is `1.06x` to `7.8x` faster than Cranelift's scalar mask-materializing loop.
- Native Cranelift wins for: (1) `KernelClass::LayoutDecode` (`3.83x`), (2) `KernelClass::KeyHash`, (3) `MultiFilter` on targets without wide integer SIMD (`Scalar`), or `>= 5` predicates / high selectivity (`> 50%`).
- `Engine` compile policy uses this threshold instead of unconditionally routing 1-4 pred AVX-512 integer filters to scalar native code (while exposing an explicit native-override knob for 3-way differential verification in tests).

---

## E7: One-Document (1-Row) Hot Cache Hit Allocations & Latency

### Before vs After Step 3 Optimization (`phase0_alloc`)

| Call | p50 / Avg Latency | Heap Allocations | Allocated Bytes | Notes |
|---|---|---|---|---|
| Baseline: `PlanBuilder` + `Engine::prepare` (hit) | `171.3 ns` | `1.00 / iter` | `64.0 B` | Temporary `Vec` copy due to `&mut ws` borrow conflict |
| Baseline: Full 1-row hit (`prepare + start + resume + drop`) | `2,295.2 ns` | `51.00 / iter` | `2,052.0 B` | Fresh `PipelineDriver`, `DataChunk`, `ColumnVector`, `PageRequest`, `StageOp` clones |
| Legacy API post-Step 3 (`prepare + start + resume`) | `2,433.7 ns` | `36.00 / iter` | `3,448.0 B` | Backwards-compatible non-recycling API |
| **After: `ws.plan_builder` + `prepare_workspace` (hit)** | **`134.4 ns`** | **`0.00 / iter`** | **`0.0 B`** | Single-pass scratch plan bytes + wait-free `kovan` lookup |
| **After: Full 1-row hit (`prepare_workspace + start_in_workspace + resume + recycle_into`)** | **`1,743.8 ns`** | **`0.00 / iter`** | **`0.0 B`** | **`DriverScratch`, pooled chunks/columns, cached `Arc<[FieldId]>` `PageRequest`, zero clones on hot stages** |

**Outcome**: Warm 1-row hot hits execute end-to-end with **zero heap allocations (`0 allocs`, `0 B`)** enforced directly by `benches/benches/phase0_alloc.rs`.

---

## E8: WASM32 Size vs Speed & Hand-Written Kernel in Two Engines (V8 & Wasmtime)

| Artifact / Runtime | Build Profile | Raw `.wasm` | `wasm-opt` (`-O3`/`-Oz`) | Compile / Init | `100k` 3-Pred Execution |
|---|---|---|---|---|---|
| `sagax_e8_wasm` (`Scalar` interpreter) | `opt-level=3` | `347,348 B` | `270,366 B` (`-O3`) | `0.93 ms` (V8) | `0.922 ms` (`scalar_slice = 0.272 ms`) |
| `sagax_e8_wasm` (`+simd128` interpreter) | `opt-level=3` | `349,184 B` | - | `0.92 ms` (V8) | **`0.655 ms`** (`scalar_slice = 0.267 ms`) |
| `sagax_e8_wasm` (`Scalar` interpreter) | `opt-level=z` | `214,953 B` | `188,782 B` (`-Oz`) | `0.83 ms` (V8) | `1.159 ms` (`scalar_slice = 0.438 ms`) |
| Hand-written WASM module (shared `env.memory`) | Raw MVP bytecode | `171 B` | - | `0.18 - 0.35 ms` (V8) | `0.158 - 0.186 ms` |
| Wasmtime `47.0.3` (`opt=3` / `opt=z` / hand) | `cwasm` precompile | - | - | `95.72 / 64.29 / 7.98 ms` | `~2.63 ms / 100k` (`10x100k = 26.27 ms` CLI) |

**Decisions D16 & Browser D17**:
- **D16 (Browser JIT)**: Keep **Interpreter only in 0.1**. Although the `171 B` hand-written kernel executes `3.5x-4.1x` faster in V8 (`0.16-0.19 ms` vs `0.655 ms`) with `~0.25 ms` V8 main-thread compile pause, `+simd128` `sagax` already processes `100k` rows in `0.655 ms` (`152 M rows/s`), which is already dominated by storage/wire decoding.
- **D17 (Browser build setting)**: Build `sagax` crates with **`opt-level=3`** (and `+simd128` when targeting SIMD-capable browsers, costing only `+1.8 KiB` for a `29%` interpreter speedup) instead of `opt-level=z`, which costs `1.77x` runtime latency to save `~82 KiB` after `wasm-opt`.

---

## E0 & E6: Host Repository Boundary and Local Proxies

- `defradb.rs` (`E0`: end-to-end GraphQL parse/plan/await/eval flamegraph) and `regolith 0.2.5` (`E6`: `TxnCursor::next_page` vs single-buffer cursor vs `multi_get`) reside in external repositories outside `/home/vcq/projects/sagax` and remain scheduled for Phase 8 host integration.
- **Local storage-vs-decode proxy (`100k` rows, ~10% selectivity)**:
  - `e0_proxy_dfv_row_pages_100k_10pct`: `25.93 ms` (`3.86 M rows/s`)
  - `e0_proxy_lent_col_batch_100k_10pct`: `14.26 ms` (`7.01 M rows/s`)
  - Staged `DFV\x01` decoding accounts for `~11.67 ms` (`45%` of total execution time, or `75%+` of row-side work), directly validating both staged predicate-first decoding and compiled `LayoutDecode`.
