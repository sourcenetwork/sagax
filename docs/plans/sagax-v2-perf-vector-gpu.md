# Plan: Beating DataFusion, ClickBench, Cloud `gp2` Resilience, Zero-Copy Vector Search, and Tier 2 GPU Execution

Research judgement: [JUDGEMENT.md](../papers/sagax-v2-perf-vector-gpu-2026-12/JUDGEMENT.md).
Codebase & benchmark baseline: [sagax-master-code-audit.md](../papers/sagax-v2-perf-vector-gpu-2026-12/sources/sagax-master-code-audit.md) (`master` at `18b3278`).

---

## 1. TL;DR

This design upgrades SAGAX into a **cloud-resilient, 3-tier adaptive query and vector engine** (`Tier 0`: CPU SIMD Interpreter, `Tier 1`: CPU Cranelift PIC + `NativeCtx`, `Tier 2`: Cost-Compensated GPU Offload) with **zero extra Cargo dependencies**:

1. **Decisively beat Apache DataFusion** on all 9 `Query::ALL` benchmarks (`filter`, `groupby`, `join` in both DataFusion `ArrayMap` and `hash table` modes, `sort`, `topk`, `req_one`, `req_point`, `req_filter`, `req_topk`; `benches/datafusion/src/config.rs:38-48`, `df_side.rs:29-33`) while maintaining bit-exact checksum parity and zero-allocation hot-hit execution.
2. **Excel across full ClickBench (43 queries, 100M-row, 105-column `hits`):** lift the `MAX_AGGS = 63` spilling aggregate ceiling (`spill.rs:35`, unblocking Q29's 90 `SUM`s), replace the `CountDistinct` ~4 MiB settle bottleneck with pair-hashed radix spilling (`settle.rs:12-15`, unblocking Q3-Q5/Q8-Q9/Q11/Q13/Q28), add Mula two-byte SIMD `contains` over `LentUtf8`/`LentBytes`, zero-data-touch `col <> ''` / `LENGTH(col)` offset kernels, zero-alloc borrowed `Dictionary`/`RunEnd` buffers, `PageStats` zone-map pruning, sound 8-byte string prefix `TopK` rank-gate, `DirMode::Dense` + `InlineSlot` grouping, and `all_valid` primitive specializations.
3. **Eliminate cloud storage & `gp2` disk stalls:** keep workers immune to major `mmap` page faults, coalesce `.sgax` syncs off worker paths with IOPS backoff, stream `Ledger`-charged 256 KiB-1 MiB compressed spills, expose an optional non-blocking `Step::NeedSpill` / `prefetch_spill` seam, clamp cloud VM `rdtsc` preemption spikes, and enforce cgroup v2 `Ledger` headroom.
4. **Make the persistence & cross-node format clean-break `.sgax` v3 + `PlanArtifact` v2 + `Bytecode` v3:** unify disk records and PINC wire envelopes under a **Unified Tagged Section Table** (`0x0001..0x0004`, preserving page-aligned front code pages for OS `mmap` via `SEC_FLAG_EXTERNAL_PAGE_REF`, MAC-before-decompression security, and `UnmapSafety`-safe in-place segment recycling only after `live_map_count == 0`).
5. **Add lock-free TUM online cardinality estimation, parallel reservoir sampling, HLL sketches, Rendezvous synopsis sync, and extended `RunStats` metrics:** piggyback Vitter Algorithm L reservoirs (`LocalReservoir` + BTW 2023 merge) and counting HyperLogLog (`HllSketch`) onto scans/hashes ("for free"), eliminate correlation blindness (`Every Row Counts`, CIDR 2019) and join-order blowups (CIDR 2017), drive `T3`-style tuple-centric tier routing (SIGMOD 2025) and dynamic Bloom bypass, and share synopses across nodes via Rendezvous (HRW) hashing over PINC.
6. **Make vector queries and vector indices first-class and compiled/precompiled:** fix `FixedVector` / `Distance` copy bugs, add quantized vectors (`f16`, `i8`, 1-bit binary), add dual-precision (`ExactF64` + `FastScan`) batch FMA SIMD kernels + proven-exact single- and multi-key `L2^2` early-abort TopK, add `KernelClass::VectorFilterTopK`, populate `gate.rs` (retiring legacy `MultiFilter`/`LayoutDecode`), and add host-plugged `VectorIndexScan` + `Step::NeedAnn`.
7. **Guarantee terabyte/petabyte scale across any storage (S3, Parquet/Iceberg, NVMe, KV) and distributed nodes with zero storage/network dependencies:** eliminate 32-bit limits and per-page metadata growth (`O(1)`-RAM sequential `256 KiB-16 MiB` spill extents), add multi-pass bounded fan-in merge and recursive salted partitioning (`depth <= 4`), support `LargeUtf8`/`Utf8View` zero-copy inputs, add storage-agnostic split cursors + dynamic runtime filter pushdown + 2-phase late materialization (`NeedRowRanges`) + `SkippedBatch`, and provide `AggPhase::{Partial, Final}` + `hash_partition_chunk` for multi-node DAGs.
8. **Elevate GPU to a full cost-compensated Execution Tier (`Tier 2`)** and provide the complete substrate for the brand-new query + vector engine built on top of SAGAX under a strict 4-way exactness contract (`Reference == Tier 0 == Tier 1 == Tier 2`).

**Honest open gaps:** No product code is written yet; projected speedups are derived from removing verified bottlenecks and must be proven by interleaved base-vs-tip benchmarks under both plain and `-C llvm-args=-x86-branches-within-32B-boundaries` builds; every `gate.rs`, spill compression, and `GpuCostModel` threshold awaits empirical machine sweeps.

---

## 2. Problem and Context

On `master` (`18b3278`), SAGAX beats DataFusion on `topk` (`0.020-0.023 s` vs `0.026-0.030 s`), `req_one` (`1.44-1.60 us` vs `4.53-4.85 us`), and `req_topk` (`47.0-50.1 us` vs `104-109 us`) at 20M rows / 1 thread (`docs/decs/performance-conformance_DECS.md:140`), but hits verified bottlenecks across every subsystem:

- **DataFusion `filter`, `req_point`, `req_filter` (1.3x-2.1x behind):** `DriverCore::bind_staged_pred` (`crates/sagax-vm/src/driver/decode.rs:419-434`) calls `batch.bind_range`, which always runs `window_is_clean` (`crates/sagax-data/src/input.rs:486-545`) even when the input arrived as `ResumeInput::CheckedBatch` (`input.rs:145`) and eagerly builds 16-byte `Vec<StringView>` for every `Utf8` predicate column (`country`, `id`) instead of filtering directly on `(offsets, data)` (`datafusion-2026-group-and-stringview.md`).
- **DataFusion `groupby` (7.6x behind) & ClickBench high-card / distinct / Q29:**
  - `GroupTable::lookup` (`crates/sagax-vm/src/group_table/mod.rs:670-719`) runs a per-row closure (`dir.find`) -> `eq_store` (`keys.rs:60-83`) -> `KeptStore::cell` (`store.rs:352-408`).
  - `GroupTable` uses `GROUPS_PER_PAGE = 256` (`group_table/mod.rs:62`) with no dense direct-array state table, splitting even 1,000 groups (`dept` in `0..1000`) into 4 pages and paying `plan_runs` sorting + 4x `drive` aggregate passes per chunk (`mod.rs:264-296, 798-821`) plus separate bounds-checked loops in `sagax-simd/src/agg.rs:183-355`.
  - `crates/sagax-vm/src/group_table/dir.rs:27-30` (`Slot { hash: u64, addr: u64 }`) carries no inline key bits.
  - `crates/sagax-vm/src/group_table/spill.rs:1-37` already provides a 256-way hash-partitioned `SpillTable`, but hard-caps `MAX_AGGS = 63` (breaking ClickBench Q29's `90` `SUM`s) and partitions only on `group_key` hash (forcing a heavy/ungrouped `CountDistinct` pair table to fit entirely in memory, hitting `out_of_budget()` above ~4 MiB in `settle.rs:12-15` and `pairs.rs:38-134`, breaking ClickBench Q3-Q5/Q8-Q9/Q11/Q13/Q28).
  - `crates/sagax-simd/src/text.rs:99-113`: `contains` is a 1-byte scalar `h[i..].iter().position(...)` loop (ClickBench Q20-Q27).
- **DataFusion `join` (6.1x behind hash table, 15.4x behind default `ArrayMap`):** `JoinTable::find` (`crates/sagax-vm/src/blocking/join_table/probe.rs:219-240`) incurs 3-4 dependent cache misses per probe row, lacks a dense integer direct-array lookup (`datafusion-2026-perfect-hash-join.md`) and build-side Bloom filter (`birler-2024-hashtable.md`), and `build_candidates` + `emit` (`probe.rs:317-351, 467-512`) copy left columns via `append_selected` and swap `cand`/`gather` even on 1:1 inner joins with no `ON` filter.
- **DataFusion `sort` (5.4x behind) & cgroup OOM hazard:** `ExternalSort::push_full` (`crates/sagax-vm/src/blocking/sort.rs:83-108`) allocates `Vec<ScalarValue>`, `sort_key`, and `tie_key` per row (~80M allocations at 20M rows) instead of `KeptStore` + radix sort (`kuiper-2023-rows-made-for-sorting.md`), and `ExternalSort::spill_current_run` (`sort.rs:143-160`) allocates an unbounded, `Ledger`-uncharged `Vec::new()` for the whole run before `write_spill`.
- **Cloud `gp2` disk & VM hazards:** `SegmentStore::write_batch` (`crates/sagax-cache/src/store.rs:383-403`) calls `sync_file` per batch; `evict_oldest_segment` (`store.rs:681-768`) unlinks files and `create_preallocated` (`sgax_file.rs:498-564`) runs `posix_fallocate` + double `sync_all`; `LoadMode::FromFile` with `lock_memory = false` (`store.rs:540-612`) risks major page faults onto throttled `gp2` (300 IOPS baseline on 100 GiB once burst credits deplete, `aws-ebs-gp2-and-cloud-stalls.md`); `SpillStore` (`sagax-core/src/plugs/runtime.rs:212-238`) is synchronous and uncompressed; and `crates/sagax-vm/src/gate.rs:75-81` feeds raw unclamped `rdtsc` deltas into `CompilePolicy::Averages`.
- **Native gate:** `sagax-cache/src/gate.rs:47-58` and `sagax-simd/src/gate.rs:76` are empty (`UNMEASURED`), leaving `LayoutWalk`, `FilterLoop`, and `KeyLoop` off while legacy `MultiFilter` slows fixed-width filters.
- **Vector queries, indices, and GPU gaps:** `RegInst::Distance` sits in `vector_sources` (`eval.rs:281-284`), broadcasting scalar `Param` queries 1,024x per chunk (`6 MiB/chunk` at 1536-dim); `ColumnData::FixedVector` uses `Vec<f32>` instead of `Buf<f32>` (copying on bind and returning `false` for `is_flat()`, `vector.rs:38-43, 264-275`); `sagax-simd` (`avx2.rs:511-623`, `avx512.rs:518-600`, `aarch64.rs:294-315`) widens `f32 -> f64` without FMA, uses 1 accumulator in AVX-512, and recomputes `||query||` per row; `eval_ext.rs:410-467` boxes distances via `push_scalar`; `IndexSchema` only models ordered indexes; `ColumnBufferRef` lacks GPU `DeviceBuf` handles; and `DEFAULT_CHUNK_CAP = 1024` is far below GPU tile saturation (`shanbhag-2020-crystal.md`).

---

## 3. Native-Speed Zero-Allocation Invariants, 3-Tier Architecture, Exactness, Cloud/`gp2` Resilience, Format, Stats, and TB/S3 Scale

### 3.0 Non-Negotiable Native-Speed, Zero-Allocation, and Minimalism Invariants

Every component in Phases 1-7 is engineered for **bare-metal native machine speed** with **minimal abstractions** and **strictly zero heap allocations on query hot paths**:

1. **Zero Query-Path Allocation (`ALLOC_OPS == 0`):**
   - Every warm query execution step (`start`, `resume`, `Step` transitions, `PageRequest`, `PushdownSpec`, `NeedRowRanges`, `NeedAnn`, `NeedSpill`, `LocalReservoir`/`HllSketch`, `OpCounters`, `BoundedTopK` admits, `GroupTable`/`JoinTable`/`ExternalSort` chunk processing, `GpuExecutor::dispatch`) MUST perform **0 heap allocations** (`#[global_allocator]` counting gates extending `tests/tests/zero_alloc_*.rs` to every new feature).
   - Variable buffers are allocated once in `Workspace` / `DriverScratch` at startup or explicitly bounded inside `RunMemory` (`Ledger`-charged); `Step` variants return tiny `Copy` descriptors (`<= 32` bytes) referencing preallocated borrowed slices on `PipelineDriver` (`driver.pending_row_ranges()`, `driver.pending_ann()`, `driver.pending_spill()`).
2. **Minimal Composable Primitives:**
   - Zero extra Cargo dependencies; zero embedded storage, HTTP, network, or GPU runtimes; zero bloated abstraction layers. Each optimization compiles down to direct linear loops, register comparisons, or explicit `core::arch` / Cranelift PIC / GPU compute code.
3. **Native Machine Speed Execution Discipline:**
   - **Branchless specialized `(all_valid, flat_sel)` inner loops:** Hoist validity and selection checks outside inner 1,024-row chunk loops (`sagax-simd`, `DirMode::Dense`, `JoinTable`, `cmp_offsets_param`, `BoundedTopK`). Zero per-row closures, virtual calls, enum matching inside tight loops, or `ScalarValue` boxing.
   - **Hardware Memory-Level Parallelism (MLP):** Batched 8-ahead `_mm_prefetch` on `GroupTable`/`JoinTable` hash probes and `KeptStore::gather` (keeping 10-16 cache misses concurrently in flight).
   - **Cache-line & SIMD packing:** Contiguous L1-resident `DirMode::Dense` states, exact 16B `InlineSlot`/`InlineJoinSlot` (4 slots per 64B cache line), 1,024-row CPU tiles, `64K-1M` GPU tiles, 4-way `f64`/`f32` FMA accumulators.
   - **Verified dual-build speedups:** Every fast path is gated by interleaved base-vs-tip benchmarks under both plain and `-C llvm-args=-x86-branches-within-32B-boundaries` builds.

### 3.1 Three Execution Tiers

| Tier | Mechanism | Sweet Spot | Compilation / Warmup | Fallback |
|---|---|---|---|---|
| **Tier 0** | Vectorized Interpreter + precompiled `core::arch` SIMD primitives (`sagax-simd`) | Cold starts, 1-row requests, fixed-width math/filters, wide SIMD (`AVX2+FMA`, `AVX-512`, `NEON`, `simd128`), embedded / `wasm32` | `0 ns` (AOT Rust binary) | Canonical baseline |
| **Tier 1** | Selective Cranelift PIC native code calling `NativeCtx` primitives (`sagax-jit`) | Control-flow fusion: `LayoutWalk`, `FilterLoop` (variable-length), `KeyLoop`, `VectorFilterTopK` | Async in `Engine::run_job`, cached in `.sgax` v3 (`0x0002`) + `PlanArtifact` v2 | Step-boundary switch to Tier 0 |
| **Tier 2** | Host-plugged GPU execution (`GpuExecutor` + precompiled host GPU kernels + direct PTX/SPIR-V/WGSL/MSL emitter) | Device-resident `DeviceBatch`, unified memory, and large compute-dense host-RAM super-batches (`64K-1M` rows) | Tier 2A host kernels `0 ns`; Tier 2B direct shaders async in `run_job`, cached in `.sgax` v3 (`0x0003`) | Step-boundary switch to Tier 0/1 |

### 3.2 GPU Cost-Compensation Model (`GpuCostModel`)

GPU offload is selected **only** when estimated/calibrated transfer + launch + execution beats CPU Tier 0/1 by hysteresis margin `eps` (default `0.15`):

```text
T_h2d(B_in) + T_launch + T_gpu(N, W) + T_d2h(B_out) < (1.0 - eps) * T_cpu(N, W)
```

Three hardware regimes (`gpu-hw-f64-and-pcie-economics.md`):

1. **Regime 1: Device-Resident (`ResumeInput::DeviceBatch`):** `T_h2d = 0`. Compensates once `T_gpu + T_launch + T_d2h(B_out) < (1 - eps) * T_cpu`, typically `>= 16K-64K` rows or `>= 1K-4K` high-dim vectors (`>= 256` dims).
2. **Regime 2: Unified Memory (`GpuHardwareProfile.unified_memory == true`, e.g., Apple Silicon / Grace Hopper):** `T_h2d = 0, T_d2h = 0` via shared physical pages. Compensates at `>= 32K-128K` rows on parallel filters, vector scans, sorts, and grouped aggregates.
3. **Regime 3: Discrete PCIe (`Gen4 x16 = 32 GB/s`, `Gen5 x16 = 64 GB/s` unidirectional):**
   - **Never offloads** single-pass host-RAM filters or simple projections (multi-channel DDR5 beats PCIe transfer alone).
   - **Does offload** super-batches (`64K-1M` rows) with high arithmetic intensity or small `B_out`: batched multi-query `Q x V^T` vector scans, fused `Filter -> Distance -> TopK` (`B_out = O(k)`), large `ExternalSort` radix passes, and large multi-pass `HashJoin` / `HashAgg` stages overlapped via **double-buffered async H2D / compute / D2H DMA streams** (`2` staging buffers charged to `Ledger`).

### 3.3 Hardware Capability and Precision Gate (`GpuHardwareProfile`)

Reported by `GpuExecutor::profile()` at `EngineBuilder::build()` (`gpu-hw-f64-and-pcie-economics.md`):

```rust
pub struct GpuHardwareProfile {
    pub backend: GpuApiKind,       // Ptx | SpirV | Wgsl | Msl
    pub arch_tag: String,          // e.g. "sm_90", "vk1.3-gfx1100", "apple9"
    pub supports_f64: bool,        // false on WGSL and Apple MSL
    pub f64_rate_ratio: f32,       // e.g. 0.5 on H100, 1/64 = 0.0156 on RTX 4090/L40S
    pub supports_f16: bool,
    pub supports_dp4a_i8: bool,
    pub supports_i64_atomics: bool,
    pub contraction_disabled_ok: bool, // true on PTX (.rn), SPIR-V (NoContraction), MSL (precise); false on WGSL
    pub unified_memory: bool,
    pub pcie_gbps: f32,
    pub device_mem_gbps: f32,
    pub launch_us: f32,
    pub max_workgroup_size: u32,
    pub local_mem_bytes: u32,
}
```

Operators requiring native `f64` math (`Float64` arithmetic/filters/aggregates) remain on Tier 0/1 when `!supports_f64` or when `f64_rate_ratio` fails `GpuCostModel`, while `f32`/`f16`/`i8`/binary vector kernels and `i32`/`i64` relational kernels run on Tier 2 across all capable GPUs.

### 3.4 Strict 4-Way Exactness Contract (`Reference == Tier 0 == Tier 1 == Tier 2`)

1. **Checked error parity (`DivZero`, `RemZero`, `Overflow`, `Cast`):**
   - GPU kernels never trap or silently wrap. Errors are recorded ONLY on rows that pass active filter/guard predicates via `atomicMin(&err_row, row_idx)` (associative & bitwise deterministic across warps/workgroups, `gpu-deterministic-reduction-and-errors.md`).
   - Across double-buffered async GPU batches `B_0, B_1, ...`, batch `B_i`'s `err_row` and error checks are retired strictly **in submission order** (`wait_event(B_i)` before committing `B_i` outputs or emitting past `B_i`) so the `least (part, row)` rule holds deterministically across super-batches.
   - Whenever `err_row != u32::MAX`, the driver evaluates row `err_row` once on CPU Tier 0 to emit the exact `PrimError { row, kind }` (`DivZero`, `RemZero`, `Overflow`, `Cast`).
2. **Canonical float ordering:** All GPU `Sort`, `TopK`, `GroupBy`, and `HashJoin` keys normalize `-0.0 -> +0.0` and all NaNs to one quiet NaN (`canon_f64_bits` / `i64_order_word` / `f64_order_word` in `crates/sagax-core/src/types.rs:724-758` and `crates/sagax-core/src/plugs/sort_key.rs:378-393`).
3. **Deterministic tie-breaking:** GPU `TopK` and `Sort` compare `(key, row_ordinal)` (`u32`/`u64`) so tied keys preserve exact input arrival order matching CPU tiers.
4. **Explicit `FloatAggOrder` policy:** `SumF64` (`crates/sagax-simd/src/agg.rs:59-64`) specifies row-order summation. `ExecutionKnobs` adds:
   - `RowOrderExact` (default for strict bit-exact checksum parity: `Float64` `Sum`/`Avg` stay on Tier 0 unless deterministic fixed-grid reduction is selected).
   - `DeterministicTree` (fixed-slot 2-stage parallel tree reduction on GPU: bitwise reproducible across runs).
   - `CommutativeFast` (unconstrained parallel/atomic GPU float accumulation when caller allows ULP variance).
5. **Exact vector precision and contraction safety:**
   - **CPU `ExactF64` (default):** 4-way `f64` FMA matching `sagax-simd/src/scalar.rs:486-524` (including bit-exact `cosine_f32` handling: `let denom = na.sqrt() * nb.sqrt(); if denom == 0.0 { 1.0 } else { 1.0 - (dot / denom) }`) within `< 1e-12` (tighter than the test suite's `1e-6`).
   - **GPU Exact Mode (`ExactF64`):**
     - When `supports_f64 && f64_rate_ratio >= 0.25`: emit native `f64`.
     - Else when `contraction_disabled_ok == true`: emit **Dekker `TwoSum` double-single `f32`** (~53-bit significand) with explicit contraction guards (`fma.rn.f32` / disabled FMA contraction in PTX, `OpDecorate NoContraction` in SPIR-V, `[[precise]]` / `#pragma clang fp contract(off)` in MSL) so compiler FMA fusion cannot collapse the error term `(a + b) - a` (`gpu-deterministic-reduction-and-errors.md`).
     - Else (notably **WebGPU WGSL**, which guarantees no `NoContraction` annotation): exact `TopK` uses oversampled GPU `f32` `Top-(k * r)` (`r = 4..8`) followed by CPU Tier 0 `ExactF64` exact rerank; non-`TopK` exact `Distance` stays on CPU Tier 0.
   - **`FastScan` mode:** Native `f32` / `f16` / `i8` / 1-bit `binary` quantized scan for maximum throughput.
6. **Proven-exact `L2^2` early-abort TopK (`gao-2023-adsampling.md`):**
   - Enabled strictly when `TopK` has `DistanceMetric::Euclidean` with `SortDir::Asc` (non-Euclidean or `Desc` stays full-dim):
   - Maintain scalar `threshold_sq` and `threshold_dist` from the worst heap entry (`TopKGate::Below`). If either query or stored vector contains `NaN`/`+Inf` on a seen dim block, bypass early-abort for that row and finish all dims to preserve `canon_f64_cmp` (`NaN > +Inf > finite`).
   - **Single sort key (`keys.len() == 1`):** Because `sqrt` is monotone non-decreasing on `[0, +inf]` and partial squared sums of non-negative terms `(x_i - q_i)^2` are monotone non-decreasing, any row with `partial_sq > threshold_sq` satisfies `sqrt(partial_sq) >= sqrt(threshold_sq)` and has strictly larger `row_id`, so pruning is **100% bit-exact**.
   - **Multi-column sort key (`keys.len() > 1`, e.g., `ORDER BY dist ASC, id DESC`):** Two distinct finite `sq` values can round to the exact same `f64` `sqrt`. Abort early ONLY when `partial_sq > threshold_dist.next_up().powi(2).next_up()` so any row capable of tying `threshold_dist` after `sqrt()` is evaluated completely and tie-broken on secondary keys identically to the unpruned reference.
   - Apply `.sqrt()` only for the final `k` admitted rows.
7. **Step-boundary switching & VRAM `Ledger` safety:** `StageTable` (`crates/sagax-vm/src/state.rs:132-405`) adds `gpu_slot` under `kovan` epoch reclamation. Any VRAM `Ledger` refusal or GPU runtime failure falls back cleanly to Tier 0/1 at the current step boundary with zero lost or duplicated rows.

### 3.5 Cloud Infrastructure and `gp2` Disk Stall Resilience

Designed for multi-tenant cloud VMs, cgroup v2 memory limits, and burst-credit-constrained volumes like AWS EBS `gp2` (`3 IOPS/GiB` baseline, `3,000 IOPS` burst, `256 KiB` EBS I/O accounting unit, `128-250 MiB/s` cap, `aws-ebs-gp2-and-cloud-stalls.md`):

1. **Zero worker major page faults on `.sgax` code:** `CloudProfile` preset on `CacheConfig`: `LoadMode::Copied` (anonymous RW->RX pages backed by `Ledger`) or `LoadMode::FromFile` with `MADV_WILLNEED` + bounded `mlock` (`lock_memory = true`). Scanning 100M rows or spilling will never evict hot JIT pages onto throttled `gp2`.
2. **Decoupled async `.sgax` persistence + coalesced group-commit + IOPS backoff:**
   - Publish `Copied` code to workers immediately upon compile so workers never wait on `fdatasync`.
   - Coalesce dirty `.sgax` records in `SegmentStore::write_batch` using `min_sync_interval_ms` (`250-1000 ms`) and `max_dirty_records` (`16-64`), turning dozens of per-compile `fdatasync` + directory syncs into one contiguous batch write + one `fdatasync`.
   - Keep `Engine::run_job` disk persistence on dedicated background job workers (never pinned query cores), with exponential IOPS backoff whenever `sync_file` duration exceeds `stall_warn_ms` so `.sgax` yields EBS IOPS credits to active query spills.
3. **Streaming, `Ledger`-charged, 256 KiB-1 MiB aligned, compressed spill I/O:**
   - Delete the uncharged whole-run `Vec::new()` in `ExternalSort::spill_current_run` (`crates/sagax-vm/src/blocking/sort.rs:143-160`). Stream runs through a fixed `Ledger`-charged `256 KiB-1 MiB` staging buffer (matching EBS's 256 KiB max IOPS accounting unit).
   - Ephemeral spill files never call `fsync` / `fdatasync`.
   - Add a zero-dep pure-Rust block compressor (~150 LOC LZ4-style fast byte match + RLE/bitpack for sorted numeric columns, `mula-2018-simd-substring-and-spill-compression.md`) inside spill read/write, cutting `gp2` / S3 spill volume and burst-credit burn 2x-5x.
4. **Optional non-blocking async spill & prefetch seam (`Step::NeedSpill` / `SpillStore::prefetch_spill`):**
   - Keep synchronous `SpillStore` (`crates/sagax-core/src/plugs/runtime.rs:212-238`) as the default trait so existing hosts work unchanged, and add an opt-in async spill mode yielding `Step::NeedSpill(SpillIoRequest)` plus `SpillStore::prefetch_spill(handle, offset, len)` hint so async hosts (`io_uring` / tokio) multiplex other requests on the same core while `gp2` or S3 drains.
5. **Cloud VM preemption-safe `rdtsc` sampling:**
   - Clamp single-call cycle deltas in `crates/sagax-vm/src/gate.rs:75-81` (`finish`) at `rows_in * MAX_CYCLES_PER_ROW + BASE_CAP` and feed a winsorized/trimmed estimator into `PlanRecord`, preventing hypervisor CPU steal or I/O preemption stalls from inflating `sampled_cycles`.
6. **Cgroup v2 memory headroom & OOM immunity:**
   - Add `CappedLedger::from_cgroup_or_system(headroom_pct)` reading `/sys/fs/cgroup/memory.max` with fallback to host RAM, enforcing `soft_spill_budget <= 70-80%` of `Ledger::limit_bytes` so Linux page-cache writeback during scans and spills never hits cgroup OOM-kill.

### 3.6 Perfected Next-Generation Format (`.sgax` v3 + `PlanArtifact` v2 + `Bytecode` v3): Cross-Node Portable and Forever Compatible

Because v1/v2 segments are pre-release artifacts, this plan makes **one clean format break** to `.sgax` v3 (`SGAX_FORMAT_VERSION = 3`) + `PlanArtifact` v2 (`PLAN_ARTIFACT_MAGIC = *b"SGPA"`, `PLAN_ARTIFACT_VERSION = 2`) + `Bytecode` v3 (`BYTECODE_VERSION = 3`). Disk records and cross-node wire envelopes share an identical self-describing **Unified Tagged Section Table**, guaranteeing disk-wire isomorphism, permanent backward/forward compatibility from v3/v2 onward, and zero hot-path query overhead:

1. **`.sgax` v3 64-Byte `SegmentHeader` and Dual-Direction Page Layout (`sgax_file.rs`):**
   - Exact 64-byte `SegmentHeader` on Page 0 (immutable while segment is active; all integers strictly little-endian for `x86_64` <-> `aarch64` portability):
     - `[0..4]` `magic: [u8; 4] = *b"SGAX"`
     - `[4..6]` `format_version: u16 = 3`
     - `[6..8]` `min_reader_version: u16 = 3`
     - `[8]` `endianness: u8 = 0` (`0 = little-endian`)
     - `[9]` `header_flags: u8 = 0`
     - `[10..12]` `reserved: u16 = 0`
     - `[12..20]` `segment_id: u64`
     - `[20..24]` `page_size: u32` (power of 2, `>= 4096`)
     - `[24..32]` `segment_size: u64`
     - `[32..64]` `header_digest: [u8; 32]` (BLAKE3-256 or keyed MAC over `[0..32]`)
   - **Dual-direction segment geometry (preserves OS `mmap` page alignment AND backward crash-safe recovery):**
     - **Front region (`pages 1..blob_cursor`, growing upward):** Sequential `page_size`-aligned executable blobs (CPU PIC machine code AND GPU shader/kernel blobs). Keeping blobs `page_size`-aligned preserves zero-copy `mmap(PROT_READ | PROT_EXEC)` in `LoadMode::FromFile` across 4K/16K/64K kernels with zero `EINVAL`.
     - **Back region (`record_cursor..segment_size`, growing downward from EOF):** Variable-length `SegmentRecord` v3 records starting with `RECORD_MAGIC = *b"SGRC"`, followed by `segment_id: u64`, `record_offset: u64`, `[plan_key]`, optional-XOR `[plan_bytes]`, the Unified Tagged Section Table, and the 36-byte trailer `[body_len: u32 LE][record_digest: [u8; 32]]` covering everything including `segment_id` and `record_offset`.

2. **Unified Tagged Section Table (Disk == Wire Isomorphism, Zero Hot-Path Cost):**
   - Shared verbatim between `SegmentRecord` v3 (disk) and `PlanArtifact` v2 (wire):
     `[section_count: u16 LE]` followed by `section_count` entries of:
     `[section_type: u16 LE][section_flags: u16 LE][section_len: u32 LE][payload: [u8; section_len]]`.
   - Flag bits (`section_flags: u16`):
     - `SEC_FLAG_CRITICAL = 0x0001`: must be understood unless `SEC_FLAG_EXEC_BLOB` is also set.
     - `SEC_FLAG_EXEC_BLOB = 0x0002`: executable/optional compilation payload (safe to drop and fall back to bytecode/re-compile).
     - `SEC_FLAG_EXTERNAL_PAGE_REF = 0x0004`: on `.sgax` disk (`= 1`), the section's large blob lives in the front `page_size`-aligned region and the section stores `(blob_offset: u64, blob_len: u32, blob_digest: [u8; 32])`; on `PlanArtifact` v2 wire (`= 0`), the section stores `([u8; 32] blob_digest, blob_len: u32, [u8; blob_len])` inline.
   - Core section types (strictly append-only forever):
     - `0x0001 BYTECODE` (`CRITICAL = 1`): `Bytecode` v3 encoded program (`bytecode_version`, ops, constants, `LayoutSpec`).
     - `0x0002 CPU_NATIVE_BLOB` (`EXEC_BLOB = 1`): `CodeTag` + `count: u16` + `EntryRef` table (`[op_index: u16, class: u8, form: u8, offset: u32]`) + `blob_digest` + page ref or inline PIC code. Multiple `0x0002` sections can coexist in one record for heterogeneous CPU fleets (`x86_64-avx2`, `x86_64-avx512`, `aarch64-neon`).
     - `0x0003 GPU_KERNEL_BLOB` (`EXEC_BLOB = 1`): `GpuTargetTag` (`backend: GpuApiKind`, `arch_tag: String`, `codegen_epoch: u32`, `f64_mode: u8`) + `count: u16` + `GpuEntryRef` table (`[op_index: u16, kernel_kind: u8, stage_flags: u8, entry_offset: u32, local_mem_bytes: u32]`) + `blob_digest` + page ref or inline PTX/SPIR-V/WGSL/MSL payload. Multiple `0x0003` sections (CPU + NVIDIA PTX + Vulkan SPIR-V + Apple MSL) coexist cleanly on one record.
     - `0x0004 PROFILE_HINTS` (`CRITICAL = 0`): compact selectivity, distinct-cardinality estimates, and selectivity-sorted predicate order hints so receiving cluster nodes start warm immediately.
   - **Forever forward/backward skip rules (zero hot-path branching):**
     - Unknown section with `SEC_FLAG_CRITICAL == 0`: skipped in $O(1)$ (`pos += section_len`); record & all other sections remain valid.
     - Unknown section with `SEC_FLAG_EXEC_BLOB == 1` (or unknown `KernelClass`/`InputForm`/`CodeTag`/`GpuTargetTag`): drops ONLY that executable section (preserving `plan_bytes`, `0x0001 BYTECODE`, and compatible CPU/GPU sections!).
     - Unknown section with `SEC_FLAG_CRITICAL == 1 && SEC_FLAG_EXEC_BLOB == 0`, or `min_reader_version > CURRENT_READER_VERSION`: cleanly rejects only that record/artifact without corrupting the segment.
     - Hot query execution reads ONLY resolved in-memory `PlanCode` / `EntryRef` pointers; section headers are never parsed on query hot paths.

3. **`PlanArtifact` v2 Cross-Node Wire Envelope (`dissemination.rs`, `PLAN_ARTIFACT_MAGIC = *b"SGPA"`, `PLAN_ARTIFACT_VERSION = 2`):**
   - Exact 24-byte little-endian header:
     - `[0..4]` `magic: [u8; 4] = *b"SGPA"`
     - `[4..6]` `artifact_version: u16 = 2`
     - `[6..8]` `min_reader_version: u16 = 2`
     - `[8..12]` `flags: u32` (`bit 0`: `keyed_mac`, `bits 1..3`: compression codec `0=none | 1=lz4_fast`, `bit 4`: `has_cpu_blobs`, `bit 5`: `has_gpu_blobs`, `bit 6`: `has_profile_hints`)
     - `[12..20]` `plan_key_hash: u64` (BLAKE3-64 prefix for O(1) cache dedup before reading/decompressing body)
     - `[20..24]` `uncompressed_body_len: u32`
   - Body `[24 .. len - 32]` (raw or pure-Rust LZ4-fast): `[plan_key_len + plan_key][plan_bytes_len + plan_bytes][Unified Tagged Section Table (inline SEC_FLAG_EXTERNAL_PAGE_REF = 0)]`.
   - Trailer `[len - 32 .. len]`: BLAKE3-256 or keyed BLAKE3-MAC computed over **`[0 .. len - 32]` (header + wire body BEFORE decompression)**.
   - **Security & resource-safety decode order (mandatory):**
     1. Parse 24B header; check `magic == *b"SGPA"`, `min_reader_version <= CURRENT`, `uncompressed_body_len <= config.max_artifact_bytes` (default e.g. `16 MiB`, defeating decompression bombs).
     2. **Verify `digest` (keyed MAC or BLAKE3) over raw wire bytes BEFORE allocating decompression output or running LZ4.**
     3. Decompress body (if compressed) checking exact `decompressed.len() == uncompressed_body_len`, then verify `blake3_64(plan_key) == plan_key_hash`.
     4. Apply existing Master Plan D12 `ArtifactOrigin` trust gate (`dissemination.rs:24-31`):
        - `ArtifactOrigin::RemotePeer`: **always strips** `0x0001 BYTECODE`, `0x0002 CPU_NATIVE_BLOB`, `0x0003 GPU_KERNEL_BLOB`, retaining only canonical `plan_bytes` (and optionally bounded `0x0004 PROFILE_HINTS`) and re-lowering locally.
        - `ArtifactOrigin::TrustedSelf | ArtifactOrigin::LocalNode`: requires `keyed_mac == true` passing local `integrity_key`, validates `BytecodeProgram::verify`, validates `blob_digest`, matches `CodeTag`/`GpuTargetTag` against local hardware, and runs `verify_pic_zero_reloc` before installing into the live cache (optionally retaining non-matching foreign-arch blobs in local cache ONLY if configured as a relay).
   - **Zero-re-encoding export/import:** Exporting a warm record slices `[0x0001..0x0004]` directly from the local `.sgax` v3 segment (inlining `EXTERNAL_PAGE_REF` blobs from front mmap/file pages without touching Cranelift or shader compilers).

4. **`UnmapSafety`-Proven Clean-Break Migration and In-Place Segment Recycling (`store.rs`):**
   - Old `.sgax` v1/v2 files found at startup are NOT rewritten in a startup I/O storm; because `.sgax` is purely a derived cache, they are treated as cold-empty (`legacy_quarantine`), and moved straight into `recyclable_files`.
   - In `SegmentStore::evict_oldest_segment` (`store.rs:681-768`): clear `rec.native_slot` + `rec.clear_disk_loc()` on all records owned by the segment, move the file handle + reservation into `retiring_files` while `live_map_count > 0`, and promote to `recyclable_files` **strictly once `live_map_count == 0`** (immediate in `LoadMode::Copied`; guaranteed in `LoadMode::FromFile` after `kovan` epoch reclamation `munmap`s the mapping).
   - Recycling a file in `recyclable_files` overwrites Page 0 with a new v3 `SegmentHeader` (`new monotonic segment_id`), zeroes the last 36 bytes of the file (`segment_size - 36`) so backward startup scanning stops immediately before any old trailing record, calls `sync_file`, and reuses the preallocated file with **zero `unlink`, zero `posix_fallocate`, and zero directory `sync_all`**.

5. **`Bytecode` v3, Canonical `PlanSpec`, `DFV\x01`, and `SpillStore`:**
   - Clean-break `BYTECODE_VERSION = 3` adds explicit typed vector/GPU/batch-agg opcodes (`VectorFilterTopK`, `VectorIndexScan`, `GpuStage`, `BatchAgg`) and self-describing section framing while establishing a **strict append-only, never-renumber discriminant rule** from v3 onward.
   - `DFV\x01`, `FixedTuple`, `TaggedPartList`, and `KeyTuple` keep canonical little-endian encodings with append-only type tags. `SpillStore` blocks add a 1-byte per-block compression tag (`0 = raw`, `1 = lz4_fast`, `2 = rle_bitpack`) on ephemeral per-query scratch files only.

### 3.7 Online Statistics, Cardinality Estimation, and Execution Metrics (`StatsCatalog`, TUM Parallel Reservoir + HLL, Rendezvous Sync)

Grounded in TUM's statistical estimation architecture ([birler-winter-2020-2023-parallel-online-reservoir-sampling.md](../papers/sagax-v2-perf-vector-gpu-2026-12/sources/birler-winter-2020-2023-parallel-online-reservoir-sampling.md), [freitag-neumann-2019-every-row-counts-hll-sampling.md](../papers/sagax-v2-perf-vector-gpu-2026-12/sources/freitag-neumann-2019-every-row-counts-hll-sampling.md), [leis-rieger-neumann-cardinality-and-t3.md](../papers/sagax-v2-perf-vector-gpu-2026-12/sources/leis-rieger-neumann-cardinality-and-t3.md)) and built directly on `RunStats` / `OpCounters` (`crates/sagax-core/src/plugs/runtime.rs:610-655`) and adaptive predicate telemetry (`crates/sagax-vm/src/interpreter/mod.rs:255-310`):

1. **Communication-Free Parallel Online Reservoir Sampling ("For Free", DaMoN 2020 & BTW 2023):**
   - Preallocate a flat `LocalReservoir<k>` (`k` in `512..4096`, `ChargedVec<u8>` raw column slab inside `Workspace`/`DriverScratch`, zero `Vec<ScalarValue>`, `ALLOC_OPS == 0`) per worker core during scans/ingestion using **Vitter's Algorithm L** geometric skip distances (`skip_countdown: u64` checked once per chunk, `~0.0003 ns/row`, bypassed completely on point/single-page queries like `req_one`), with zero shared locks and zero per-row atomics.
   - At `PipelineDriver` completion, merge thread-local samples with arbitrary/skewed chunk sizes $(N_i, \text{sample}_i)$ into the collection's shared `StatsCatalog` via Winter et al. (BTW 2023) weighted/hypergeometric merge, guaranteeing exact global uniform $k/N$ inclusion probability.

2. **Counting HyperLogLog (`HllSketch`) + `Every Row Counts` Multi-Column Estimator (CIDR 2019) + `NumericMoments` + Join Sampling (CIDR 2017):**
   - Preallocate inline `[u8; 4096]` (`p = 12`) `HllSketch` buffers inside `Workspace` (`ALLOC_OPS == 0`, `0` heap allocs per run). Whenever a pipeline already computes 64-bit hashes in `hash_key_columns` (`GroupTable`, `JoinTable`, `CountDistinct`), feed those hashes into thread-local HLL registers for free (zero extra hashing; on pure scans, update HLL only on reservoir-admitted or 1-in-16 sampled rows), merging via register-wise `max` (lock-free CRDT).
   - Estimate single-column NDVs from full `HllSketch` registers, and estimate multi-column `GROUP BY A, B` cardinalities by coupling full-column HLL marginals with the uniform reservoir's joint sample frequency profile $f'_k$ (`P(captured) ~ 1 - (1 - n/N)^k`), eliminating independence blowup on correlated columns.
   - **Derived aggregate & `HAVING` estimation (`NumericMoments`, Umbra model):** Maintain a compact `40`-byte `Copy` struct `NumericMoments { count: u64, min: f64, max: f64, mean: f64, m2: f64 }` per numeric column inside `PageStats`/`StatsCatalog` (`ALLOC_OPS == 0`), merged exactly across worker cores, S3 Parquet footers, and cluster nodes via parallel Chan/Welford updates. Propagate mean, variance, and range bounds through arithmetic expressions (`a + b`, `a * b`) and into `HAVING` / nested-aggregate filters (`HAVING SUM(x) > c`, `HAVING AVG(x) > c`, `HAVING COUNT(*) > k`) instead of treating `GROUP BY` as an opaque optimization barrier.
   - Estimate join selectivities and multi-predicate filter selectivities by evaluating predicates directly over collection reservoirs / `IndexScan` samples (`Leis et al., CIDR 2017`).

3. **Seven Direct Runtime Speedups Inside SAGAX:**
   - **`GroupTable` pre-sizing:** Accurate HLL+sample `est_ndv` routes immediately to `DirMode::Dense` (exact `min..max` span), sizes hash directories on first allocation (`0` incremental resize stalls), or starts directly in 256-way `SpillTable` for `est_ndv >= 1M` (avoiding wasting budget filling `G0` only to spill it).
   - **`JoinTable` sizing & Dynamic Bloom Bypass:** HLL NDV sizes the Bloom filter (`~10 * build_ndv` bits) and hash directory cleanly. During `probe`, track runtime `bloom_reject_rate = bloom_rejected / probed_rows`; if `bloom_reject_rate < 0.15` over the first warmup chunks (e.g., 100%-match FK-PK joins like `benches/datafusion` `join`), **bypass the Bloom probe at the step boundary** so no cycles are wasted on non-filtering Bloom checks!
   - **Cost-weighted predicate reordering (`interpreter/mod.rs:272`):** Rank contiguous non-fallible predicates by `(drops / evals) / winsorized_cycles_per_row` (replacing static cost hints with live `rdtsc`-clamped cost per predicate) and persist into `.sgax` v3 / `PlanArtifact` v2 section `0x0004 PROFILE_HINTS`.
   - **Adaptive `SelectionVector` representation switch:** Choose `SelectionVector::Indices` (sparse `< 25%` selectivity) vs dense `SelectionVector::Bitmap` (SIMD-friendly `25%..95%` selectivity, `sagax-data/src/bitmap.rs:542-544`) vs flat `all_valid` using live observed `filter_last_selectivity`.
   - **Hybrid filtered vector search routing:** Use reservoir selectivity $\hat{s}$ to choose linear SIMD scan (`< 1%`), filtered `NeedAnn` with exact dynamic oversample $r = \text{clamp}(1/\hat{s}, 2, 16)$ (`1%..30%`), or Tier 2 GPU (`> 30%`).
   - **`T3`-inspired tuple-centric 3-Tier & GPU cost routing (`SIGMOD 2025`):** Predict pipeline latency cleanly as `est_rows * calibrated_ns_per_row(op_shape, tier) + xfer_ns`, eliminating blind static `min_rows` guesses inside `StageTable` and `GpuCostModel`.
   - **Extended `RunStats` & `OpCounters` telemetry (`crates/sagax-core/src/plugs/runtime.rs:610-655`):** Extend `OpCounters` as a fixed `Copy` struct inside preallocated `DriverScratch::op_counters` (`ALLOC_OPS == 0`: per-op `tier_used`, `winsorized_cycles`, `bloom_rejected`, `pages_skipped_by_stats`, `early_abort_dims_saved`, `gpu_h2d_ns`, `gpu_exec_ns`, `gpu_d2h_ns`, `actual_ndv`) and `RunStats` (only materialized after run completion, outside query hot paths) with `est_rows` vs `actual_rows` (`q_error` diagnostic), `gp2` `spill_compress_ratio`, and `.sgax` `sync_stall_count`.

4. **Decentralized Cross-Node Synopsis Sync (Rendezvous / HRW Hashing over PINC / `PlanArtifact` v2):**
   - For multi-node deployments, collections deterministically map their `StatsSynopsis` (`CollectionId`, row count `N`, `PageStats` min/max, `NumericMoments`, `HllSketch`, merged `ReservoirSample`) to a **Rendezvous (Highest Random Weight, HRW)** responsible node using `blake3(collection_id || node_id)` (`argmax` over active cluster peers).
   - Nodes publish compact incremental synopsis deltas (`~4-32 KiB`, CRDT HLL register `max` + BTW 2023 weighted reservoir merge) to the collection's HRW rendezvous owner over the existing PINC network plane without centralized catalog single points of failure, attaching warm plan cardinalities inside `PlanArtifact` v2 section `0x0004 PROFILE_HINTS`.

### 3.8 Terabyte-Scale Execution, Object Storage (S3/Parquet/Iceberg), and Storage-Agnostic Engine Contract

Because the next-generation query engine built on top of SAGAX will query terabytes of data across S3, Iceberg/Parquet/Lance/Vortex, NVMe, and distributed nodes while keeping SAGAX completely free of storage/HTTP/network crates, every core contract scales without size ceilings or storage assumptions:

1. **Unbounded 64-Bit Addressing & Zero-Copy Wide Storage ABIs:**
   - Widen remaining 32-bit row/value limits in `sagax-vm` and `sagax-data`: `DriverCore::scan_rows_seen: u64` (`driver/mod.rs:140`), `KeptStore` large-value ranges `(u64, u64)` (`kept/store.rs:51`), and `u64` split/row-group counters.
   - Extend `ColumnBufferRef<'a>` (`crates/sagax-data/src/input.rs:49-127`, `Copy`-safe borrowed slices) with `LargeUtf8 { offsets: &'a [i64], ... }`, `LargeBinary`, `LargeList`, and Arrow `Utf8View`/`BinaryView` (`views: &'a [u128], variadic_buffers: &'a [&'a [u8]]`), so S3 Parquet and Arrow Flight sources bind directly with zero re-chunking or offset downcasting.

2. **Terabyte-Scale Bounded-Memory Spilling (`O(1)` Metadata, Multi-Pass Merge, Recursive Partitioning):**
   - **Sequential compressed spill extents (`256 KiB - 16 MiB`) with `O(1)` RAM metadata:** Instead of keeping per-page `PageEntry` structs in memory (`~24-32B/page` -> ~5 GiB on a 10 TB spill, `kept/store.rs:48-70`) or issuing per-page `SpillHandle`s, spilled streams write sequential compressed extents under one `SpillHandle` per partition/run and configure target extent size (`256 KiB - 1 MiB` for NVMe/EBS `gp2`, or `8-16 MiB` so S3 / S3 Express One Zone Multipart Upload `>= 5 MiB` minimum part requirements are met natively).
   - **Bounded multi-pass k-way merge (`ExternalSort`):** Enforce `max_merge_fan_in = (soft_budget / (2 * read_extent_bytes)).clamp(2, 128)` inside `SortMergeCursor` so sorting 10 TB with 10,000+ runs cleanly merges in 2 bounded-memory passes without exceeding `Ledger`.
   - **Recursive salted hash re-partitioning (`depth <= 4`):** Whenever any spilled partition (`10 TB / 256 = 40 GiB`) of `GroupTable`, `DistinctPairSpiller`, or `JoinTable` exceeds `0.75 * budget`, re-partition it recursively into up to 256 salted sub-partitions (`seed + depth`, providing $256^2 = 65,536+$ virtual partitions -> $O(N \log_{256}(N/M))$ linear-I/O scaling instead of quadratic re-scans), falling back to bounded segment passes only under genuine single-key skew.

3. **Object-Storage Latency Hiding & Metadata Pruning (`PageRequest` Extensions, `ALLOC_OPS == 0`):**
   - **Zero-alloc host split cursors (`OpaqueSplitCursor`):** Extend `PageRequest` (`driver/types.rs:176-191`) with `split_cursor: [u64; 2]` (`16`-byte `Copy`, zero `Arc` or heap allocation) alongside `cursor: u64` so a multi-node scheduler can drive hundreds of independent `PipelineDriver`s concurrently over disjoint S3 objects, Parquet row groups, or tablet shards with zero allocations or shared state.
   - **Zero-alloc static + dynamic runtime filter pushdown (`PushdownSpec`):** Include a startup-frozen static slice + `Copy` live dynamic bounds (`min_i64`, `max_i64`, `bloom_words_ptr`, `bloom_word_len`, `topk_cutoff_word`) in `PageRequest` (0 heap allocations per `NeedPage`). An S3/Parquet/Iceberg host can skip entire S3 objects, Parquet row groups, or byte ranges before issuing HTTP GETs (eliminating 95-99% of remote S3 traffic on selective star-joins and TopK).
   - **2-phase late materialization (`pred_projection` -> `Step::NeedRowRanges(RowRangesMeta)`):** Allow scans on wide 100+ column Parquet/S3 files to request `pred_projection` columns first (`Step::NeedPage`), then yield a tiny `Copy` `Step::NeedRowRanges(RowRangesMeta)` descriptor borrowing surviving `(row_start, row_count)` slices from `DriverScratch` (`driver.pending_row_ranges()`) for `out_projection` (cutting S3 GET bytes 10x-50x with zero allocation).
   - **Zero-download metadata fast path (`ResumeInput::SkippedBatch { rows_skipped: u64, stats: PageStats }`):** Allows Parquet/Iceberg footers that prove all rows pass a `COUNT(*)`/`MIN`/`MAX` query (e.g., ClickBench Q0, Q6) to advance accumulators in $O(1)$ without downloading any column chunks from S3.

4. **Distributed Scale-Out Execution Primitives (Pure Library, Zero Network Deps):**
   - Add `AggPhase::{Single, Partial, Final}` to `PlanNode::Aggregate` with canonical little-endian serializable intermediate states (`SumInt` `i128`, `SumF64` `{sum, count}`, `Min`/`Max`, `Count`, partitioned `CountDistinct`) respecting explicit `FloatAggOrder` rules across worker nodes.
   - Export a vectorized `hash_partition_chunk` scatter primitive and `PlanNode::ExchangeInput` / `SinkMode::Partitioned` so the outer engine wires multi-stage distributed shuffles and parallel aggregations over Arrow Flight / QUIC / TCP / RDMA across 16-256+ nodes.

5. **Billion-Vector / Multi-TB Vector Search on Object Storage:**
   - Stage 1 quantized scans (`FixedVectorBits` compresses 1B x 1536-dim vectors to `192 GiB`, easily RAM/NVMe/cache-resident across a small cluster or paged S3 Express) or `Step::NeedAnn` prune down to `k * r` candidate `RowId`/`DocId`s, followed by a single batched `Step::NeedKeys` that the S3/storage layer executes as parallel async byte-range GETs before CPU `ExactF64` / GPU Tier 2 rerank.

6. **Metadata-Only TB/PB Statistics Rollup (`StatsCatalog`):**
   - Per-object / per-row-group `PageStats`, `HllSketch`, and weighted `ReservoirSample` stored in Iceberg/Parquet/manifest footers merge cleanly in memory (`max` over HLL registers + BTW 2023 weighted reservoir merge) in $O(\text{objects})$ with zero data scans across 10,000+ S3 objects.

---

## 4. Approaches Considered and Rejected Forks

| Approach | Summary | Decision | Why |
|---|---|---|---|
| **3-Tier architecture: precompiled `core::arch` SIMD (Tier 0) + selective Cranelift PIC (Tier 1) + `GpuExecutor` plug & direct emitter (Tier 2)** | Precompile wide CPU/GPU math; use Cranelift purely for loop/control-flow fusion; emit PTX/SPIR-V/WGSL/MSL directly for custom GPU kernels | **Chosen** | Zero new Cargo dependencies; preserves `Ledger`, `wasm32`, PIC `.sgax` caching, sub-ms JIT compile, and 4-way equivalence |
| **Adopt MLIR + LLVM (or MLIR + TPDE)** | Represent relational + vector plans in MLIR dialects and lower via LLVM or TPDE | **Rejected** | `ladner-2026-mlir-tpde.md`: pulls C++ MLIR/LLVM dependencies, adds 5-150 ms compile latency, bypasses `Ledger`, breaks `wasm32`, and adds no wide-SIMD gain over `core::arch` |
| **Bundle GPU crates (`wgpu`, `cudarc`, `ash`, `metal`) or `libcudf` inside `sagax`** | Own GPU device context, memory manager, and runtime in `sagax` | **Rejected** | Violates "library, not a runtime" and zero-dependency goals; `sirius-2025-gpu-sql.md` shows `libcudf` breaks OS/arch portability |
| **Embed HNSW/IVF/DiskANN storage inside `sagax`** | Make SAGAX own graph/vector index persistence and memory | **Rejected** | Violates SAGAX's storage boundary; host-plugged `Step::NeedAnn` supports CPU HNSW/DiskANN (`patel-2024-acorn.md`) and GPU CAGRA (`nvidia-2024-cuvs-cagra.md`) equally |

---

## 5. Phased Implementation Plan

### Phase 1: Zero-Copy Columnar, Vector, Dictionary/RLE, and Device Substrate (`sagax-core`, `sagax-data`)

1. **Zero-copy `FixedVector`:** Change `ColumnData::FixedVector { dim: u32, data: Buf<f32> }` (`crates/sagax-data/src/vector.rs`) so `ColumnBatch::bind_range` lends `data` via `Buf::lend` in $O(1)$ (`is_flat()` returns `true` when owned/flat).
2. **Zero-copy lent `Utf8`/`Binary` (`LentUtf8` / `LentBytes`):**
   - Add `ColumnData::LentUtf8` / `ColumnData::LentBytes` holding `{ offsets: *const i32, offset_len: usize, data: *const u8, data_len: usize, start: usize, len: usize, checked: bool }` (pointers clear in `release_lent()` on yield/end identically to `Buf::release_lent()`, `Contract P` preserved).
   - Add `CheckedBatch::bind_range` (`unsafe` contract already proven once by `CheckedBatch`), and update `DriverCore::bind_staged_pred` (`crates/sagax-vm/src/driver/decode.rs:419-434`) to dispatch through `CheckedBatch` when supplied by `ResumeInput::CheckedBatch` so `window_is_clean` is **never** re-run per chunk and zero `StringView`s are allocated during predicate filtering.
   - Direct consumers (`cmp_offsets_param`, `like_offsets`, `hash_key_columns`, `topk_rank`) read `LentUtf8`/`LentBytes` directly (clamping offsets `[min(data_len)]` whenever `!checked`), falling back to `materialize_views_into(&mut scratch_views)` only for operators requiring `StringView`s (e.g. regex/custom `Expr::Call`).
3. **`Copy`-safe Dictionary, Run-End (RLE), Zone-Map `PageStats`, and `all_valid` fast paths:**
   - Because `ColumnBufferRef<'a>` (`crates/sagax-data/src/input.rs:49-127`) derives `Copy` and uses borrowed `&'a ColumnBufferRef<'a>` (zero heap allocation), add:
     - `DictCodesRef<'a> { U8(&'a [u8]), U16(&'a [u16]), I32(&'a [i32]) }`
     - `ColumnBufferRef::Dictionary { codes: DictCodesRef<'a>, values: &'a ColumnBufferRef<'a>, dict_len: usize, validity: &'a [u8] }`
     - `ColumnBufferRef::RunEnd { ends: &'a [u32], values: &'a ColumnBufferRef<'a>, validity: &'a [u8] }`
     - `ColumnBufferRef::LargeUtf8`, `LargeBinary`, `LargeList` (`offsets: &'a [i64]`), and Arrow `Utf8View` / `BinaryView` (`views: &'a [u128], variadic: &'a [&'a [u8]]`) for zero-copy S3 Parquet/Arrow interoperability.
   - Enforce invariants in `check_buffer` (bounds-check every code `< dict_len`, monotonic strictly-increasing non-empty `ends`, `64-bit` offset bounds, recursive `check_buffer(values, ...)`) and runtime bounds-clamping on `!checked` paths.
   - Add `PageRequest` extensions (`split_cursor: [u64; 2]`, `Copy` `PushdownSpec`, `Step::NeedRowRanges(RowRangesMeta)` borrowing `driver.pending_row_ranges()`, `ResumeInput::SkippedBatch`) and widen `DriverCore::scan_rows_seen: u64` + `KeptStore::larges: (u64, u64)`.
   - Add `PageStats` (`min`, `max`, `null_count`, `all_valid`) to `ColumnBatch`/`RowPage` metadata so `Scan`/`Filter` skips whole pages provably disjoint from monotonic filter bounds (ClickBench Q6, Q37-Q42, and range-bounded vector pre-filters).
   - Specialize `(validity.is_all_valid(), sel.is_flat())` tight loops across `sagax-simd`, `GroupTable`, and `JoinTable` with hoisted bounds checks (`0` per-row branches).
   - Preallocate `StatsCatalog` hooks, flat `LocalReservoir<k>`, inline `[u8; 4096]` `HllSketch`, `40B Copy` `NumericMoments`, and `Copy` `OpCounters` inside `Workspace`/`DriverScratch` (`ALLOC_OPS == 0` on every run).
4. **Quantized zero-copy vector column types:** Add `DataType::FixedVectorF16(u32)` (`Buf<u16>`), `DataType::FixedVectorI8(u32)` (`Buf<i8>` + optional per-row affine scale/bias), and `DataType::FixedVectorBits(u32)` (`Buf<u64>`, 1-bit binary vectors), with matching `ColumnBufferRef`, `ScalarValue`, and `ParamValue` variants (`gao-2024-rabitq.md`, `vardanian-2024-simsimd-usearch.md`).
5. **Device-resident handles & dual tile sizing:** Add `DeviceBuf { device_id: u32, handle: u64, byte_offset: u64, byte_len: u64 }` and `ResumeInput::DeviceBatch(DeviceColumnBatch<'a>)` in `sagax-data/src/input.rs`. Keep `DEFAULT_CHUNK_CAP = 1024` for Tier 0/1 CPU pipelines while permitting host-sized super-batches (`65,536` to `1,048,576` rows) for Tier 2 GPU-eligible stages (`shanbhag-2020-crystal.md`).

### Phase 2: In-Place Lent String, Substring SIMD, and Dictionary Filtering (`sagax-simd`, `sagax-vm`)
*Targets DataFusion `filter`, `req_point`, `req_filter` and ClickBench Q10-Q27, Q30.*

1. **In-place offset comparison (`cmp_offsets_param`):** Operates directly on `(offsets: &[i32|i64], data: &[u8], start, sel, cmp_op, needle: &[u8], checked: bool)` via specialized `(all_valid, flat_sel)` unrolled tight loops across `scalar`, `sse2`, `avx2`, `avx512`, `neon`, `simd128` (`ALLOC_OPS == 0`):
   - Zero-data-touch fast path for `col = ''`, `col <> ''`, and `LENGTH(col)` (`offsets[i+1] - offsets[i]` compared purely in SIMD integer registers, skipping >90% of `SearchPhrase <> ''` rows on ClickBench Q10-Q19 without touching string payload bytes).
   - For `Eq`/`Ne` on `needle.len() <= 16` (`country` 2B, `id` 12B, UUIDs): compare `(offsets[i+1] - offsets[i]) == needle.len()` then compare unaligned `u16`/`u32`/`u64`/`u128` in registers without allocating `StringView`s.
   - Clamp offsets on `!checked` batches (`s.min(data.len())`, `e.clamp(s, data.len())`) so memory safety never relies on prior checks.
2. **Mula two-byte SIMD `contains` & `like_offsets` (`sagax-simd/src/text.rs`):**
   - Replace the scalar `h[i..].iter().position(...)` loop (`text.rs:99-113`) with Mula's two-byte (`needle[0]` + `needle[k-1]`) broadcast SIMD search across `AVX2` (32B), `AVX-512` (64B), `NEON` (16B), and `wasm simd128` (16B) (`mula-2018-simd-substring-and-spill-compression.md`), plus SIMD ASCII case folding (`| 0x20`), guarding buffer tails via scalar suffix once `< SIMD_WIDTH` bytes remain.
3. **Direct dictionary-code filtering (`filter_dict_codes`):** Evaluate `=`, `<>`, `IN (...)`, and `LIKE` once against the page's dictionary `values` into a stack/charged dictionary-hit bitmask, then filter rows via 1 bit test per `codes[i]` (`clickbench-43-queries-and-bottlenecks.md`).

### Phase 3: `DirMode::Dense`, 16B `InlineSlot` `GroupTable`, `SpillTable` Multi-Agg & `CountDistinct` Fix, and Prefix `TopK` (`sagax-vm`, `sagax-simd`)
*Targets DataFusion `groupby` (`1.30s -> <0.11s`), ClickBench `COUNT(DISTINCT)` (Q3-Q5, Q8-Q9, Q11, Q13, Q28), high-card `GROUP BY` (Q11-Q19), `Q29` (90 `SUM`s), and `ORDER BY Title LIMIT 10` (Q25-Q27).*

1. **Contiguous L1-resident `DirMode::Dense` & Dictionary `GroupTable`:**
   - Eliminate `GROUPS_PER_PAGE = 256` (`group_table/mod.rs:62`) page splitting, per-chunk `plan_runs` sorting (`mod.rs:264-296`), and repeated `drive` dispatch for bounded integer grouping keys (`Int64`, `Timestamp`).
   - Start optimistically in `DirMode::Dense`: `{ base_key: i64, span: usize <= 65_536, slot_map: ChargedVec<u32>, null_group: u32, arrival_keys: ChargedVec<i64>, states: ChargedVec<u8> (fixed stride per group, 8/16/32/64B aligned in L1/L2) }`. Use `StatsCatalog` `PageStats` (`[min_key, max_key]`) + `HllSketch` `est_ndv` (and `Every Row Counts` multi-col sample estimate) to select initial directory capacity, seed `DirMode::Dense` span directly, or start high-cardinality queries (`est_ndv >= 1M`) straight in 256-way `SpillTable`.
   - Hot lookup per row `r`: `let delta = key.wrapping_sub(base_key) as u64;`. If `delta < span`, `slot_map[delta as usize]` yields dense `gid` directly (`EMPTY = u32::MAX` assigns next monotonic `gid` in arrival order and writes `arrival_keys[gid] = key`; specialized `(all_valid, flat_sel)` loop compiles to ~4 native instructions/row updating contiguous L1 state slots!). NULL maps to `null_group`. On the first out-of-range key (`delta >= span`), `promote_to_hash()` materializes existing `arrival_keys` + packed state regions into the standard `KeptStore` + hash directory preserving exact arrival order and exact `SumF64` accumulation order (`0` lost rows, `0` re-ordering).
   - Eliminate the 3 `.to_vec()` heap allocations per spilled page in `group_table/settle.rs:188, 196, 199` by reusing preallocated `Settle` scratch `ChargedVec`s (`ALLOC_OPS == 0`).
   - For `Dictionary` single-column keys, index directly by `codes[i]` (`0..dict_len`) into dense contiguous state slots per batch, merging into the global directory once per batch.
2. **True 16-byte `InlineSlot` + incremental directory over existing 256-way `SpillTable`:**
   - Replace `Slot { hash: u64, addr: u64 }` (`group_table/dir.rs:27-30`) with exact **16-byte** `InlineSlot { tag_and_addr: u64, key_bits: u64 }` (4 slots per 64B cache line, keeping `dir.rs`'s sliced incremental growth!):
     - Single fixed-width/inline key: `tag_and_addr` packs `[tag_non_zero: 8b | pending_or_real_addr: 56b]` (page+slot fit well below 56 bits; `0` = empty slot) and `key_bits` stores `i64` / `Timestamp` / canonical `f64_key_word` / 7-byte packed string `(len << 56) | raw_7B`. Hash matches compare `key_bits` in registers **without** calling `eq_store` or `KeptStore::cell`.
     - Multi-column or >7B string keys: `key_bits` stores full 64-bit hash and falls back to `eq_store`.
   - Batch probe 8 slots ahead using `_mm_prefetch` (`kuiper-2024-external-hash-aggregation.md`). Reuse existing 256-way hash-partitioned `SpillTable` (`group_table/spill.rs`), adding **recursive salted re-partitioning (`depth <= 4`)** for TB-scale overflowed partitions plus **`AggPhase::{Single, Partial, Final}`** and **`hash_partition_chunk`** for distributed scale-out.
3. **Lift `MAX_AGGS = 63` (`group_table/spill.rs:35`) to unblock ClickBench Q29 (`90` `SUM`s):**
   - Notice in `spill.rs:33-35` that a single `u64` filter mask holds 63 filter bits + `APPLIED` bit for **filtered** aggregates, even though unfiltered aggregates (`agg.filter.is_none()`, like all 90 sums in ClickBench Q29!) need **0 filter bits**.
   - Track distinct filter predicates (`dense_filter_idx: Option<u8>`) so unfiltered aggregates share bit `0` or require no filter bit; when distinct `agg.filter.is_some()` predicates exceed 63, store `[u64; FILTER_WORDS]` inline words per row in `RowStream` + `Settle`. ClickBench Q29 (`0` filter predicates!) needs only **1 word**!
4. **Eliminate the ~4 MiB `CountDistinct` settle ceiling (`DistinctPairSpiller`, fixing `pairs.rs` & `settle.rs:12-15`):**
   - Currently `SpillTable` partitions solely by `group_key` hash, so ungrouped ClickBench Q3-Q5 (`COUNT(DISTINCT UserID)`, ~17M values) puts 100% of rows in `G0`, and skewed grouped distincts overflow one partition's `pair` table (`out_of_budget()`).
   - Introduce `DistinctPairSpiller`: hash each valid non-null `(group_id/group_key, value)` pair (or `(0, value)` when ungrouped) into `P <= 256` radix partitions (`(pair_hash >> 56) & (P - 1)`), spilling compressed pair blocks when local pair buffer reaches budget. Each partition runs local open-addressed distinct deduplication (re-partitioning with a salted hash if a single sub-partition still exceeds budget), then increments `group_row.count` / emits exact distinct counts once per unique pair. Bounds memory strictly inside `Ledger` at 100M+ distinct values while keeping group emission in exact arrival order and `Float64` `Sum`/`Avg` accumulation in exact row order!
5. **Fused packed accumulators + `Float64` `Sum`/`Avg` CSE + streaming `GroupTable -> BoundedTopK`:**
   - Co-locate `Count(*)`, `Sum(x)`, `Avg(x)`, `Min(x)`, `Max(x)` into one packed state struct per group and emit one fused vectorized update loop (`all_valid` specialization when null-free).
   - Detect `Sum(x)` + `Avg(x)` with identical expression and filter on **`DataType::Float64`** (`SumF64`, `agg.rs:59-64`) and compute both from one `{ sum: f64, count: u64 }` slot. On **`DataType::Int64`**, keep `SumInt` (`exact i128`) and `SumF64` (`f64` for `Avg`) co-located inside the same cache line (never alias `i128` to `f64`!).
   - Stream `GroupTable` finalization directly into `BoundedTopK` without materializing intermediate `Vec<ScalarValue>` rows (ClickBench Q10-Q24 `GROUP BY ... ORDER BY c DESC LIMIT 10`).
6. **Zero-alloc `BoundedTopK::admit` & sound 8-byte string prefix rank-gate (`topk_rank.rs`):**
   - Replace `Vec<ScalarValue>` + `key_buf.clone()` in `crates/sagax-vm/src/driver/topk_rank.rs:103-113` (`Ranked::admit`) with a preallocated `k`-slot flat columnar payload slab overwritten in place (reusing key byte slices from `DriverScratch`, `ALLOC_OPS == 0` even during heap warmup/tightening!).
   - Extend `topk_rank.rs:15-22` with `RankKind::BytesPrefix8` over `StringView` and `LentUtf8`/`LargeUtf8`/`LentBytes`: pack first 8 raw bytes big-endian (zero-padded at the tail) as a **conservative** `u64` prefix ranker:
     - Admit to full byte compare (`TopKGate::ByKey`) whenever `prefix_rank <= limit_rank` (preserving exactness on `""` vs `"\0"`) and reject branchlessly whenever `prefix_rank > limit_rank` (ClickBench Q25-Q27).

### Phase 4: Adaptive Direct-Array, 16B Inline-Key Prefetched `JoinTable`, Selection-Aligned Zero-Copy Emit, and Bloom Pushdown (`sagax-vm`)
*Targets DataFusion `join` in both modes (`5.30s -> <0.25s` dense, `<0.60s` hash table).*

1. **Strictly budgeted `DirMode::Dense` direct array (`JoinTable::seal`, all 6 `JoinKind`s):**
   - Restricted strictly to identical `(Int64, Int64)` or `(Timestamp, Timestamp)` equijoin keys (mixed `Int64`/`Float64` joins remain on the canonical hash path so `3 == 3.0` and `f64_key_word` parity hold; `NULL` build/probe keys are tracked cleanly for `Right`/`Full` `drain()`).
   - Track exact `(min_key, max_key)` during build; compute `span = (max_key as i128 - min_key as i128 + 1)` using overflow-free integer arithmetic during `begin_seal` (`crates/sagax-vm/src/blocking/join_table/seal.rs:116-191`). When `span <= 1024` or (`density >= 0.15` and `span * 8` fits `Ledger` grant), execute `seal` across budgeted steps (`Step::ZeroDense`, `Step::Pass1Dense`, `Step::ZeroDups`, `Step::Layout`, `Step::Pass3`) populating flat `u64` `dense_entries` (`NO_MATCH = u64::MAX` / `RowAddr` / `DUP_BIT | dups_off`) plus `matched_bits` for all 6 `JoinKind`s (`Inner`, `Left`, `Semi`, `Anti`, `Right`, `Full`).
   - Probe step becomes a specialized `(all_valid, flat_sel)` branchless loop: `let delta = k.wrapping_sub(min_key) as u64; let e = if delta < span { dense_entries[delta as usize] } else { NO_MATCH };` (1 L1/L2 load/row, `ALLOC_OPS == 0`).
2. **True 16-byte `InlineJoinSlot` + 8-ahead software prefetching (general hash mode):**
   - Pack exact **16-byte** `InlineJoinSlot { key_bits: u64, entry_word: u64 }` (`entry_word == NO_MATCH` marks empty; `tag` derived from top hash byte matches `dups`/`RowAddr` below `2^47`; zero heap bloat):
     - Single `Int64`/`Timestamp` key: `key_bits = raw as u64`.
     - Canonical `Float64` key: `key_bits = f64_key_word(v)`.
     - Short `String`/`Bytes` key (`len <= 7`): `key_bits = ((len as u64) << 56) | low_7_bytes_le` (injective bijection: `""` != `"\0"` != `"\0\0"`!).
     - Composite or `> 7B` key: `key_bits = hash64` + verified fallback to `probe_key_eq`.
   - Batch-probe 8 slots ahead with `_mm_prefetch` (`birler-2024-hashtable.md`); identical-key-type confirmation happens directly from `slot.key_bits` without touching `KeptStore::cell`.
3. **Build-side min/max + L2-resident blocked Bloom filter + Dynamic Bloom Bypass:**
   - Size hash directory & cache-line-aligned blocked Bloom filter (`~10 * build_ndv` bits) from `HllSketch` / exact build rows during `seal`; vector-probe incoming batches to skip `NO_MATCH` keys before touching hash slots.
   - Track runtime `bloom_reject_rate = bloom_rejected / probed_rows` in `OpCounters`; automatically bypass the Bloom check at the step boundary whenever `bloom_reject_rate < 0.15` (so 100%-match FK-PK joins pay zero Bloom overhead), and propagate live `(min_key, max_key, bloom_ref)` into `PageRequest::PushdownSpec` so S3/Parquet scans prune non-matching objects before reading.
   - Add recursive salted re-partitioning (`depth <= 4`) on spilled join partitions (`blocking/join_table/spill.rs`) so TB-scale joins stay strictly bounded in $O(N \log_{256}(N/M))$ I/O.
4. **Selection-aligned, Contract-P-safe 1:1 Inner Join Fast Path (`JoinTable::probe` / `emit`):**
   - When `kind == JoinKind::Inner && on.is_none() && !self.pass_mode && all_matches_are_single` (all resolved rows have `e != NO_MATCH && (e & DUP_BIT) == 0`, OR fast compacted count of `e != NO_MATCH`):
     - **Case A (`matched_count == n && chunk.selection.is_flat()`):** Do NOT call `build_candidates`, `plan`, or `append_selected`. Lend left columns from `chunk` directly into `out` (just like `join` 1:1) and call `self.store.gather(matched_addrs, &self.right_cols, out_right)` directly into `out` columns!
     - **Case B (`matched_count < n` or `!chunk.selection.is_flat()`):** Compact matching left physical rows `out_left_phys` and build `out_right_addrs` together in one flat pass (aligned 1:1 with `out.selection = Flat(matched_count)`), compacting left via `append_selected` and gathering right straight into `out` (eliminating the double `cand` + `gather` copy & swap in `probe.rs:317-351, 467-512`!).
     - Fall back cleanly to `expand` + `build_candidates` whenever `Probed::More` splits across multiple yields so `Contract P` lifetimes always hold across yields.

### Phase 5: `KeptStore`-Backed `ExternalSort`, 8-Bit Radix Sort, and Cloud-Hardened Spill I/O (`sagax-vm`, `sagax-data`, `sagax-core`)
*Targets DataFusion `sort` (`25.4s -> <3.0s`) and `gp2` / cloud spill resilience.*

1. **Eliminate per-row heap allocations:** Move `ExternalSort` (`crates/sagax-vm/src/blocking/sort.rs`) onto `KeptStore` column storage (`kuiper-2023-rows-made-for-sorting.md`), deleting per-row `Vec<ScalarValue>`, `sort_key: Vec<u8>`, and `tie_key: Vec<u8>`.
2. **Exact NULL handling + reused order words + stable 8-bit LSD/MSD radix sort:**
   - Keep `null_addrs: ChargedVec<RowAddr>` separate so all `2^64` `Int64` keys stay collision-free. If `keys.len() == 1`, `null_addrs` emits directly in arrival order per `NullsFirst`/`NullsLast`; if `keys.len() > 1`, recursively sort `null_addrs` on `keys[1..]` (preserving exact multi-key SQL `NULLS FIRST`/`NULLS LAST` ordering!).
   - Reuse existing `sagax_core::{i64_order_word, f64_order_word}` (`sort_key.rs:378-393`) for non-null `Int64`/`Timestamp`/`Float64` (`!word` for `SortDir::Desc`), and big-endian 8-byte prefix (with `!word` for `Desc`) for strings/bytes.
   - Maintain an explicit row arrival ordinal (`u64` or `RowAddr` page/slot order); stable 8-bit LSD radix sort (<=8B single key, skipping constant-byte passes in $O(1)$!) preserves input arrival order automatically (removing the need for `TopKUnlimited` per-row tie-key allocation, `driver/mod.rs:104`). Multi-column and long string keys use MSD radix + `sort_unstable` tie-break against `KeptStore` values. Charge 2x `(u64, RowAddr)` scratch buffer to `Ledger`. Preserve `prefix_sorted_len` streaming group flushes (`sort.rs:55-58`).
3. **Streaming compressed cloud/S3 spill, `O(1)` extent metadata, bounded multi-pass merge, & async seam:**
   - Replace the uncharged `Vec::new()` in `ExternalSort::spill_current_run` (`sort.rs:143-160`) and per-page `PageEntry` metadata with preallocated reusable sequential compressed extent buffers (`ALLOC_OPS == 0` across runs) under one `SpillHandle` per run (`256 KiB-1 MiB` for EBS/NVMe or `8-16 MiB` for S3 Multipart Upload `>= 5 MiB`), pure-Rust block compression, zero `fsync` on ephemeral spills, bounded `max_merge_fan_in` multi-pass k-way merge inside `SortMergeCursor`, and opt-in `Step::NeedSpill(SpillIoMeta)` (`driver.pending_spill()`).
4. **Chunked zero-copy emit:** Stream `SortMergeCursor` via `KeptStore::gather` in 1,024-row chunks directly into `RowSink::emit_chunk`.

### Phase 6: Zero-Copy Vector Engine, Compiled/Precompiled Vector Queries, `.sgax` v3 / `PlanArtifact` v2 Cloud Hardening & Gate, and Vector Indices

1. **Fix vector query bottlenecks (`sagax-vm`, `sagax-simd`):**
   - Remove `RegInst::Distance` from `vector_sources` (`eval.rs:281-284`); evaluate `(Col, Param)` directly in `eval_ext.rs` with zero query broadcasting. Precompute `||query||` once per run in `PreparedParamTables`.
   - Detect `fma`, `avx512fp16`, `avx512vnni`, `avx512vpopcntdq` in `SimdTable::detect` (`sagax-simd/src/lib.rs:175-220`).
   - Add dual-precision batch `SimdTable::prims` kernels writing straight to `Buf<f64>`: `ExactF64` (4-way `f64` FMA + 4-row tiling + `const DIM` monomorphizations `128..3072` + generic, matching `scalar.rs:486-524` bit-exact edge cases within `< 1e-12`) and `FastScan` (`f32` FMA, `f16`, `i8`, 1-bit `binary` `popcnt`).
   - Add **proven-exact monotonic `L2^2` early-abort TopK** per Section 3.4(6) (handling both `keys.len() == 1` exact `partial_sq > threshold_sq` and `keys.len() > 1` `partial_sq > threshold_dist.next_up().powi(2).next_up()`, plus `NaN`/`+Inf` bypass).
2. **Compiled & precompiled vector queries, `.sgax` v3 + `PlanArtifact` v2 clean-break format, and native gate (`sagax-jit`, `sagax-cache`):**
   - Implement the clean break to `.sgax` v3 (`SGAX_FORMAT_VERSION = 3`, 64B header + `page_size`-aligned front blob region + backward `SegmentRecord` v3) + `PlanArtifact` v2 (`PLAN_ARTIFACT_MAGIC = *b"SGPA"`, 24B header, MAC-before-LZ4-decompress, `max_artifact_bytes`, D12 `ArtifactOrigin` enforcement) + `Bytecode` v3 (`BYTECODE_VERSION = 3`) sharing the Unified Tagged Section Table (`0x0001..0x0004`, Section 3.6).
   - Add `KernelClass::VectorFilterTopK` inside section `0x0002 CPU_NATIVE_BLOB`: Cranelift fuses metadata filters (`FilterLoop`), invokes `ExactF64`/`FastScan`/early-abort `NativeCtx` distance primitives on survivors, and updates `TopKGate` directly with zero `Float64` materialization.
   - Implement `UnmapSafety`-proven in-place segment recycling (`retiring_files` -> `recyclable_files` strictly when `live_map_count == 0`, Page 0 header overwrite + 36B tail sentinel wipe) and lazy reclaim of pre-existing v1/v2 cache files without startup storms or `posix_fallocate` stalls.
   - Add `Engine::precompile_plans(&[&[u8]])` + `CloudProfile` defaults (`Copied`/`mlock`, coalesced `min_sync_interval_ms` group-commit, IOPS stall backoff, and winsorized preemption-clamped `rdtsc` in `sagax-vm/src/gate.rs`).
   - Measure and populate `sagax-cache/src/gate.rs` and `sagax-simd/src/gate.rs` via `benches/benches/native_tier.rs`, activating `LayoutWalk`, `FilterLoop`, `KeyLoop`, and `VectorFilterTopK`, while retiring unmeasured legacy `MultiFilter` and `LayoutDecode`.
3. **First-class vector indices (`sagax-core`, `sagax-plan`, `sagax-vm`):**
   - Extend `IndexSchema` (`sagax-core/src/plugs/mod.rs:59-70`) with `IndexKind::Ordered | IndexKind::Vector { field: FieldId, dim: u32, metric: DistanceMetric, normalized: bool, encoding: VectorEncoding }`.
   - Add `PlanNode::VectorIndexScan` and zero-alloc `Step::NeedAnn(AnnMeta)` (`index`, `k`, `oversample`, `cursor`, borrowing preallocated `query` slice and `filter_bitmap` from `DriverScratch`, `driver.pending_ann()`, `ALLOC_OPS == 0`) answered via `ResumeInput::Batch` / `CheckedBatch`.
   - Lower `TopK(Distance)` + optional `Filter` over a vector-indexed collection into selectivity-aware `NeedAnn` using `StatsCatalog` reservoir selectivity $\hat{s}$: linear SIMD scan (`< 1%`), bitmap pre-filter + iterative cursor pagination with dynamic oversample $r = \text{clamp}(1/\hat{s}, 2, 16)$ (`1%..30%`), or Tier 2 GPU (`> 30%`, `patel-2024-acorn.md`, `filtered-ann-2025-systems.md`), followed by batched `NeedKeys` + `ExactF64` rerank.

### Phase 7: Tier 2 Zero-Dependency GPU Execution (`sagax-core`, `sagax-jit`, `sagax-vm`, `sagax-cache`)

1. **Concrete zero-dep, zero-alloc `GpuExecutor` plug & device memory contract (`sagax-core`):**
   ```rust
   pub trait GpuExecutor: Send + Sync + 'static {
       fn profile(&self) -> &GpuHardwareProfile;
       fn target_tag(&self) -> &GpuTargetTag; // borrowed, 0 alloc
       fn compile_kernel(&self, spec: &GpuKernelSpec) -> Result<GpuKernelId>; // run_job only
       fn alloc_device(&self, bytes: usize, align: usize) -> Result<DeviceBuf>; // gated by Ledger
       fn free_device(&self, buf: DeviceBuf);
       fn upload_async(&self, stream: u8, dst: DeviceBuf, host_src: &[u8]) -> Result<()>;
       fn download_async(&self, stream: u8, host_dst: &mut [u8], src: DeviceBuf) -> Result<()>;
       fn dispatch(&self, id: GpuKernelId, stream: u8, bindings: &[DeviceBuf], params: &[u8], rows: u32) -> Result<GpuDispatchStats>;
       fn wait_event(&self, stream: u8) -> Result<()>; // retires err_row in batch order
   }
   ```
   - `ColumnBufferRef::to_device_layout` reuses preallocated 2-stream pinned host staging buffers in `Workspace` (`ALLOC_OPS == 0` during GPU dispatch); variable-length UTF-8/Binary transfers as `(offsets: i32[]|i64[], data: u8[], validity_words: u64[])`; errors are written via filter-gated `atomicMin(&err_row, row_idx)` in a pinned `u32` status buffer checked strictly in submission order on `wait_event(stream)`. VRAM allocations charge `Ledger` before driver allocation.
2. **Tier 2A (0 ms compile): Precompiled host GPU kernels:**
   - Canonical host kernels (`VectorBatchDist(metric, encoding)`, `VectorTopK`, `VectorFilterBitmap`, `FixedFilter`, `RadixSort`, `HashAgg`) plus host-owned `cuVS/CAGRA` behind `Step::NeedAnn` (`nvidia-2024-cuvs-cagra.md`).
3. **Tier 2B: Pure-Rust direct `Bytecode -> PTX / SPIR-V (Vec<u32>) / WGSL / MSL` emitter (~500-1,000 LOC, zero deps):**
   - Emits fused compute kernels (`Filter -> Project -> Distance -> BlockPartialTopK`) directly from verified `ExprCode` / `StageOp` SSA registers (`khronos-2024-spirv-spec.md`, `shanbhag-2020-crystal.md`), enforcing `GpuHardwareProfile` rules from Section 3.3-3.4 (`no f64/i64 on MSL`; Dekker `TwoSum` only where `contraction_disabled_ok` is guaranteed; oversample+CPU `ExactF64` rerank on WGSL; filter-gated `atomicMin(&err_row, row_idx)`). Compiled asynchronously in `run_job`, stored in `.sgax` v3 section `0x0003 GPU_KERNEL_BLOB`, and portable via `PlanArtifact` v2.
4. **Double-buffered async DMA, `T3` tuple-centric calibration, & step-boundary fallback:**
   - Extend `StageTable` (`sagax-vm/src/state.rs`) with `gpu_slot` + `T3`-calibrated `GpuCostModel` (`est_rows * calibrated_ns_per_row(op_shape, Tier2) + xfer_ns` vs Tier 0/1). Pipeline 2 host-pinned DMA streams (`stream 0` / `stream 1`) on compensating super-batches (`64K-1M` rows), retiring errors in submission order and recording `gpu_h2d_ns`/`gpu_exec_ns`/`gpu_d2h_ns` in `OpCounters`; fall back cleanly at step boundaries to Tier 0/1 below `min_rows`, during background compile, on VRAM `Ledger` refusal, or for unsupported operators.

---

## 5.5 ClickBench 43-Query Full Coverage Matrix (Q0-Q42, 100M Rows, 105 Columns)

| ClickBench Queries | Workload Pattern | SAGAX Optimization & Verification |
|---|---|---|
| **Q0-Q2** | Full-scan `COUNT(*)`, filtered `COUNT(*)` (`AdvEngineID <> 0`), `SUM(AdvEngineID), COUNT(*), AVG(ResolutionWidth)` | `all_valid` fast path + zero-copy fixed scans + fused ungrouped `Aggregate` + packed `{SumInt, SumF64}` state |
| **Q3-Q5** | Ungrouped `COUNT(DISTINCT UserID)` (~17M distincts), `AVG(UserID)`, `COUNT(DISTINCT SearchPhrase)` | **Phase 3 `DistinctPairSpiller`:** removes ~4 MiB `CountDistinct` settle cliff (`settle.rs:12-15`), scaling to 100M+ distinct within any `Ledger` |
| **Q6-Q7** | `MIN(EventDate), MAX(EventDate)`, range filters (`EventDate >= ... AND EventDate <= ...`) | **Phase 1 `PageStats` zone-map pruning** skips disjoint columnar/row pages completely + SIMD range filter |
| **Q8-Q9** | `GROUP BY AdvEngineID / RegionID` with `COUNT(DISTINCT UserID)` | `DirMode::Dense` + pair-hashed `DistinctPairSpiller` |
| **Q10-Q19** | `SearchPhrase <> ''` (>90% empty strings), `GROUP BY SearchPhrase / UserID ... ORDER BY c DESC LIMIT 10` | **Phase 2 `cmp_offsets_param` `<> ''` offset-only SIMD** (skips >90% string bytes) + 16B `InlineSlot` + existing 256-way `SpillTable` + streaming `GroupTable -> BoundedTopK` |
| **Q20-Q27** | `WHERE URL LIKE '%google%'`, `WHERE SearchPhrase <> '' AND Title LIKE '%...%' ... ORDER BY Title LIMIT 10 OFFSET 1000` | **Phase 2 Mula two-byte SIMD `contains`/`like_offsets`** (replacing `text.rs:99-113` scalar loop) + **Phase 3 `RankKind::BytesPrefix8`** prefix `TopK` gate |
| **Q28** | `REGEXP_REPLACE(Referer, ...)` + `AVG(LENGTH(Referer))` + `COUNT(DISTINCT RegionID)` | Host `Dialect` registers `REGEXP_REPLACE` via `Expr::Call`; `LENGTH(col)` runs zero-data-touch SIMD `offsets[i+1] - offsets[i]`; `DistinctPairSpiller` scales `COUNT(DISTINCT)` |
| **Q29** | **`90` `SUM(TraficSourceID...)` aggregates in one `SELECT`** | **Phase 3 lifts `MAX_AGGS = 63` (`spill.rs:35`)** (filter-bit allocation only for filtered aggregates + multi-word `fmask`) + packed vectorized `SumInt` pass |
| **Q30-Q35** | Wide multi-column `GROUP BY`, `IN (...)`, fixed/dict columns, `LIMIT 10` | **Phase 1 `Dictionary`/`RunEnd`** + **Phase 2 `filter_dict_codes`** + **Phase 3 `DirMode::Dense` / `InlineSlot` / streaming `BoundedTopK`** |
| **Q36-Q42** | Selective point/range filters (`WatchID = ...`, `UserID = ...`, `EventTime` windows), `ORDER BY EventTime` | `PageStats` pruning + SIMD predicates + **Phase 5 `ExternalSort` 8-bit radix sort** |

---

## 6. Per-Feature Honesty Table

| Feature | Math / Semantics | Performance Claim | Scale & Streaming | Status |
|---|---|---|---|---|
| `LentUtf8`/`LentBytes` + Mula SIMD `LIKE` + zero-alloc `Dictionary`/`RunEnd`/`PageStats` | Exact UTF-8 equality, prefix, substring, ASCII-fold; clamped `!checked`; conservative zone maps | Eliminates per-chunk `window_is_clean` + `StringView` build on filtered rows and scalar `contains` | Streams 1,024-row chunks, 0 alloc | `not-yet` |
| `DirMode::Dense` + 16B `InlineSlot` + `MAX_AGGS > 63` + `DistinctPairSpiller` | `null_group` + wrapping delta; `Float64` `Sum`/`Avg` CSE (`Int64` keeps exact `SumInt`); arrival order kept | Eliminates `GROUPS_PER_PAGE = 256` split & `plan_runs`; unblocks ClickBench Q3-Q5 & Q29 | `DistinctPairSpiller` + existing 256-way `SpillTable` inside `Ledger` | `not-yet` |
| Budgeted `DirMode::Dense` + 16B `InlineJoinSlot` + Bloom + selection-aligned 1:1 inner emit | Exact `(Int64, Int64)`/`(Timestamp, Timestamp)` dense guard; `(len << 56) | raw` `<= 7B` key; all 6 `JoinKind`s | Beats DF default (`ArrayMap`) & hash modes; avoids `cand`+`gather` copy on 1:1 inner | Budgeted `seal`, Contract-P-safe emit, `Ledger` checked | `not-yet` |
| `KeptStore` + 8-bit radix `ExternalSort` + streaming compressed cloud spill | Separate multi-key `null_addrs` + reused `i64_order_word`/`f64_order_word` + stable tie order | Eliminates ~80M allocs/20M rows; cuts `gp2` spill IOPS 2x-5x | `256 KiB-1 MiB` `Ledger`-charged stream + `NeedSpill` seam | `not-yet` |
| `.sgax` v3 + `PlanArtifact` v2 (`SGPA`) + cloud hardening & `UnmapSafety` recycle | 64B LE header + page-aligned front blobs + `SEC_FLAG_*` skip; MAC verified before LZ4 decode; `ArtifactOrigin` | Zero worker `mmap` major faults, zero `posix_fallocate` thrash, O(1) disk-wire export | `retiring_files` -> `recyclable_files` strictly when `live_map_count == 0` | `not-yet` |
| `ExactF64` + `FastScan` SIMD + single/multi-key `L2^2` early-abort + `VectorIndexScan` | Exact `Cosine` `denom` (`< 1e-12`); `next_up()` guard for multi-key `L2^2`; `NaN`/`+Inf` bypass | Removes ~12 MiB/chunk copies; sub-linear filtered ANN with no `< k` collapse | Zero-copy `Buf<f32>`, `const DIM`, iterative `NeedAnn` | `not-yet` |
| Tier 2 `GpuExecutor` + `GpuCostModel` + direct PTX/SPIR-V/WGSL/MSL | Filter-gated `atomicMin` + in-order batch check; `(key, row)` ties; contraction-safe `TwoSum` or CPU rerank | Only dispatches when `T_xfer + T_gpu < (1-eps)*T_cpu` | `64K-1M` tiles, 2-stream DMA, CPU fallback | `not-yet` |
| `StatsCatalog` (TUM Algorithm L + HLL + `Every Row Counts` + `NumericMoments` + `T3` telemetry + HRW Rendezvous sync) | Uniform global `k/N` via skewed BTW 2023 merge; Chan parallel moments (`HAVING`/derived); HLL CRDT `max` | `< 0.01%` hot-path overhead; drives `GroupTable`/`JoinTable` sizing, Bloom bypass, `HAVING` selectivity, `NeedAnn` `r`, and Tier 2 | Lock-free `LocalReservoir` in `DriverScratch`, 4-16 KiB HLLs, `40B` moments, HRW PINC sync (`ALLOC_OPS == 0`) | `not-yet` |
| TB-scale & S3/any-storage contract (`LargeUtf8`/`Utf8View`, `O(1)` `256 KiB-16 MiB` spill extents, recursive salted hash, multi-pass merge, `PushdownSpec`/`NeedRowRanges`/`SkippedBatch`, `AggPhase`) | 64-bit row/large addressing; `SumInt`/`FloatAggOrder` exact across distributed `Partial`/`Final` nodes | Eliminates S3 HTTP GETs on pruned objects (`PushdownSpec` + late materialization); meets S3 `>= 5 MiB` Multipart part size | Linear $O(N \log_{256}(N/M))$ I/O across 10 TB-100 TB; zero storage/network crates in `sagax` | `not-yet` |

---

## 7. Blueprint: Next-Generation Query Engine Built on Top of SAGAX

Once Phases 1-7 land, the brand-new query + vector engine built on top of SAGAX reuses this exact zero-copy, cloud-hardened, 3-tier substrate:

1. **Zero-Copy Storage & Memory Fabric (`VectorBatch` / `DeviceBatch` / S3-Agnostic ABI):**
   - Storage engines (local NVMe `mmap`, `DFV\x01`, S3 Parquet/Iceberg/Lance/Vortex object stores, quantized billion-vector slabs, or GPU VRAM tables) lend columns via `CheckedBatch` (`Buf<T>`, `LentUtf8`/`LentBytes`, `LargeUtf8`/`Utf8View`, borrowed `Dictionary`/`RunEnd`, `Buf<f32|u16|i8|u64>`) or `ResumeInput::DeviceBatch` (`DeviceBuf`), responding to `PageRequest` (`OpaqueSplitCursor`, `PushdownSpec`, `NeedRowRanges` 2-phase late materialization, `SkippedBatch`) cleanly with zero storage dependencies inside `sagax`.
   - One unified host `Ledger` (bounded to cgroup `memory.max` with `soft_spill_budget <= 70-80%`) governs CPU `RunMemory`, `.sgax` `Copied`/`mlock` code, sequential compressed `256 KiB-16 MiB` spill extents (`SpillStore`), and GPU VRAM pools.
   - Multi-pass `ExternalSort` merges and recursive salted hash partitioning (`depth <= 4`) guarantee any 10 TB-100 TB query finishes within `Ledger` bounds.
   - Vector indices (CPU HNSW/DiskANN/RaBitQ or GPU cuVS/CAGRA) and remote S3 range-GET reranks sit behind `Step::NeedAnn` + `Step::NeedKeys`.

2. **Thread-Per-Core Morsel + Multi-Node Distributed Exchange + Async GPU Stream Execution:**
   - CPU worker threads pin one `Workspace` per core (`0` locks, `0` shared per-row writes, `0` allocations on warm hot paths) and scale horizontally across nodes via `AggPhase::{Partial, Final}` + `hash_partition_chunk` + `PlanNode::ExchangeInput` / `SinkMode::Partitioned` over the host's transport (Arrow Flight / QUIC / TCP / RDMA).
   - If a worker hits an uncached spill read or remote S3 range read (`NeedSpill` / async `NeedPage`), the host scheduler suspends the `QueryRun` (held state stays inside boxed `DriverScratch`, `0` heap leak) and runs another request on that core while `io_uring` / S3 completes I/O.
   - Super-batches passing `GpuCostModel` flow through 2-stream async DMA (`GpuExecutor`) with in-order error retirement, followed by parallel deterministic merges (`GroupTable` partial merge, `TopK` k-way heap merge, `SortMergeCursor` parallel merge).

3. **Hybrid Relational + Vector + `StatsCatalog` + Tier Cost Planner:**
   - Compiles SQL / GraphQL / vector-hybrid ASTs into canonical `PlanSpec` bytes with parameterized literals (`ParamValue` slots), using live `StatsCatalog` (HLL sketches + parallel online reservoirs + `Every Row Counts` multi-col group estimation + `NumericMoments` derived/`HAVING` estimation + Leis et al. join sampling + HRW Rendezvous cluster synopses) and `T3`-calibrated tuple latencies to emit `0x0004 PROFILE_HINTS` inside `.sgax` v3 / `PlanArtifact` v2 (`SGPA`) bundles.
   - Routes dynamically per pipeline among:
     - **Page Zone-Map Pruning (`PageStats`)** before touching data or indices.
     - **ANN Index Path:** `PlanNode::VectorIndexScan` (`NeedAnn` with `BitsRef` pre-filter or iterative cursor + reservoir-driven oversample `r` + `ExactF64` rerank).
     - **Fused CPU Path:** `Filter -> VectorFilterTopK` (Tier 1 Cranelift + Tier 0 `AVX-512`/`AVX2+FMA`/`NEON` + Mula SIMD `LIKE` + cost-weighted predicate ordering + `L2^2` early-abort).
     - **Tier 2 GPU Path:** Fused super-batch `VectorTopK` / `RadixSort` / `HashJoin` / `HashAgg` when `T3`-calibrated `GpuCostModel` proves net speedup over Tier 0/1.

4. **End-to-End 100% Correctness & Verification Stack:**
   - **4-way differential oracle:** Every operator/tier (`ReferenceEvaluator == Tier 0 == Tier 1 == Tier 2`) verified via `proptest` / `pbt` across edge values (`NULL`, `NaN`, `-0.0`, `i64::MIN / -1`, div0, empty/1-row/1024-row/super-batch boundaries, multi-key ties).
   - **Formal proofs (`proofs/lean/` & `proofs/tla/`):**
     - Lean 4 (zero `sorry`): `DenseGroupPromote.lean`, `SumAvgCse.lean` (`Float64`-only), `RadixSortOrder.lean` (including multi-key `null_addrs`), `L2SqTopK.lean` (single-key exact + multi-key `next_up()` pruning), `MulaSimdStrstr.lean` (tail-clamped equivalence), `SgaxV3Codec.lean` (Unified Tagged Section Table round-trip, `CRITICAL=0` forward skip, `EXEC_BLOB=1` selective drop, MAC-before-decompress, `RemotePeer` strip), `ReservoirMerge.lean` (Winter et al. BTW 2023 uniform `k/N` inclusion probability across unequal partition weights), `HllMonotone.lean` (register-wise CRDT `max` commutativity/associativity), `ChanMoments.lean` (`NumericMoments` Chan merge associativity & variance non-negativity).
     - TLA+ (green + red configs): `PipelineDriver.tla` (`Step::NeedAnn`, `Step::NeedRowRanges`, `Step::NeedSpill`, Tier 0/1/2 step-boundary switch), `CacheDiskLifecycle.tla` (`retiring_files` -> `recyclable_files` strictly on `live_map_count == 0` preserving `UnmapSafety` + coalesced group-commit + lazy v1/v2 reclaim), `PincDissemination.tla` (`PlanArtifact` v2 `SGPA` transfer, `plan_key_hash` dedup, MAC verification, HRW Rendezvous synopsis merge convergence), `SpillProtocol.tla` (bounded compressed streaming extents, multi-pass `ExternalSort` merge, recursive salted partitioning `depth <= 4` + `DistinctPairSpiller`).
   - **Memory, cloud-stall, TB-spill, crash, cardinality, zero-alloc, and regression gates:** `just miri` over `Buf<f32>`, `LentUtf8`/`LentBytes`, `LargeUtf8`/`Utf8View`, borrowed `Dictionary`/`RunEnd`, `GroupTable`, `JoinTable`, `ExternalSort`, `LocalReservoir`/`HllSketch`, and `SgaxV3`/`PlanArtifactV2` codecs; `LD_PRELOAD` `power_cut.c` crash tests on `.sgax` v3 & in-place-recycled segments; fault-injected `200 ms` `gp2`/S3 `fsync`/spill/GET stall tests proving zero worker latency spikes; tiny-`Ledger` multi-level recursive spill & multi-pass merge stress tests simulating TB-to-RAM ratios; cardinality q-error bounds tests (correlated `GROUP BY` + ClickBench + join sampling); **`#[global_allocator]` `ALLOC_OPS == 0` tests extending `tests/tests/zero_alloc_*.rs` across `LentUtf8`/`LargeUtf8`/`Utf8View`, `DirMode::Dense`, `InlineSlot`, `BoundedTopK::admit`, `ExternalSort`, `Settle`, `LocalReservoir`/`HllSketch`, `NeedRowRanges`/`NeedAnn`/`NeedSpill`, and `GpuExecutor::dispatch`**; and interleaved dual-build `benches/datafusion` + ClickBench 43-query gates (`just gate`).

---

## 8. Status Table and Operator Decisions

| Phase | Scope | Status |
|---|---|---|
| Phase 0 | Grounded research & design package on `vclq/research` | **Ready for Review** |
| Phase 1 | Zero-copy `Buf<f32>`, `LentUtf8`/`LentBytes`, `LargeUtf8`/`Utf8View`, `Copy`-safe `Dictionary`/`RunEnd`/`PageStats`/`all_valid`, quantized vectors, `DeviceBuf`, dual tiles, 64-bit `scan_rows_seen`/`larges`, `PageRequest` (`OpaqueSplitCursor`/`PushdownSpec`/`NeedRowRanges`/`SkippedBatch`), `StatsCatalog` + `LocalReservoir`/`HllSketch` + `RunStats` | Not started |
| Phase 2 | In-place lent string SIMD (`cmp_offsets_param`, `<> ''` offset check), Mula two-byte SIMD `contains`, dict filtering | Not started |
| Phase 3 | `DirMode::Dense`, 16B `InlineSlot`, `MAX_AGGS > 63` (Q29), `DistinctPairSpiller`, recursive salted `SpillTable`, `AggPhase::{Partial, Final}`, `hash_partition_chunk`, `Float64` `Sum`/`Avg` CSE, prefix `TopK`, HLL+sample `Every Row Counts` pre-sizing | Not started |
| Phase 4 | Budgeted `DirMode::Dense` (`Int64`/`Timestamp`) + Bloom + dynamic Bloom bypass (`< 0.15`) + dynamic join->scan pushdown + recursive salted join spill + 16B `InlineJoinSlot` + selection-aligned 1:1 inner emit | Not started |
| Phase 5 | `KeptStore`-backed `ExternalSort`, multi-key `null_addrs`, reused order words, 8-bit radix sort, `O(1)` `256 KiB-16 MiB` compressed spill extents, bounded multi-pass merge + `NeedSpill` | Not started |
| Phase 6 | Vector fixes, `ExactF64`/`FastScan` SIMD, single/multi-key `L2^2` early-abort, `VectorFilterTopK`, `.sgax` v3 + `PlanArtifact` v2 (`SGPA`) + HRW Rendezvous sync + in-place recycle + `gate.rs`, `VectorIndexScan` | Not started |
| Phase 7 | Tier 2 GPU (`GpuExecutor`, `GpuHardwareProfile`, `T3`-calibrated `GpuCostModel`, `StageTable` `gpu_slot`, Tier 2A/2B, 2-stream DMA) | Not started |

### Decisions Needed Before Committing/Pushing `vclq/research` or Implementing

1. **Commit & push `vclq/research`:** Approve committing the research folder and this plan on `vclq/research` and pushing `origin/vclq/research` (leaving `master` untouched).
2. **Implementation sequence:** Start with **Phases 1 -> 5** (beat DataFusion + ClickBench + `gp2` spill hardening first) or pull **Phase 1 + Phase 6 vector fixes** forward alongside Phase 2?
3. **Dense-key `GroupTable` threshold & CPU `Distance` default:** Confirm optimistic `span <= 65_536` with auto-promotion, and `ExactF64` (4-way `f64` FMA) as CPU default (`FastScan` for quantized/rerank stage 1).
4. **First GPU backend for Phase 7 Tier 2B direct emitter:** Confirm priority order among **CUDA PTX**, **Vulkan SPIR-V**, **WebGPU WGSL**, and **Metal MSL** (after Tier 2A host-precompiled `GpuExecutor` plug).
