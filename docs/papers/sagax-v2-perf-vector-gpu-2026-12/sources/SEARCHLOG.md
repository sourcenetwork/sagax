# SEARCHLOG: SAGAX Performance, Vector Search, Compilation, and GPU Execution

Date: 2026-12-09. Branch: `vclq/research` (from `master` at `18b3278`).

## Search Angles and Saturation

1. **Codebase and benchmark audit (local `master` via `vertexia-code` and file reads)**
   - Inspected `benches/datafusion/src/` (`data.rs`, `df_side.rs`, `harness.rs`, `sagax_side/plans.rs`, `sagax_side/mod.rs`), `docs/decs/performance-conformance_DECS.md`, `docs/plans/performance-conformance.md`, `docs/plans/perf/8-native-tier.md`, and core hot paths across `sagax-core`, `sagax-data`, `sagax-simd`, `sagax-vm`, `sagax-jit`, and `sagax-cache`.
   - Stopped once every `benches/datafusion` query (`filter`, `groupby`, `join`, `sort`, `topk`, `req_*`), the `FixedVector` / `Distance` pipeline, the native `gate.rs` tables, and the input/output contracts had verified `file:line` root causes.

2. **Beating Apache DataFusion on columnar relational operators**
   - Searched DataFusion internals (`GroupValuesPrimitive`, `AggregateStream`, `HashJoinExec`, `perfect_hash_join` / `ArrayMap`, `DynamicFilterPhysicalExpr`, `SortExec`, `StringViewArray` vs `StringArray`) and DuckDB/CedarDB/Umbra techniques.
   - Reused verified primary literature already in `docs/papers/query-compilation-2026-12/sources/`: `birler-2024-unchained-hash-tables.md` (DaMoN 2024), `kuiper-2023-rows-made-for-sorting.md` (ICDE 2023), `kuiper-2024-external-hash-aggregation.md` (ICDE 2024), `hao-2024-stringview-datafusion.md`.
   - Added DataFusion documentation/issue/design findings on `perfect_hash_join` (`ArrayMap`, `small_build_threshold=1024`, `min_key_density=0.15`), `GroupValuesPrimitive` contiguous state arrays, `DynamicFilterPhysicalExpr`, and DuckDB `RadixPartitionedHashTable` / `PerfectAggregateHashTable`.
   - Stopped after two query waves returned consistent architecture and threshold details with no conflicting claims.

3. **Zero-copy vector distance, quantization, early-exit TopK, and filtered ANN**
   - Searched `SimSIMD`, `USearch`, `RaBitQ` (SIGMOD 2024 & 2025), `ADSampling` (SIGMOD 2023), `ACORN` (SIGMOD 2024), `Filtered-DiskANN`, `Qdrant`, `Milvus`, `pgvector`.
   - Saturated on `f32`/`f16`/`i8`/binary SIMD kernels, logarithmic dimension early-abort (`ADSampling`), bounded binary quantization (`RaBitQ`), and integrated/iterative graph traversal vs pre/post-filtering (`ACORN`, Qdrant/pgvector).

4. **Compilation mechanics: Cranelift + precompiled SIMD vs MLIR/LLVM/TPDE**
   - Reused `ladner-2026-mlir-tpde.md` (ADMS @ VLDB 2026), `engelke-2024-compile-time-analysis.md` (CGO 2024), `schwarz-2025-tpde.md` (2025), `govindaraju-2026-fastcompose.md` (VLDB 2026) from `docs/papers/query-compilation-2026-12/sources/`.
   - Verified MLIR+LLVM compile latency (`50-150 ms` per query vs sub-millisecond Cranelift/TPDE) and dependency footprint against SAGAX's zero-external-toolchain rule.

5. **Zero-dependency GPU query, hardware precision, and determinism economics**
   - Searched `Crystal` (Shanbhag, Madden, Yu, SIGMOD 2020), `Sirius` (UW-Madison / NVIDIA GPU SQL engine over DuckDB/Substrait), `NVIDIA cuVS / CAGRA`, Khronos `SPIR-V` binary specification, W3C WGSL and Apple MSL `f64`/`i64` limits, NVIDIA Hopper vs Ada Lovelace FP64:FP32 ratios and PCIe Gen4/Gen5 vs HBM3 bandwidths, and GPU deterministic floating-point reduction (Dekker `TwoSum`, fixed-grid reduction, associative `atomicMin`).
   - Saturated on device-resident vs unified-memory vs PCIe compensation regimes, hardware `f64` constraints, deterministic error/tie/reduction rules, and precompiled + direct zero-dep emission.

6. **Cloud `gp2` disk stalls and ClickBench 43-query bottlenecks**
   - Searched AWS EBS `gp2` volume specifications (3 IOPS/GiB baseline, 3,000 burst IOPS, 256 KiB I/O accounting unit, 128-250 MiB/s caps, burst balance exhaustion), Linux `mmap`/cgroup v2 OOM behavior, ClickBench 100M-row 105-column `hits` queries (Q0-Q42), and Wojciech Mula's two-byte SIMD `strstr` algorithm + lightweight spill block compression.
   - Cross-checked against `sagax-cache/src/store.rs`, `sgax_file.rs`, `sagax-vm/src/gate.rs`, `blocking/sort.rs`, `group_table/pairs.rs`, and `sagax-simd/src/text.rs`.
   - Saturated with every bottleneck and cloud stall vector traced to exact `file:line` sites.

7. **TUM Online Statistics, Cardinality Estimation, Reservoir Sampling, and Rendezvous Synopsis Sync**
   - Searched TUM Chair for Database Systems (Thomas Neumann, Viktor Leis, Altan Birler, Michael Freitag, Christian Winter, Maximilian Rieger) papers and audited `crates/sagax-core/src/plugs/runtime.rs:609-666` (`OpCounters`, `RunStats`) and `crates/sagax-vm/src/interpreter/mod.rs:255-310`.
   - Retrieved verified details from *Concurrent Online Sampling for All, for Free* (DaMoN 2020), *Communication-Optimal Parallel Reservoir Sampling* (BTW 2023), *Every Row Counts: Combining Sketches and Sampling for Accurate Group-By Result Estimates* (CIDR 2019), *Cardinality Estimation Done Right: Index-Based Join Sampling* (CIDR 2017), and *T3: Accurate and Fast Performance Prediction With Compiled Decision Trees* (SIGMOD 2025), alongside HRW/Rendezvous hashing for decentralized cluster synopsis routing.
   - Saturated on how Vitter Algorithm L thread-local reservoirs + weighted/hypergeometric merging, HLL sketches piggybacked on `hash_key_columns`, tuple-centric `T3` routing, dynamic Bloom bypass, and `RunStats` telemetry integrate with zero lock contention.
