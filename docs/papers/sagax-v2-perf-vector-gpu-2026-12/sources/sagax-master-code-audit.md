# SAGAX `master` Code and Benchmark Audit (`18b3278`)

Verified against `master` at commit `18b3278` on 2026-12-09.

## 1. Latest Verified DataFusion Comparison (20M rows, 1 thread)

From `docs/decs/performance-conformance_DECS.md:140` (interpreter against Apache DataFusion):

| Query | SAGAX (1T) | DataFusion (1T) | Status |
|---|---:|---:|---|
| `topk` (LIMIT 25) | `0.020 - 0.023 s` | `0.026 - 0.030 s` | SAGAX faster |
| `req_one` (1 row) | `1.44 - 1.60 us` | `4.53 - 4.85 us` | SAGAX faster |
| `req_topk` (10k rows, LIMIT 25) | `47.0 - 50.1 us` | `104 - 109 us` | SAGAX faster |
| `filter` | `0.193 - 0.219 s` | `0.137 - 0.165 s` | 1.3x slower |
| `req_point` (10k rows, string `=`) | `60.0 - 60.7 us` | `28.9 - 29.2 us` | 2.1x slower |
| `req_filter` (10k rows, 3 preds) | `75.9 - 77.6 us` | `54.6 - 54.9 us` | 1.4x slower |
| `groupby` | `1.267 - 1.411 s` | `0.161 - 0.175 s` | 7.6x slower |
| `join` (vs DF default / DF hash) | `5.204 - 5.477 s` | `0.342 - 0.346 s` / `0.857 - 0.905 s` | 6.1x / 15.4x slower |
| `sort` | `24.8 - 25.9 s` | `4.66 - 4.67 s` | 5.4x slower |

Workload definitions in `benches/datafusion/src/sagax_side/plans.rs:63-161` and `benches/datafusion/src/data.rs:51-240`:
- `orders`: `id: Utf8 (12B "ord-xxxxxxxx")`, `cust_id: Int64`, `dept: Int64 (0..1000)`, `amount: Float64`, `sort_key: Float64`, `country: Utf8 (2B)`.
- `customers`: `cust_id: Int64 (0..N/100 dense)`, `tier: Int64`.
- `filter` / `req_filter`: `dept >= p0 AND amount >= p1 AND country = p2`.
- `groupby` (1T): `SELECT dept, COUNT(*), SUM(amount), AVG(amount) FROM orders GROUP BY dept`.
- `join`: `customers JOIN orders ON customers.cust_id = orders.cust_id` (inner join, 1:N, no residual `ON` filter).
- `sort`: `ORDER BY sort_key DESC` on `orders` projected columns.

## 2. Verified Hot-Path Bottlenecks in `master`

### A. Filter & Lent String Path
- `crates/sagax-vm/src/driver/decode.rs:419-434` (`DriverCore::bind_staged_pred`) calls `batch.bind_range(&s.pred_fids, start, end, &mut s.batch_pred_chunk)`.
- `crates/sagax-data/src/input.rs:486-545` (`bind_column`) materializes `Vec<StringView>` for every predicate string column (`country`, `id`) per 1,024-row chunk and runs `window_is_clean` per chunk even when the batch is a `CheckedBatch`.
- Even for `country = $2`, every row builds a 16-byte `StringView` before `cmp_view` runs, instead of filtering directly on `(offsets: &[i32], data: &[u8])` after numeric predicates reduce the selection.

### B. GroupBy Path
- `crates/sagax-vm/src/group_table/mod.rs:62, 264-296, 670-719`: `GroupTable::lookup` probes `dir.find(h, &mut |bits| ...)` row-by-row through a closure calling `eq_store` (`crates/sagax-vm/src/group_table/keys.rs:60-83`) -> `KeptStore::cell` (`crates/sagax-data/src/kept/store.rs:352-408`), paying bounds checks, page resolution, and enum dispatch on every collision check.
- `crates/sagax-vm/src/group_table/mod.rs:62`: `GROUPS_PER_PAGE = 256` forces even a 1,000-group table (`benches/datafusion` `groupby`) across 4 separate `KeptStore` pages, triggering `plan_runs` sorting and 4x `drive` aggregate passes per 1,024-row chunk.
- `crates/sagax-vm/src/group_table/dir.rs:27-30`: `Slot { hash: u64, addr: u64 }` (16B) never stores inline key bits, forcing an `eq_store` -> `KeptStore::cell` cache miss on every hash match, and `GroupTable` has no dense-key direct-array fast path for bounded integer keys (e.g., `dept` in `0..1000`).
- `crates/sagax-vm/src/group_table/spill.rs:1-37`: `SpillTable` ALREADY implements a 256-way hash-partitioned spilling aggregator (`G0` + `MAX_PARTS = 256` + `RowStream` + arrival-order `settle.rs` + k-way `Merge`), so ClickBench high-cardinality `GROUP BY` builds on this existing machinery rather than reinventing it.
- `crates/sagax-vm/src/group_table/spill.rs:35`: `pub(super) const MAX_AGGS: usize = 63` reserves 1 bit per aggregate in a 64-bit `fmask` alongside the `APPLIED` bit and hard-errors on `aggs.len() > 63`, which breaks ClickBench Q29 (`90` `SUM(...)` aggregates in one `SELECT`).
- `crates/sagax-vm/src/group_table/settle.rs:188, 196, 199`: issues 3 `.to_vec()` heap allocations per spilled page during `settle::pass` (`rows`, `rest`, `hits`).
- `crates/sagax-simd/src/agg.rs:183-355`: executes scalar grouped loops with bounds checks per row; `Sum(amount)` and `Avg(amount)` compute the sum twice in two separate passes over separate state regions.

### C. HashJoin Path
- `crates/sagax-vm/src/blocking/join_table/probe.rs:219-240` (`JoinTable::find`) takes multiple unprefetched dependent memory accesses per probe row: `dir.tags[s]` -> `dir.entries[s]` -> `first_row` -> `stored_hash(&self.store, ...)` -> `probe_key_eq` -> `KeptStore::cell`.
- No dense integer direct-array optimization (unlike DataFusion's `perfect_hash_join` / `ArrayMap` on `customers.cust_id` in `0..N/100`).
- No build-side min/max or blocked Bloom filter pushed to the probe scan.
- `crates/sagax-vm/src/blocking/join_table/probe.rs:317-351` (`JoinTable::build_candidates`) copies all `left_cols` into `self.cand` via `append_selected` even when `on_filter` is `None`.

### D. Sort & TopK Paths
- `crates/sagax-vm/src/blocking/sort.rs:83-108` (`ExternalSort::push_full`) still stores `Vec<ScalarValue>`, `sort_key: Vec<u8>`, and `tie_key: Vec<u8>` per row (heap allocations per row, comparison-based sorting; `KeptStore`-backed radix sort from spec 2 steps 5-11 was deferred in `docs/decs/performance-conformance_DECS.md:141`).
- `crates/sagax-vm/src/driver/topk_rank.rs:103-113` (`Ranked::admit`) allocates `Vec<ScalarValue>` and `self.key_buf.clone()` on every admitted row while warming or tightening the `TopK` heap.

### E. Native JIT Gate
- `crates/sagax-cache/src/gate.rs:47-58` sets `X86_64_AVX512`, `X86_64_AVX2`, `X86_64_SSE2`, `SCALAR`, and `AARCH64_NEON` all to `UNMEASURED` (`&[]`).
- `crates/sagax-simd/src/gate.rs:76` sets `ENTRIES = &[]`.
- `crates/sagax-cache/src/gate.rs:417-446` (`select_native`) leaves `LayoutWalk`, `FilterLoop`, and `KeyLoop` disabled by default while still shipping legacy unmeasured `MultiFilter` and `LayoutDecode`.
- `crates/sagax-jit/src/compiler/mod.rs:155` calls `cranelift_native::builder_with_options(false)` for baseline-ISA PIC portability (no AVX2/AVX-512/FMA emitted by Cranelift).

### F. Vector Query, Vector Index, and GPU Gaps
- `crates/sagax-vm/src/interpreter/eval.rs:281-284` places `RegInst::Distance` inside `vector_sources`, forcing `eval_core` (`eval.rs:338-350`) to call `broadcast_into` (`crates/sagax-vm/src/interpreter/helpers.rs:610-622`), duplicating a scalar `Param` query vector `row_count` (up to 1,024) times per chunk.
- `crates/sagax-data/src/vector.rs:38-43` stores `ColumnData::FixedVector { dim, data: Vec<f32> }` instead of `Buf<f32>`, causing `ColumnBatch::bind_range` (`crates/sagax-data/src/input.rs:551-573`) to `extend_from_slice` every chunk and preventing `is_flat()` (`vector.rs:264-275`).
- `crates/sagax-simd/src/x86/avx2.rs:511-623`, `avx512.rs:518-600`, `aarch64.rs:294-315` widen `f32 -> f64` in the inner loop without FMA (`SimdTable::detect` in `crates/sagax-simd/src/lib.rs:175-220` does not detect `fma`), use a single accumulator in AVX-512, and recompute query norm `||b||` on every row of `cosine_f32`.
- `crates/sagax-vm/src/interpreter/eval_ext.rs:410-467` loops per row calling `(simd.*_f32)` and `out.push_scalar(&ScalarValue::Float64(dist), scratch_arena)?`.
- `crates/sagax-simd/src/scalar.rs:486-524` (`dot_f32`, `euclidean_f32`, `cosine_f32`): accumulate in `f64`, with `cosine_f32` specifically checking `let denom = na.sqrt() * nb.sqrt(); if denom == 0.0 { 1.0 } else { 1.0 - (dot / denom) }`, and `crates/sagax-simd/tests/simd_tests.rs:87-89` tests SIMD tiers against scalar within `1e-6`. Using 4-way `f64` FMA on AVX2/AVX-512 saturates DRAM bandwidth with zero overflow/precision loss while pure `f32` FMA wins in L1/L2 and on GPUs.
- `crates/sagax-core/src/plugs/sort_key.rs:378-454`: `i64_order_word`, `f64_order_word`, and `KeyRanker` ALREADY exist and order `Float64` with `-0.0 == +0.0` and `NaN > +Inf`.
- `crates/sagax-simd/src/agg.rs:30-64`: `SumInt` stores `{ lo: u64, hi: u64, count: u64 }` (exact `i128` checked sum) whereas `SumF64` stores `{ sum: f64, count: u64 }` ("Total in row order"). Therefore `Sum` + `Avg` CSE is bit-identical only on `Float64` inputs with identical expression and filter (for `Int64` above `2^53`, `Avg` sums in `f64` while `Sum` sums in exact `i128`).
- `crates/sagax-vm/src/group_table/mod.rs:830-867`: `GroupTable::finalize_next` walks `store` pages in order to preserve arrival order.
- `crates/sagax-vm/src/blocking/join_table/seal.rs:116-191`: `JoinTable::seal` is strictly budgeted across `Step::Zero`, `Pass1`, `ZeroDups`, `Layout`, `Pass3`.
- `crates/sagax-vm/src/state.rs:132-405`: `StageTable` already implements generation-checked, zero-alloc step-boundary tier switching keyed by `(op_index, form)` with per-operator `min_rows` and `width`.
- `crates/sagax-core/src/lib.rs:35-38`: `CODEGEN_EPOCH = 9`, `SGAX_FORMAT_VERSION = 2`.
- `crates/sagax-data/src/native.rs:24-38` (`KernelClass`) and `crates/sagax-jit/src/compiler/mod.rs:64-75` (`StageShape`) have no kernel class for `Distance` or `TopK(Distance)`.
- `crates/sagax-core/src/plugs/mod.rs:59-70` (`IndexSchema`) and `crates/sagax-plan/src/ir.rs:338-369` (`IndexScan`) model ordered range indices only; `HostSource` yields `Vec<Vec<ScalarValue>>` with no ANN contract or filter bitmap pushdown.
- `crates/sagax-data/src/lib.rs:33` fixes `DEFAULT_CHUNK_CAP = 1024`, and `crates/sagax-data/src/input.rs:49-127` (`ColumnBufferRef<'a>`) derives `Copy` and uses borrowed `&'a ColumnBufferRef<'a>` for `List::child` (no `Box` allocation) while accepting only host CPU slices (no GPU `DeviceBuf` handle).

### G. Cloud `gp2` Stall and ClickBench Bottlenecks Verified on `master`
- `crates/sagax-cache/src/store.rs:383-403, 448-612`: `SegmentStore::write_batch` calls `sync_file` on every touched segment per batch; `write_raw_into_active` performs two non-contiguous `write_at` calls (`code_offset` forward, `rec_offset` backward) and opens the file again in `map_or_copy_code`; `LoadMode::FromFile` with `lock_memory = false` risks major page faults onto throttled `gp2` when scans/spills evict clean page-cache pages.
- `crates/sagax-cache/src/sgax_file.rs:498-564`: `OsFileOps::create_preallocated` calls `f.sync_all()` + `dir.sync_all()` and falls back to 64 KiB zero-fill writes when `posix_fallocate` returns `EOPNOTSUPP`/`EINVAL`.
- `crates/sagax-vm/src/gate.rs:75-81`: `finish` computes raw `read_cycles().saturating_sub(t)` with no outlier clamp or trimmed window against cloud VM CPU steal / hypervisor preemptions.
- `crates/sagax-vm/src/blocking/sort.rs:143-160`: `ExternalSort::spill_current_run` allocates an unbounded, `Ledger`-uncharged `Vec::new()` for the entire run before calling `self.spill.write_spill(handle, &buf)?`, creating cgroup v2 OOM risk under cloud container limits.
- `crates/sagax-core/src/plugs/runtime.rs:212-238`: `SpillStore` is strictly synchronous and uncompressed (`SPILL_BLOCK_SHIFT = 8` -> `SPILL_BLOCK_LEN = 256` bytes per `MemorySpillStore` block; `SPILL_READ_CHUNK = 256 * 1024` in `sort.rs:14`).
- `crates/sagax-vm/src/group_table/pairs.rs:38-134`, `crates/sagax-vm/src/group_table/settle.rs:12-15`, and `docs/decs/performance-conformance_DECS.md:138`: `SpillTable` partitions only on `group_key` hash (sending all ungrouped Q3-Q5 rows to `G0` and all rows of one group to one partition), forcing a group's entire `CountDistinct` `pair` table to fit inside memory at once (`out_of_budget()` above ~4 MiB), breaking ClickBench Q3-Q5 (`COUNT(DISTINCT UserID)` ~17M distinct) and Q8-Q9, Q11, Q13, Q28.
- `crates/sagax-vm/src/group_table/spill.rs:35`: `MAX_AGGS = 63` breaks ClickBench Q29 (`90` `SUM(...)` aggregates in one query).
- `crates/sagax-simd/src/text.rs:99-113`: `contains` (used by `LIKE '%...%'`) is a scalar 1-byte `h[i..].iter().position(|&b| b == first)` loop over `StringView`s, creating a major bottleneck on ClickBench Q20-Q27.

### H. Production Format Rigidities and Clean-Break Target Audit
- `crates/sagax-cache/src/sgax_file.rs:8-64`:
  - Existing 64-byte `SegmentHeader` layout: `[0..4] magic "SGAX"`, `[4..8] format_version: u32`, `[8] endianness: u8`, `[9..12] pad`, `[12..20] segment_id: u64`, `[20..24] page_size: u32`, `[24..32] segment_size: u64`, `[32..64] header_digest: [u8; 32]`.
  - File grows dual-directionally: pages `1..code_cursor` hold `page_size`-aligned machine code (required for OS `mmap(PROT_READ | PROT_EXEC)` in `LoadMode::FromFile`); back region holds `SegmentRecord`s (`RECORD_MAGIC = "SGRC"`) with 36-byte trailers (`[body_len: u32 LE][record_digest: 32B]`).
  - `SGAX_FORMAT_VERSION = 2` is structurally rigid for multi-target CPU+GPU execution: each `SegmentRecord` stores at most one `SegmentNativeRef` (`code_offset`/`code_len`/`code_digest`), cannot store multi-arch CPU + multi-backend GPU blobs side-by-side, and rejects trailing bytes (`pos != body.len()`, lines 339-343).
- `crates/sagax-cache/src/store.rs:681-768`: `SegmentStore::evict_oldest_segment` holds live `mmap` `Arc<CodeMapping>`s in `LoadMode::FromFile` (`retiring_reservations`), unlinks evicted segments via `remove_file`, and recreates them via `OsFileOps::create_preallocated` (`posix_fallocate` + double `sync_all`). In-place segment recycling MUST wait until `live_map_count == 0` (after `kovan` epoch `munmap`) before overwriting a file, or else live worker executable `mmap` pages would be corrupted.
- `crates/sagax-cache/src/dissemination.rs:17-64, 151-212`: `PLAN_ARTIFACT_MAGIC = *b"SGPA"` (`PLAN_ARTIFACT_VERSION = 1`), trust provenance enum `ArtifactOrigin::{LocalNode, TrustedSelf, RemotePeer}` (D12). `PlanArtifact::decode` rejects `version != 1` and trailing bytes (`pos != body.len()`), has no fast `plan_key_hash` prefix, no optional compression, and no multi-target CPU/GPU code blobs or profile hints.
- `crates/sagax-core/src/lib.rs:32`: `BYTECODE_VERSION = 2`, `CODEGEN_EPOCH = 9`, and `sagax-plan` canonical encodings lack extensible section framing. Making one clean break to `.sgax` v3 (`format_version = 3, min_reader_version = 3`) + `PlanArtifact` v2 (`PLAN_ARTIFACT_MAGIC = "SGPA"`, `artifact_version = 2, min_reader_version = 2`) + `Bytecode` v3 with a shared Unified Tagged Section Table (plus `SEC_FLAG_EXTERNAL_PAGE_REF` so `.sgax` keeps front `page_size`-aligned blobs for `mmap`) achieves disk-wire isomorphism and permanent backward/forward compatibility with zero hot-path overhead.

### I. Terabyte-Scale, 32-Bit Limit, and S3 / Any-Storage Audit (`master`)
- `crates/sagax-data/src/input.rs:80-127`: `ColumnBufferRef` supports only 32-bit Arrow offsets (`Utf8`/`Binary`/`List`: `offsets: &'a [i32]`), lacking zero-copy `LargeUtf8`/`LargeBinary`/`LargeList` (`&'a [i64]`) and Arrow `Utf8View`/`BinaryView` (`16B` views + variadic buffers) commonly emitted by S3 Parquet/Iceberg readers.
- `crates/sagax-vm/src/driver/mod.rs:140`: `scan_rows_seen: usize` (32-bit overflow hazard at >4.29B rows on 32-bit/`wasm32` targets; must widen to `u64`).
- `crates/sagax-data/src/kept/store.rs:48-70`: `KeptStore` tracks `larges: (u32, u32)` per `PageEntry` (overflows at 4.29B large values) and keeps `pages: ChargedVec<PageEntry>` in RAM permanently (`~24-32B/page`, consuming gigabytes of metadata on a 10 TB spill of 64 KiB pages).
- `crates/sagax-vm/src/group_table/spill.rs:37`, `crates/sagax-vm/src/blocking/join_table/spill.rs:34, 54`, & `crates/sagax-vm/src/blocking/sort.rs`: Single-level `MAX_PARTS = 256` without recursive salted re-partitioning causes quadratic multi-pass re-scans when one partition (`10 TB / 256 = 40 GiB`) exceeds RAM; `SortMergeCursor` lacks bounded multi-pass fan-in merging when thousands of spilled runs exceed RAM read buffers.
- `crates/sagax-vm/src/driver/types.rs:176-191`: `PageRequest` carries only `(projection, range, cursor: u64)` with no storage-agnostic `OpaqueSplitCursor`, no static/dynamic `PushdownSpec` (live `JoinTable` min/max + Bloom, `TopKGate` threshold), no 2-phase `pred_projection`/`out_projection` late materialization (`Step::NeedRowRanges`), and no `ResumeInput::SkippedBatch` for S3 Parquet/Iceberg footer pruning.
- `crates/sagax-core/src/plugs/runtime.rs:212-238`: `SpillStore` lacks configurable multi-MiB (`4-16 MiB`) sequential extent sizing needed to avoid per-page spill handles and satisfy S3 Multipart Upload's `5 MiB` minimum part size.
