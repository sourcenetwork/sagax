# Phase 1: scan and filter path in place

Read at commit 20b4791 (branch vclq/readiness), 2026-12-03. Parent: [../performance-conformance.md](../performance-conformance.md). Evidence: [../performance-conformance-audit.md](../performance-conformance-audit.md). Nothing was built or run for this spec.

## Plan text restored

- 2.3 columns: "sagax reads a lent buffer in place. For a variable-length column it builds one view per value over the lent bytes; no value byte is copied."
- 2.3 copy table: "A column the host lends | None for values and validity"; "Argument values | None: borrowed from the host for the length of the run"; "What is not in this table is not copied."
- 2.3 rows: "valid until the host releases the page"; "Bytes behind a pointer are never copied while the page is alive."
- 2.3 both forms: "Scan bounds are built by the host's key builders from the parameters, once per scan."
- 2.4: "the pipeline then stops at that row and returns yield, and the host flushes its sink before it calls again"; "bounded by one page and by a work budget in rows".
- 2.9: "What a worker writes to shared memory, in full: per query, the record's reference count ... and its use counters ... Per page and per row it writes nothing shared."; "Run | One per query, not `Send`"; no thread, lock, clock or wait.
- 2.12 one-row requests: "No allocation is allowed there; buffers come from the `Workspace`." Vectors: "A page is worked through in chunks of at most 1,024 rows".
- 2.5: interpreter on every target; "Both tiers are the same function over the same state".

## Today

Paths are under `crates/`. Costs are read from code, not measured.

1. Lent batch copied. `ColumnBatch::load_chunk_range` and `load_column_slice` (sagax-data/src/input.rs:134-182, 283-582) copy fixed width with `extend_from_slice` (326-385) and replace validity with `slice_validity` (584-600), a per-bit loop that allocates words on the first null. Outputs: `load_selected_range` (188-235) gathers survivors, then `scatter_dense_col_into` (sagax-vm/src/driver/decode.rs:730-813) copies them again into full width. Bool is unpacked to one byte per row. UTF-8 is validated per value per chunk (input.rs:435). `borrow_i64_slice` / `borrow_f64_slice` (237-280) have no callers.
2. Per-chunk allocation. `process_staged_batch` (decode.rs:287-410) and the row path (decode.rs:104-105) `mem::take` `scratch.chunk`; Project swaps roles with `proj_chunk` (stages.rs:65-137) so both `reset_for_schema` calls (decode.rs:340, stages.rs:72-74) reallocate every column when the Project schema differs. `batch_pred_chunk.columns.drain(..)` (decode.rs:483-490) empties the pool each chunk. Compaction builds `DataChunk::with_schema` (stages.rs:53-63). `scatter_slice` resizes a fresh bitmap (decode.rs:713-717, allocating at bitmap.rs:66). LookupJoin, HashJoinProbe, Unnest and HostStep drop the chunk. `pipe_sink.clone()` per chunk (stages.rs:399, 415) allocates for Sort and TopK keys. `schema_buf` is rebuilt with `DataType::clone` per chunk (stages.rs:55-58, 68-71). Not in the audit: `Arc::clone(&self.program)` at stages.rs:26 (per chunk), decode.rs:47, 295 (per input) and mod.rs:552 (per loop) writes the refcount of the program every worker shares.
3. Interpreter per chunk. `eval_expr_view_with_tables` allocates every register (eval.rs:103-107); `LoadCol` deep-clones (113-118); `LoadParam` broadcasts row by row (119-127); `bin_bmp = Vec::new()` per Binary (156, 174); `eval_expr_chunk_in_arena` builds `PreparedParamTables::default()` and a fresh `active_buf` per call (eval.rs:49-50), and Project calls it (stages.rs:111), so IN sets and LIKE patterns are rebuilt per chunk per expression. `eval_filter_stage_with_scratch` makes a `ChunkArena` per predicate (interpreter/mod.rs:146). `PreparedInList` stores `String` and `Vec<u8>` per item (prepared.rs:152-153); `PreparedLike` owns a `String` or `Vec<char>`.
4. Arguments copied. `DriverScratch::prepare_for_run` (driver/scratch.rs:111-120) and `eval_single_row_filter` (driver/single_row.rs:82-91) call `ParamValue::to_owned` (sagax-core/src/types.rs:540-551): one allocation per String, Bytes, Json, List or FixedVector argument per query. `eval_single_row_filter` also clears `param_tables` per document (single_row.rs:157).
5. Scan bounds. `build_index_scan_range` (driver/mod.rs:752-790) runs on every `NeedPage` (672). A `KeyBounds` error is discarded (771) and the run falls back to an unbounded or raw-bytes range; `scalar_as_param` maps List and Json to Null (793-804). `PageRequest.range` is a `ScanRange` of `Vec<u8>` cloned per page.
6. Continuation. Row pages: after a step mid-page the rest is decoded into owned rows (`chunk_to_rows`, decode.rs:109-116) and replayed through `rows_to_chunk`. Rest of a chunk after budget or Full: `chunk_to_rows_range` into `DrainingEmit` (stages.rs:437, 459). Lent batch staged path: rows after the chunk are lost (audit C1); phase 0 gives it the owned-rows behaviour as a stopgap. `ResumeInput` borrows host memory for one call only (driver/types.rs:226-243), and every host loop passes `None` after `Yield` (pbt/src/lib.rs:479-503, tests/tests/common/mod.rs:550+).
7. Budget. Only emitted or drained rows decrement `budget_left` (driver/mod.rs:235, 287-298, stages.rs:429, 456). Decode, filter and blocking-sink feeding are free; finalize takes `budget_left.max(64)` (248, 263).
8. Shared writes per query beyond 2.9's list: `QueryCache::lookup` bumps global `hits` / `misses` (sagax-cache/src/cache.rs:295-307); `next_tick` is a global `fetch_add` (cache.rs:290, from engine.rs:778); `Arc::clone(&self.inner)` in prepare (engine.rs:356, 386) and in `start_with_scratch` (575); `Arc` clones of dialect, layouts, fallback, key bounds (537-540), program, ledger and spill (559-566), record (576); `infer_engine_compile_spec` allocates on every run past the threshold before `try_claim_compile` is checked (engine.rs:781-797, cache.rs:353-363).

## Design

One design: fixed-width storage and validity in `ColumnVector` gain a lent mode that points into host memory, the driver keeps every chunk in per-stage pools, the interpreter reads columns and parameters through borrowed operands, and a run keeps a cursor into the current page or batch that the host passes again until the driver asks for the next one.

### Lent storage (sagax-data)

```rust
pub struct Buf<T: Copy> { owned: Vec<T>, lent: *const T, lent_len: usize, is_lent: bool }
impl<T: Copy> Deref for Buf<T> { type Target = [T]; }          // lent slice or owned
impl<T: Copy> Buf<T> {
    pub unsafe fn lend(&mut self, s: &[T]);   // keeps `owned` capacity for later reuse
    pub fn owned_mut(&mut self) -> &mut Vec<T>; // lent: copies into `owned` first (cold, counted by tests)
    pub fn clear(&mut self);                  // back to owned, len 0, capacity kept
}
impl<T: Copy> Clone for Buf<T> { /* deep copy into owned */ }
pub enum ColumnData { Bool(Vec<u8>), Int64(Buf<i64>), Float64(Buf<f64>), Timestamp(Buf<i64>), /* rest unchanged */ }

pub struct ValidityBitmap { words: Vec<u64>, lent: Option<LentBits>, len: usize, all_valid: bool }
struct LentBits { bytes: *const u8, nbytes: usize, bit_offset: u8 /* 0..8 */ }
impl ValidityBitmap {
    pub unsafe fn lend(&mut self, bytes: &[u8], first_bit: usize, len: usize); // scans <= len/64 words for all_valid
    pub fn is_valid(&self, i: usize) -> bool;  // bit (bit_offset + i) of bytes; false past nbytes
    pub fn word(&self, w: usize) -> u64;       // two unaligned LE loads, shifted, tail zero-filled
    pub fn abi(&self) -> (*const u8, u32);     // (byte pointer, bit offset) for native code; null when all valid
}
pub unsafe fn ColumnBatch::bind_range(&self, projection: &[FieldId], start: usize, end: usize, dst: &mut DataChunk) -> Result<()>;
```

- Offsets: a chunk `[start, end)` lends `&values[start..end]`; nothing else is adjusted. Validity: `lend(validity, first_bit = start, len)` keeps `bit_offset = start % 8` and advances the byte pointer by `start / 8`, so any start row, any `chunk_cap` (E5 sweeps it) and a host-side bit offset (open question 1) are read in place. `word(w)` never reads past `nbytes`, so an unpadded Arrow tail is safe; it reads little-endian bytes, correct on every sagax target, all little-endian (x86_64, aarch64, wasm32).
- `owned_mut` on a lent buffer copies. No hot path calls it; the zero-allocation tests below catch one that does. Bool stays one byte per row: unpacking Arrow bits is a change of form (open question 2).
- Variable length: `bind_range` builds one `StringView` per value into the chunk column's pooled `Vec<StringView>`. For output columns it builds views for selected rows only, at their physical index, and fills the rest with `StringView::EMPTY`, so no unselected slot holds a pointer into an earlier page. UTF-8 is checked once per batch per projected `Utf8` column, when the batch is first bound: `from_utf8` over `data[offsets[0]..offsets[len]]` plus a check that every offset falls on a character boundary (the byte there is not `0b10xxxxxx`), which together imply each value is valid (Lean `Utf8Split`). Nothing in sagax needs UTF-8 for memory safety (`get_scalar` uses `from_utf8_lossy`, vector.rs:249), but a silently lossy string would be a wrong answer, so the host's promise alone is rejected. A host that keeps a batch across queries checks it once with `ColumnBatch::checked` and passes `ResumeInput::CheckedBatch`; the driver then makes no pass over it.
- Safety. Invariant L1: a lent pointer is dereferenced only inside a `resume` call whose input the driver verified to be the input the pointer was taken from (same `ColumnBatch::columns` pointer, column count and `len`; or the same `RowPage` with equal `page_id`, `entries` pointer and length, and equal key and value pointers and lengths over the held chunk's entries; a held chunk of a batch also needs the address and length of every buffer it reads to be unchanged). Upheld by the driver (`InputCursor::verify`). Then the addresses lie inside a shared borrow live for this call, so every lent read is sound. L1 covers lent addresses only: offsets are data read at bind time, so the bind clamps every offset into the data and range-checks every buffer, and never trusts a check made in an earlier call; if the host broke the contract by changing bytes in place, answers can be wrong but memory stays safe. Invariant L2: no lent pointer survives into a pool slot that outlives the cursor: `prepare_for_run`, `InputCursor::finish` and cursor replacement call `clear` on every lent buffer; the pack moves fixed values and views, copies no value byte, and is handed on before the call returns while it holds a view into the current input (spec 4 D2). `Buf` and `ValidityBitmap` mirror `StringView`'s `unsafe impl Send + Sync` (string_view.rs:205-208) with the same argument, so no auto trait changes.

### Chunk pools (sagax-vm driver)

```rust
struct ChunkPools { source: Vec<DataChunk>, stage: Vec<Vec<DataChunk>>, pack: Vec<DataChunk>,
                    regs: Vec<Vec<ColumnVector>>, stage_schema: Vec<Vec<Arc<[DataType]>>> }
```

- Sized and typed once per program in `prepare_for_run`, keyed on the program pointer as `proj_arcs` is (scratch.rs:146-166): one source chunk and one pack chunk per pipeline, one chunk per Project stage and per compacting Filter stage, one register file per `ExprCode`. Schemas are built once, so no `DataType::clone` per chunk.
- Rule P1: a chunk is never moved out of its slot. Stages take `&mut DataChunk` pairs from `get_disjoint_mut` (std since 1.86). Rule P2: a pooled column is only `clear`ed, `resize`d, `lend`ed or written; never replaced by a freshly built `Vec`, `ColumnVector` or `ValidityBitmap`. Rule P3: a stage that consumes rows (LookupJoin, HashJoinProbe, Unnest, HostStep) reads the chunk and leaves it in its slot; its owned-row output is phase 4 and phase 2 work.
- Row pages: predicate columns are decoded into `batch_pred_chunk` and swapped into the source chunk (as the batch path does), not drained. Output fields of survivors are decoded straight to their physical row (`LayoutDecoder::decode_stage_with_scratch` gains `DecodeTarget::AtSelectedRows`), so `scatter_dense_col_into` and `scatter_slice` are deleted.
- Lent batches: predicate and output columns are both bound with `bind_range`; nothing is gathered or scattered.
- In-chunk compaction writes into the stage slot with `copy_long_views = false` (the compacted chunk dies with the page); cross-chunk packing uses `false`.
- Per-chunk shared writes go: the driver keeps its program `Arc` as today but the methods move to `DriverCore` taking `prog: &BytecodeProgram`, so no `Arc::clone` per chunk, per input or per loop; `PipelineSink` is borrowed, not cloned.

### Interpreter operands (sagax-vm interpreter)

```rust
enum Operand<'a> { Col(&'a ColumnVector), Param(&'a ParamValue<'a>), Reg(usize) }
fn eval_expr_into(expr: &ExprCode, view: &EvalView<'_>, params: &[ParamValue<'_>], ctx: &mut EvalCtx<'_>, out: &mut ColumnVector) -> Result<()>;
struct EvalCtx<'s> { regs: &'s mut Vec<ColumnVector>, tables: &'s mut PreparedParamTables, arena: &'s mut ChunkArena,
                     active: &'s mut Vec<u64>, bin_bmp: &'s mut Vec<u64>, param_cache: &'s mut ParamCache, dialect: &'s dyn Dialect, simd: &'s SimdTable }
```

- `LoadCol` records `Operand::Col`; `LoadParam` records `Operand::Param`; only computed registers use the pooled `regs` of that `ExprCode`. Readers resolve an operand to a slice or a scalar. Scalar-operand arithmetic and compares are plain loops over the slice in phase 1 (the compiler vectorizes them); hand-written tiers for them are phase 6. `copy_loaded_views` stays only for `eval_expr_into_arena`, whose result must outlive the chunk.
- The result is written into the caller's pooled column (`next.columns[ci]`, or the filter's pooled Bool register), never returned by value.
- `PreparedParamTables` live in `DriverScratch`, are cleared once per run, filled lazily once per slot, and are passed to every evaluation, Project included. `PreparedInList` keeps fixed-width sets as today and, for String and Bytes, an open-addressing table of `u32` item indices into the borrowed list compared through the list itself, so no item is copied. `PreparedLike` stores byte ranges into the borrowed pattern; the case-insensitive wildcard form keeps one pooled `Vec<char>`. Sets and vectors are `clear`ed, keeping capacity.

### Borrowed arguments

```rust
impl PreparedPlan { pub fn start_in_workspace<'p>(&mut self, ws: &mut Workspace, params: &'p [ParamValue<'p>]) -> Result<QueryRun<'p>>;
                    pub fn start<'p>(&mut self, ws: &Workspace, params: &'p [ParamValue<'p>]) -> Result<QueryRun<'p>>; }
pub struct QueryRun<'p> { driver: PipelineDriver<'p>, /* rest unchanged */ }
pub struct PipelineDriver<'p> { params: &'p [ParamValue<'p>], /* scratch stays lifetime-free and pooled */ }
```

- `DriverScratch::params: Vec<ScalarValue>` is removed; type checks stay in `prepare_for_run`. `eval_single_doc` keeps its signature; `eval_single_row_filter` passes its `params` through.
- `ParamCache`: the only remaining copy. Paths that must hand a `&ScalarValue` to a dialect plug (`eval_binary_non_null` fallback, `Cast`, `CallDialect`, Json operators) fill a per-run `Vec<Option<ScalarValue>>` slot on first use. It is marked `vertexia:` and removed when phase 6 gives dialect functions vector form (2.12); open question 3.
- `KeysRequest.keys` for `KeyLookup` stays an owned clone per query: it needs `Step` to borrow from the run, which is a larger API change than this phase; named in Deferred.

### Scan bounds

- Built at the first `NeedPage` of an `IndexScan` pipeline into `DriverScratch::scan_range: Arc<ScanRange>` and handed out by `Arc::clone` on every page of that scan (the `Arc` is per run, so the count is written on this worker only, as `projection` already is). Reset when the pipeline advances.
- `KeyBounds::build_composite_bounds_into(&self, .., out: &mut ScanRange) -> Result<()>`, a provided method that calls `build_composite_bounds` and assigns; a host overrides it to refill `out`'s buffers. The driver refills in place when `Arc::get_mut` succeeds, else builds a new `Arc` (host still holds an old request).
- A `KeyBounds` error is returned from `resume`. Arguments go to the plug as `ParamValue` directly; `scalar_as_param` is deleted.

### Continuation inside an input

```rust
enum InputId { Page { page_id: u64, entries: *const RowEntry<'static>, len: usize }, Batch { columns: *const u8, ncols: usize, len: usize } }
struct InputCursor { id: InputId, end: usize /* after the scan stop bound */, next_row: usize, held: Option<HeldChunk> }
struct HeldChunk { start: usize, end: usize, slot: ChunkSlot, next_stage: usize, emit_pos: usize }
```

- Contract: the host keeps the page or batch it delivered and passes it again on every call until the driver returns `NeedPage` or `Done`, except a call that answers `NeedKeys` or `Host`, which passes the answer. A host loop holds one `current` input, replaced on `NeedPage`. This is 2.3's "valid until the host releases the page", with the release made explicit; no copy, and no lifetime beyond one call inside sagax.
- On entry: with a `NeedPage` outstanding, a page or batch opens a new cursor (and clears the old one, L2). Otherwise an input must verify against the cursor (L1); a mismatch returns `SagaxError::Protocol` ("resume was given a different page before the current one was finished"). An input equal to a finished cursor is ignored. `None` while the cursor has rows or a held chunk returns `Protocol` ("pass the current page again"). Owned inputs (`DecodedRows`, `Keys`, `HostColumns`) keep today's paths.
- Stop at a row: sink `Full` or budget at emission saves `emit_pos` in `HeldChunk`; the chunk stays in its slot with its views and lent columns; the next call rebinds lent columns from the verified input and emits from `emit_pos`. `DrainingEmit` and `pending_chunks` are no longer used for `Page` or `Batch` (they stay for owned inputs until phase 2).
- Stop at a stage (NeedKeys, Host): the chunk's rows move to that stage's state as today; the cursor keeps `next_row`. After the answer is processed, if the cursor has rows left the driver returns `Yield`, and the host's next call passes the input again. One extra synchronous call per such step; no await is needed for it.
- `scan_rows_seen` and `source_eof` advance per admitted chunk, not per input (fixes the advance at decode.rs:59-69, 127-135).
- `Step` keeps its five variants (2.4's list); only the docs of `Yield` and `NeedPage` change. A new variant was rejected because 2.4 fixes the step list.

### Work budget

- One unit per row admitted from the input or read back from a buffer, sort run or group table (finalize and drain), charged when the chunk is admitted. A chunk is admitted only while `budget_left > 0`, so a call does at most `budget + chunk_cap - 1` rows of work. Rows emitted from an admitted chunk are not charged again; a sink `Full` still stops at the row. Finalize takes `budget_left.max(1)`. Open question 4.

### Shared writes per query

- Required by the cache design, kept: the record's reference count (prepare, drop), its use counters at run end, the job push for a plan not in the index, once per record the native flag and the compile push.
- Removed without changing the design: per-chunk program `Arc` clones and per-run clones of program, dialect, layouts, fallback, key bounds, ledger, spill and record (the run reads them through the record and engine it already holds; the record pins the dialect and layout snapshots whose digests its key names, set once when the record is made); global `next_tick` (a job advances `QueryCache::epoch` in `run_job`; a worker stores the epoch it reads into its own record's `last_used_tick`, so coldest-first trimming keeps working); global `hits` and `misses` (counted in the `Workspace`, open question 5); `infer_engine_compile_spec` runs only after `compile_requested` and the load mode allow a request.
- The `Arc<EngineInner>` clones in prepare and start go in step 13: `PreparedPlan<'e>` and `QueryRun<'e, 'p>` borrow the `Engine`, and an owned `KeptPlan` serves plans a host keeps (operator, 2026-12-04).

### Rejected

- A separate borrowed column type (`ColView<'a>`) beside `ColumnVector`: every stage, sink, emit path and host `emit_chunk` would take two forms. `Buf` keeps one form and readers compile unchanged.
- Copying only validity, values in place: the copy table says none for validity.
- Pinning raw pointers across calls without the host passing the input again: needs `unsafe` on the host side and cannot detect a released page.
- Broadcasting a parameter once per run into a constant vector: a copy of an argument value per row slot.
- Trusting the host's UTF-8 promise: a host bug becomes a silent wrong answer.
- Forcing `chunk_cap` to a multiple of 64 to keep validity word aligned: E5 sweeps it, and host bit offsets would still need a shift.

## Public API changes

1. `QueryRun::resume` / `PipelineDriver::resume`: the input contract above. No signature change. `RowPage::page_id` must be unique per page within a run (doc).
2. `PreparedPlan::start_in_workspace`, `PreparedPlan::start` (and `KeptPlan`'s): take `&self`, so one plan handle starts several runs at once; `params: &'p [ParamValue<'p>]`, return `QueryRun<'p>`. `PipelineDriver<'p>::new` and `new_with_scratch` likewise.
3. `ColumnData::{Int64, Float64, Timestamp}` hold `Buf<T>`; `Buf` is new and public. Reads through `Deref` compile unchanged; Vec-only calls need `owned_mut()`.
4. `ValidityBitmap::words()` is replaced by `word(w)` and `abi()`; `ValidityBitmap::lend`, `ColumnBatch::bind_range` are new.
5. Removed: `ColumnBatch::load_chunk_range`, `load_selected_range`, `borrow_i64_slice`, `borrow_f64_slice`.
6. New provided method `KeyBounds::build_composite_bounds_into`. `PageRequest::range` becomes `Arc<ScanRange>`.
7. Lent `Utf8` batches fail once per batch at bind with the same error kind as today, instead of per chunk.
8. Pending open questions 1, 5 and 6: `ColumnBufferRef` validity offset; `Engine::metrics` hit and miss fields; `PreparedPlan` and `QueryRun` lifetimes.

## What the host must change

DefraDB (row pages of DFV documents, at most 256; `RowSink` with `emit_chunk` and `emit_row`; `start_in_workspace`, `resume`, `recycle_into`, `eval_single_doc`):

- Its `resume` loop keeps the page it delivered until the next `NeedPage` and passes it again after `Yield` (and on the call after an answered `NeedKeys` or `Host` returns `Yield`). The page may live across awaits; it already lives inside the query task. Today the loop passes `None` after `Yield`; that now returns a protocol error while a page is unfinished.
- `page_id` unique per page within a run.
- The argument slice outlives the `QueryRun` (lifetime `'p`). A task that holds both in one async frame compiles unchanged.
- `emit_chunk`: must honour `chunk.selection` (unselected string slots are now `EMPTY`), and read fixed-width columns as slices.
- `eval_single_doc`, `recycle_into`: no change.
- The comparison crate (`benches/datafusion`), the test helpers (pbt/src/lib.rs `drive_row_pages`, `drive_column_batches`; tests/tests/common/mod.rs `drive_engine`, `drive_col_batch_simple`; crates/sagax-vm/tests/vm_tests.rs `drive_row_host`), the in-repo benches and `PreparedPlan::eval_single_doc`'s own fallback loop follow the same loop rule.

## Steps

Each step leaves the tree compiling with `just gate`, `just pbt`, `just tla` and `just lean` green, and adds its tests.

1. Driver without shared writes per chunk: move `PipelineDriver` methods to `DriverCore` with `prog: &BytecodeProgram` (`resume`, `process_source_input`, `process_staged_batch`, `run_chunk_through_stages`, `feed_chunk_to_sink`, `flush_packed_blocking_chunk`, `continue_stages_from`); borrow `PipelineSink`. Gate `infer_engine_compile_spec` behind `compile_requested` and the load mode (`QueryRun::resume`).
2. Chunk pools: `ChunkPools` in `DriverScratch::prepare_for_run`; rules P1 to P3 in `run_chunk_through_stages` (Filter compaction, Project), `feed_chunk_to_sink`, `decode_row_chunk_into_scratch` (swap, not drain), `process_staged_batch`; pooled `schema_buf` replaced by `stage_schema`. Model: none (no protocol change).
3. Decode survivors at their row: `DecodeTarget::AtSelectedRows` in `LayoutDecoder::decode_stage_with_scratch` and each encoding's writer; delete `scatter_dense_col_into`, `scatter_slice`; lent batch output still copies until step 11.
4. Interpreter operands: `eval_expr_into`, `EvalCtx`, `Operand`; `eval_extended_inst`, `eval_binary_vectors`, `eval_fused_col_cmp_param`, `eval_filter_stage_with_scratch` (pooled arena and Bool register), Project in `run_chunk_through_stages`; `eval_expr_chunk` and `eval_expr_chunk_in_arena` become thin wrappers for tests and `eval_expr_into_arena`.
5. Parameter tables: index-based `PreparedInList` and range-based `PreparedLike`; tables passed to every evaluation; `eval_single_row_filter` stops clearing them per document when the arguments are the same slice (pointer and length).
6. Borrowed arguments: `ParamValue` through the interpreter, `PipelineDriver<'p>`, `QueryRun<'p>`, `start*`, `prepare_for_run`, `eval_single_row_filter`, Limit and KeyLookup readers, `ParamCache`, shadow recorder keeps its owned copy (sampled, off the hit path).
7. Scan bounds: `scan_range` in `DriverScratch`, `build_index_scan_range` once per scan, `KeyBounds::build_composite_bounds_into`, `PageRequest::range: Arc<ScanRange>`, error returned, `scalar_as_param` deleted.
8. Continuation: `InputCursor`, `HeldChunk`, `InputId` in `process_source_input`, `feed_chunk_to_sink`, `resume`; per-chunk `scan_rows_seen`; `pending_chunks` and `DrainingEmit` off the `Page` and `Batch` paths (the batch path still copies into pooled columns); every host loop listed above, `eval_single_doc`, the shadow recorder (records "same input" instead of a second snapshot, so replay passes the same owned page). Formal: PipelineDriver model (a) and (b), three red configs, Justfile loop over `*_red*.cfg`.
9. Work budget: admission charging in `process_source_input`, `SortMergeCursor` / `GroupFinalizeCursor` drains in `resume`, `DrainingBufferEmit`. Formal: `Budget` charged on admission in the model.
10. Lent storage types: `Buf<T>`, lent `ValidityBitmap` (`lend`, `word`, `abi`), all `ColumnData` match sites (sagax-data vector.rs, input.rs, layout codec.rs and dfv1.rs; sagax-vm interpreter, sinks.rs, group_fast.rs, decode.rs; tests; comparison crate sinks.rs), still owned everywhere. Formal: Lean `ValidityWindow`.
11. Native validity ABI: `MultiFilter` reads validity by byte at `(row + bit_offset)`, not by word (sagax-jit/src/compiler/filter.rs:92-139), signature in `hooks_for_kernel` and `try_eval_native_multi_filter` passes `(ptr, bit_offset)` pairs; bump the codegen epoch so cached code is compiled again. `jit_tests.rs:70` updated.
12. Lent batches in place: `ColumnBatch::bind_range` with once-per-batch UTF-8 check; `process_staged_batch` and the non-staged batch path bind predicate and output columns; held chunks rebind on a verified input; delete the removed `ColumnBatch` functions. Formal: Lean `Utf8Split`; the model's lent rule now also covers batches.
13. Shared writes per query: record pins snapshots; epoch from `run_job`; hit and miss counters in the `Workspace`; handles borrow the engine (question 6, approved).

## Tests

New, each failing before its step and passing after:

- `tests/tests/zero_alloc_scan_path.rs` (own binary, counting allocator as in zero_alloc_hot_hit.rs): warm second run allocates 0 times for (a) a lent batch of 8,192 rows, Filter on Int64, Float64 and String with nulls then a schema-changing Project, `emit_chunk` sink; (b) DFV row pages of 256 with String, IN and LIKE arguments; (c) both with a sink that answers `Full` every 7 rows and a budget of 5; (d) an `IndexScan` over 32 pages with a `KeyBounds` that refills in place. Counts must not grow with the number of pages (run at 4 and 32 pages; equal).
- `benches/datafusion/tests/zero_alloc.rs`: the `Filter` assertion becomes `ops == 0` (today `2 + 8 * pages`).
- `pbt/tests/continuation.rs`: random page cuts, chunk caps (1 to 2,048, including 7 and 100), budgets, `Full` points and lookup steps give exactly `ReferenceEvaluator`'s rows in order, for row pages and batches; a different input mid-page and `None` mid-page both return `Protocol`.
- `pbt/tests/inputs.rs` `prop_row_pages_equal_column_batches`: add random validity bit offsets and unpadded validity tails; compare with `ReferenceEvaluator`.
- `pbt/tests/interpreter.rs`: expressions with `LoadCol`, `LoadParam`, IN and LIKE over many chunks equal the reference; a run counter shows each IN or LIKE slot built once per run.
- `pbt/tests/parity_three_way.rs`: lent batch inputs with bit offsets 0 to 7 through the native `MultiFilter`.
- sagax-data unit tests: `Buf` lend, clone, `owned_mut`; `ValidityBitmap::lend` at every bit offset and both tails equals `from_lsb_bytes` of the copied range; the batch UTF-8 check equals per-value validation on random byte strings with random offsets.
- Driver unit tests: a counting `KeyBounds` sees one call per scan; its error reaches the host.
- Not testable at run time: a transient `Arc` count write leaves no trace, so step 1 and step 13 are checked by reading the diff.

Most at risk: tests/tests/zero_alloc_hot_hit.rs (E7 shape must stay 0), tests/tests/project_forwarding.rs and pbt/tests/project_forwarding.rs (Project pools), pbt/tests/driver.rs (budget meaning), tests/tests/phase5_jit_and_tier_switch.rs (native ABI, tier switch with a held chunk), crates/sagax-jit/tests/jit_tests.rs, tests/tests/phase2_layouts_and_vectors.rs (`ColumnData`), tests/tests/phase6_blocking_and_spill.rs (packing), every test with a host loop, and the comparison crate's agreement.rs.

## Measurements

Run before step 1 and after steps 3, 8 and 12, same machine, one thread, release; report medians and allocation counts side by side.

- benches/benches/scan_filter.rs: `lent_col_batch_100k_sel_*` and `col_batch_100k_3pred_i64_simd_interp` should move most (no copy, no validity rebuild, no chunk rebuild); `dfv_row_pages_100k_*` less (pools and no scatter; DFV decode is phase 7).
- benches/benches/workload_e2e.rs: `e2e_filter_project_10k` (Project pools, borrowed registers); `e2e_warm_workspace_1row_hot_hit` must not regress; `e2e_groupby_sum_10k`, `e2e_hash_join_5kx2k`, `e2e_topk_25_of_10k` must not regress (only their scan front changes).
- benches/benches/phase0_alloc.rs: the E7 lines must stay at 0; add lines for a String argument and a schema-changing Project, which should go from non-zero to 0.
- benches/datafusion: `filter` at 1M, 10M and 100M rows should move; `groupby`, `sort`, `topk`, `join` only through their scan; allocation count of a warm `filter` run goes to 0.
- Read a line as moved only when the change exceeds the run-to-run spread of the before runs; anything else is reported as no change.

## Formal artefacts

proofs/tla/PipelineDriver.tla today models one row stream without pages, chunks or mid-input steps. Step 8 extends it; step 9 and step 12 adjust it.

- Constants: `Rows`, `PageSize`, `Cap`, `Budget`, `Bug \in {"None", "EmitAfterDone", "DropRest", "RepeatRest", "KeepLent"}` (replaces `InjectBug`).
- Variables added: `page` (page index the driver's cursor is on, 0 none), `hostPage` (page the host holds), `nextRow`, `held` (`<<start, end, emitPos>>` or none), `stage` (`"Run"`, `"NeedPage"`, `"NeedKeys"`, `"Host"`, `"Yield"`), `inCall`, `lent` (page referred to by pooled columns, 0 none), `answer` (owned rows of a chunk waiting for its NeedKeys or Host answer).
- Actions: host `Deliver` (only after `NeedPage`; releases the old page), `Repass` (same page), `Answer`, `Cancel`; driver `Admit` (a chunk within the page, charged to `Budget` from step 9), `EmitRow`, `SinkFull`, `StageStep` (NeedKeys or Host at a chunk), `Return`, `Finish`; host `PassOther` (a different page mid-input) leads to `error` and must never be taken by a compliant host.
- Invariants: `ExactlyOnceInOrder` (emitted rows are `1..n` in order, no row twice, and every admitted row is emitted or in `held` or `answer` exactly once); `DoneImpliesComplete`; `LentOnlyWhileHeld` (`lent # 0 => lent = hostPage`: no chunk refers to a page the host released); `DerefOnlyInCall` (a read of `lent` happens only when `inCall` and the call's input equals `lent`). Property: `FedRunTerminates` (under weak fairness of the host's `Deliver`, `Repass`, `Answer` and the driver's actions, `<>(done \/ cancelled)`).
- Configs: `PipelineDriver.cfg` (Bug = "None", Rows = 5, PageSize = 3, Cap = 2, Budget = 2) passes. `PipelineDriver_red.cfg` keeps `EmitAfterDone`; `PipelineDriver_red_drop.cfg` (`DropRest`: rest of the page discarded after a mid-input step, defect C1) and `PipelineDriver_red_repeat.cfg` (`RepeatRest`: rest re-admitted after the answer) violate `ExactlyOnceInOrder`; `PipelineDriver_red_lent.cfg` (`KeepLent`: held chunk kept across `NeedPage`) violates `LentOnlyWhileHeld`. The Justfile `tla` recipe loops over `${m}_red*.cfg` instead of one red config.
- ZeroAllocExecution.tla is unchanged; its `NeverHeldAcrossAwait` speaks of the `Workspace`, while a run (and its held chunk) crosses awaits in the host, as 2.9 allows. Flagged, not changed here.
- Lean, proofs/lean/SagaxProofs, imported from SagaxProofs.lean, no `sorry`, `admit` or `axiom`:
  - `ValidityWindow.lean` (step 10): `bitAt bytes i` (false past the end); `lent_window_eq_slice`: for all `start len i`, `i < len -> bitAt bytes (start + i) = (sliceValidity bytes start len).get i`, where `sliceValidity` is the copied form today's `slice_validity` builds; `wordAt_bits`: for `j < 64`, bit `j` of `wordAt bytes off w` (two little-endian loads shifted by `off % 8`, missing bytes zero) equals `bitAt bytes (off + 64 * w + j)`.
  - `Utf8Split.lean` (step 12): a recognizer `utf8Valid : List UInt8 -> Bool` over the four encoding forms; `utf8_split_valid`: if `utf8Valid (a ++ b)` and `b` is empty or its first byte is not a continuation byte, then `utf8Valid a` and `utf8Valid b`; corollary `utf8_segments_valid` for a list of segments joined at character boundaries.
  - Selection forms (indices and bitmap denote the same rows) belong to phase 6, which changes how the form is chosen.

## Deferred

- `KeysRequest.keys` copied per `KeyLookup` query (needs `Step` to borrow from the run).
- Owned rows for NeedKeys, Host, Unnest and probe stages (phase 4), for blocking output and `emit_row` with strings (phase 2), DFV long-value copies and the fallback decoder's owned rows (phase 7), hand-written scalar-operand primitives (phase 6), ledger grants for the pools (phase 9).

## Open questions for the operator

Decided (see ../../decs/performance-conformance_DECS.md): the continuation contract above (the host passes the page again) and question 6 (handles borrow the engine, an owned handle for kept plans) by the operator on 2026-12-04; questions 1 to 5 as recommended, by the maintainer.

1. Arrow arrays carry a bit offset for validity and Bool values. 2.3 says a host built on Arrow "lends its buffers as they are"; `ColumnBufferRef` has no offset field, so a sliced Arrow array at a bit offset that is not a multiple of 8 cannot be lent as it is. Recommended: add `validity_offset: u8` (and `bits_offset` for Bool) to `ColumnBufferRef`; the lent bitmap already reads any offset. It only touches column-store hosts.
2. Bool columns are one byte per row inside sagax, so a lent Arrow Bool column is unpacked per chunk. Is that a change of form the copy table allows, or must sagax read packed Bool bits in place? Recommended: allowed now (it is a transform); revisit with phase 6 primitives.
3. Copy table "Argument values: None" against dialect plug signatures that take `&ScalarValue`. Recommended: the per-run `ParamCache` for those paths only, removed in phase 6 when dialect functions take vectors (2.12).
4. "A work budget in rows" is not defined further. Recommended: one unit per row admitted from an input or read back from a buffer, checked per chunk (overshoot under one chunk); emission of an admitted row not charged again.
5. 2.9 forbids the global hit and miss counters; the plan is silent on where metrics then come from. Recommended: count them in the `Workspace` (`Workspace::metrics()`), and have `Engine::metrics` report only what jobs see.
6. 2.9 also excludes the `Arc<EngineInner>` count written at prepare and start. Removing it needs `PreparedPlan<'e>` and `QueryRun<'e, 'p>` borrowing the `Engine`, with an owned `KeptPlan` for plans the host keeps (subscriptions), a lifetime DefraDB's query task would carry. Recommended: do it, as step 13, only with the operator's approval of that API.
