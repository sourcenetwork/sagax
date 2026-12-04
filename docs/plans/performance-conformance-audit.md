# Audit: engine against the master plan (sections 2.3, 2.4, 2.5, 2.9, 2.12, 5)

Read at commit 20b4791 (branch vclq/readiness) on 2026-12-03. Uncommitted changes under benches/datafusion were not read.

Scope: docs/plans/sagax.md sections 2.3, 2.4, 2.5, 2.9, 2.12, 5, the Phase 3, 5 and 6 gates, and the rejected forks; docs/plans/coverage-defradb.md (host read-path costs P1 to P8); docs/decs/phase0-derisking.md (E5, E7). Nothing was built, run or measured. Every cost ranking below is inferred from the per-row and per-chunk work the code does, not from a measurement.

Marks in the last column: `R*` = re-read line by line for this file; `R` = read in the code during the audit; `I` = inferred, not traced end to end. Paths are relative to `crates/`.

## Verdict on the working hypothesis

Supported by reading. Every large per-row or per-chunk cost found sits where the code does something other than what 2.3 or 2.12 specifies:

- owned `ScalarValue` rows where the plan says views, kept columns, or rows stored together;
- copies of lent buffers where the plan says "read in place";
- per-chunk column clones and chunk rebuilds where the plan says no copy;
- blobs walked twice where the plan says decode once per stage;
- a shared ledger write per kept row where the plan says per grant;
- a native filter shipped against the E5 ship policy.

The plan is silent on three things a fast engine needs: intra-query parallelism across workers, mixed-type promotion inside a primitive, and a few named primitives (list 3).

## Correctness defects found during the audit

These change answers, so they rank above any speed item.

| # | Defect | Evidence | Mark |
|---|---|---|---|
| C1 | Lent column batch, staged path: rows after the current chunk are **lost**, not resumed, when a stage returns a step mid-batch (details in the next section). | sagax-vm/src/driver/decode.rs:128-130, 337-408; driver/mod.rs:508-560, 633-634 | R* |
| C2 | Native `KeyHash` join. The build side stores `helper_hash_mix_u64` hashes from `HashJoinTable::hash_i64_batch` via `push_build_row_with_hash`. `HashJoinTable::probe_indices` hashes the probe key with `hash_key_slice` (rapidhash) and requires `self.hashes[r] == h`. Natively hashed build rows are never found. | driver/sinks.rs:352-372; blocking/join.rs:91-112, 260-280, 329-335; sagax-jit/src/helpers.rs:128-133 | R* |
| C3 | Group-by can mix native and rapidhash hashes in one table, which can produce duplicate groups. | driver/sinks.rs:262-279 vs blocking/group_fast.rs:224-237 | I |
| C4 | `FixedDecode` (sagax-jit/src/compiler/decode.rs:62-66) loads `raw[8*f]` from byte 0. It ignores the FixedTuple presence bitmap and the projection field ids. The driver admits it for FixedTuple layouts. | sagax-data/src/layout/mod.rs:574-597; driver/decode.rs:561-569 | R |
| C5 | `RowSink::emit_chunk` returning a partial `Some(n)` drops the rest of the chunk. There is no Full signal on that path. | driver/stages.rs:424-434 | R* (behaviour), I (contract) |
| C6 | Spill errors are swallowed. | blocking/sort.rs:114 `let _ = self.spill_current_run();`; blocking/group.rs:403 | R |
| C7 | `unwrap()` / `unreachable!()` on production paths. | blocking/join.rs:136; join_spill.rs:231; group.rs:553; driver/exec.rs:312, 347; driver/sinks.rs:157; driver/decode.rs:305, 334 | R |
| C8 | The E7 record says warm one-row hits are allocation-free. That holds only for the benchmarked shape, so the record over-claims. | benches/benches/phase0_alloc.rs:64, 93-111; sagax/src/engine.rs:518-521 | R |

The E7 benchmarked shape is a 1-row Int64 column batch, an Int64 parameter, an Int64 `emit_row` sink, interpreter only, run through `start_in_workspace` plus `recycle_into`.

## Lent column path: `PipelineDriver::process_staged_batch` (driver/decode.rs:287-410)

Plan 2.3: "sagax reads a lent buffer in place", and the copy table has "A column the host lends | None for values and validity".

### What the function does

It is selected by `process_source_input` (decode.rs:138-156) when the source is a `PipelineSource::Scan` with `include_meta: false`, non-empty `out_cols`, and a first stage that is `StageOp::Filter`. For each chunk `[start, end)` of at most `cap` rows:

1. **Destination chunk reset.** `self.scratch.chunk.reset_for_schema(schema, end - start)` (decode.rs:340). `DataChunk::reset_for_schema` (sagax-data/src/vector.rs:445-465) keeps the column allocations only if the chunk's current column types equal `schema`. Otherwise it runs `columns.clear()` and then `ColumnVector::with_capacity` for every column of the scan schema.
2. **Predicate columns copied out.** `self.scratch.batch_pred_chunk.reset_for_schema(..)`, then `ColumnBatch::load_chunk_range(&pred_fids, start, end, false, &mut batch_pred_chunk)` (decode.rs:343-354; sagax-data/src/input.rs:134-182).
   - For each field, `load_chunk_range` finds the column by linear `find` over `self.columns`, then calls `load_column_slice` (input.rs:283+).
   - For Int64 / Timestamp / Float64, `load_column_slice` copies the values with `dst.extend_from_slice(&values[start..end])` (input.rs:326-345).
   - It replaces the column's validity with `slice_validity(validity, start, end)` (input.rs:584-600). That function builds a new `ValidityBitmap` by testing each bit in a per-row loop. It allocates words (`materialize_words`) as soon as one null is found in the range.
   - Bool is unpacked to one byte per row.
   - String and Bytes build one `StringView` per value over the lent bytes, with no value-byte copy. UTF-8 is validated per value.
   - The predicate columns are then moved into `scratch.chunk` with `core::mem::swap` (decode.rs:355-360).
3. **Filter.** `eval_filter_stage_with_scratch` on `scratch.chunk` (decode.rs:361-371).
4. **Output columns copied out for survivors, then scattered.**
   - `SelectionVector::materialize_into(&mut filter_scratch.indices)` (decode.rs:373-377).
   - `batch_out_chunk.reset_for_schema(&out_fid_schema, survivors)`.
   - `ColumnBatch::load_selected_range(&out_fids, start, end, &indices, false, &mut batch_out_chunk)` (input.rs:188-235). This is a gather copy: `dst.push(values[start + loc])` per survivor, plus `slice_selected_validity` (input.rs:602-619), which also works bit by bit.
   - For each output column, `scatter_dense_col_into` (decode.rs:730-813) copies the dense survivors again into full-width columns of `scratch.chunk`. It goes through `scatter_slice` (decode.rs:702-728), which runs `dst.clear(); dst.resize(row_count, fill)`, then `full_valid.resize` and a per-survivor `full_valid.set`.
   - Types other than Bool, Int64, Timestamp, Float64, String and Bytes go per row through `ColumnVector::get_scalar` and `push_scalar`, which allocate for Json, List and FixedVector.
   - So each output value is copied twice: lent buffer to dense, then dense to full width. Unselected slots are filled with `fill`.
5. **Chunk handed to the stages by value.** `let chunk = core::mem::take(&mut self.scratch.chunk);` then `run_chunk_through_stages(chunk, 1, ..)` (decode.rs:404-405).
   - `mem::take` leaves `DataChunk::default()` in `scratch.chunk`.
   - Whether the allocation comes back depends on the stage path. The chunk is written back to `self.scratch.chunk` at stages.rs:49, 175, 431, 444, 466, 471 and 504.
   - `StageOp::Project` (stages.rs:65-137) swaps roles. The input chunk is stored in `self.scratch.proj_chunk` (stages.rs:132), and the projection output `next` (taken from `proj_chunk` at stages.rs:75) continues and is the one written back to `scratch.chunk`.
   - On the next chunk, `scratch.chunk` holds the projection's schema and `proj_chunk` holds the scan schema. Both `reset_for_schema` calls (decode.rs:340 and stages.rs:72-74) then see a type mismatch and reallocate every column, whenever the Project output schema differs from the Scan schema. Filter then Project therefore rebuilds both chunks on every chunk.
   - A Filter stage that compacts (density below `compact_threshold` with a following stage) also allocates a fresh chunk with `DataChunk::with_schema` (stages.rs:59-62).
   - A stage that consumes the chunk through `chunk_to_rows` (LookupJoin, HashJoinProbe, Unnest, HostStep) drops it, so the next chunk starts from `DataChunk::default()`.

Verdict: DEVIATES on values, validity and chunk pooling. `R*`

- Fixed-width values are copied once for predicates (`extend_from_slice`) and twice for outputs (`load_selected_range` gather, then `scatter_slice`).
- Validity is rebuilt bit by bit per column per chunk.
- The pooled chunk is rebuilt per chunk whenever a Project changes the schema, or a compaction or row-consuming stage runs.
- `ColumnBatch::borrow_i64_slice` and `ColumnBatch::borrow_f64_slice` (input.rs:237-280) exist for zero-copy predicate evaluation and have no callers.

### What happens to rows after a mid-batch step (defect C1)

1. `process_source_input` advances `self.scan_rows_seen += max_take` for the whole batch before any chunk runs (decode.rs:128-136).
2. In `process_staged_batch`, if `run_chunk_through_stages` returns `Some(step)` (Yield from the row budget, sink Full, NeedKeys from a lookup stage, or a Host step), the function returns at once (decode.rs:405-407). Rows `[end, max_take)` are neither processed nor queued.
3. The next `resume` finds `self.wait` Idle (or `DrainingEmit`, which holds only the rest of the current chunk) and `pending_chunks` empty. It goes on to issue `Step::NeedPage` with `page_cursor + 1` (driver/mod.rs:530-560, 633-634).
4. The driver cannot keep the batch, because `ResumeInput::Batch` borrows host memory for one call.

Result: those rows are **lost**, not resumed. The other input paths queue the remainder into `self.pending_chunks` as owned rows (`chunk_to_rows`) before returning:

- row pages: decode.rs:107-116;
- the non-staged batch path: decode.rs:190-206;
- `DecodedRows`: decode.rs:259-268.

Those paths are slow but correct. Any lent batch larger than one chunk, run through Scan then Filter with a row budget smaller than its survivors, or a Full sink, or a later lookup stage, returns wrong results. `R*` for the control flow; not executed.

## 2.3 Data: rows, columns, vectors

| Plan statement | Verdict | Evidence | What the code does instead | Mark |
|---|---|---|---|---|
| "The interpreter interprets it and the Cranelift tier compiles it, so the two tiers cannot disagree" | DEVIATES | sagax-jit/src/compiler/decode.rs; driver/decode.rs:560-579, 653-699 | Native decode is a separate implementation (FixedTuple, TaggedPartList, all-Int64 fields), with one FFI call per row. It is never used on the staged path, for DFV1 or for KeyTuple. Any non-zero return code silently falls back to the interpreter. | R |
| Page = array of key and value slices the host holds | CONFORMS | sagax-data/src/input.rs:14-34 (`RowEntry`, `RowPage` borrow `&'a [u8]`) | | R |
| 16-byte view: length, 4-byte prefix, 12 bytes inline or pointer | CONFORMS | sagax-data/src/string_view.rs:16-49 (`#[repr(C)]` union, size asserted) | | R |
| "Most comparisons end at the first 4 bytes" | CONFORMS | string_view.rs:158-187 (`eq_bytes`, `cmp_bytes`) | | R |
| "Bytes behind a pointer are never copied while the page is alive" | DEVIATES | layout/dfv1.rs:155-186 | DFV1 CBOR text and bytes go through `StringView::from_arena`, copying values over 12 bytes into the chunk arena for every value. | R* |
| (same) | DEVIATES | driver/stages.rs:59-61, 494; vector.rs:302-316 | `DataChunk::compact_into(.., true)` copies long views on in-chunk compaction and on cross-chunk packing. | R |
| (same) | DEVIATES | driver/sinks.rs:673-686 | `chunk_to_rows` allocates a `String` per value. | R |
| Fixed-width values into typed vectors with a validity bitmap | CONFORMS | vector.rs:10-61 (`ColumnData`, `ValidityBitmap`) | Bool is stored as one byte per row. | R |
| A sparse chunk is packed before a costly operator | DEVIATES (partial) | driver/stages.rs:53-63, 476-506 | See "2.12 Vectors". | R |
| "A view moves as 16 bytes and its value stays where it is" | DEVIATES | stages.rs:59-61, 494; vector.rs:302-357 | Long bytes are copied. Each compaction allocates a new `DataChunk`. Json and Tuple values are deep-cloned. Packing dispatches row by row per column. | R |
| Stage order: decode predicate fields, evaluate, then decode output fields for survivors only | CONFORMS only for a Scan with a leading Filter and at least one output field | driver/decode.rs:452-558 (rows), 287-410 (columns) | Without a leading Filter, and for KeyLookup, IndexScan, or columnar `include_meta`, every projected field is decoded for every row (decode.rs:588-600, 632-641, 158-210). | R |
| Stage order, DefraDfv1 | DEVIATES | layout/dfv1.rs:285-356 | Matching stops at `matched_count == target`, but parsing continues to the end of the record. A surviving row is walked twice: once for predicate fields, once for output fields. | R |
| Stage order, TaggedPartList | DEVIATES | layout/mod.rs:513-554 | Walks every part to the end of the record (trailing-bytes check). Validates the UTF-8 of every part name every row (line 527). Tag matching is O(parts x wanted). Walked twice per surviving row. | R |
| Stage order, FixedTuple and KeyTuple | Early stop CONFORMS; double walk DEVIATES | layout/mod.rs:581-597, 621-631 | Each walk stops at the largest wanted index, but the output stage re-walks from byte 0. | R |
| Stage order, self-describing and varint fields | as their framing | layout/codec.rs:221-243, 307-402 | Decoded inside the framings above. | R |
| One decode primitive per chunk, driven by the wanted fields | CONFORMS (partly) | layout/mod.rs:369-425 (`LayoutDecoder::decode_stage_with_scratch`) | Wanted fields are resolved once per call (O(wanted x fields)). The encoding is dispatched once per row (line 469). | R |
| (pooling on the staged row path) | DEVIATES | driver/decode.rs:470-490; vector.rs:445-461 | `batch_pred_chunk.columns.drain(..)` empties the pooled chunk, so the next `reset_for_schema` reallocates every predicate column every chunk. The columnar staged path uses `swap` instead. | R |
| (staged row output) | DEVIATES (extra copy) | decode.rs:530-549, 702-812 | Survivors are decoded densely, then copied again into full-width columns by `scatter_dense_col_into`. | R |
| A row the layout cannot handle goes to the host's fallback decoder and is patched into the vectors | CONFORMS (behaviour); DEVIATES (cost) | layout/mod.rs:440-457; driver/decode.rs:18-37 (`CountingFallback`) | `FallbackDecoder::decode_fallback` returns an owned `Vec<ScalarValue>` per row. A `String` error is built first. On the staged path the fallback can run twice for the same row. | R |
| An opaque field becomes one host step per page | NOT BUILT | layout/codec.rs:163, 246 (only uses of `OpaqueHostStep`) | Opaque fields are decoded as raw bytes. | R |
| A row host can decode into column batches itself | CONFORMS | driver/decode.rs:122-211 | | R |
| A lent buffer is read in place (fixed width and validity) | DEVIATES | see the lent column path section | Copied once or twice per value; validity rebuilt bit by bit. | R* |
| One view per variable-length value, no value byte copied | CONFORMS | input.rs:386-448 | UTF-8 is validated per value per chunk. | R |
| Json and List columns from a batch | DEVIATES | input.rs:489-572 | Json is deep-cloned per value. List is copied twice: into a `sub_vec`, then `append_range`. | R |
| The request names only the columns the pipeline reads | CONFORMS | driver/mod.rs:635-683; driver/scratch.rs:147-166 | The cached projection `Arc` is keyed on the program pointer. | R |
| Scan bounds built once per scan | DEVIATES | driver/mod.rs:672, 752-790 | Rebuilt on every `NeedPage`. A `KeyBounds` error is ignored (line 771). | R |
| Copy table, "The plan as a lookup key: None" | DEVIATES (small) | sagax/src/engine.rs:348-354; sagax-plan/src/key.rs:24-38 | `PlanKey::write_into` copies all plan bytes into `Workspace::key_scratch` on every prepare. No heap allocation when warm. | R* |
| Copy table, "Argument values: None, borrowed from the host" | DEVIATES | driver/scratch.rs:111-120; driver/single_row.rs:82-91; sagax-core/src/types.rs:547-551; interpreter/eval.rs:119-127 | `ParamValue::to_owned` allocates String, Bytes, Json, List and FixedVector parameters on every query. `RegInst::LoadParam` then broadcasts the parameter row by row into a register on every chunk. | R* |
| Copy table: a JSON value read from a row | DEVIATES (not in table) | layout/codec.rs:443-461 | An owned `JsonValue` tree is built per value. | R |
| Copy table: meta columns | DEVIATES (not in table) | driver/sinks.rs:637-655 | `doc_id.to_vec()` per row. | R |
| Copy table: rows kept across pages, "copy of kept columns, or a pinned page charged by block" | DEVIATES; pinning NOT BUILT | driver/sinks.rs:60-98, 291-376; sagax-vm/src/lower/mod.rs:371-388 | Whole rows (every column) become `Vec<ScalarValue>` with a `String` per variable-length value. Sort keys are stored twice. There is no pin path. | R* |
| Copy table: rows pending after a yield | DEVIATES (not in table) | decode.rs:107-116, 190-206; stages.rs:437, 459 | The rest of the page or batch, and the rest of the chunk, become owned rows (`chunk_to_rows`, `chunk_to_rows_range`), then go back through `rows_to_chunk`. | R* |
| Copy table: LookupJoin, HashJoinProbe, Unnest, HostStep | DEVIATES (not in table) | stages.rs:187-191, 214-236, 290-360 | All go through `chunk_to_rows`. HostStep clones its rows twice. | R |
| Copy table, "Output: sagax hands the sink views" | CONFORMS only via `RowSink::emit_chunk`; otherwise DEVIATES | stages.rs:420-470 | `emit_chunk` is used only when the output is not nested, in `SinkMode::Rows`, and with `active_len <= budget_left`. Otherwise every value goes through `ColumnVector::get_scalar`, which allocates for strings and bytes, into `scratch.emit_row_buf`, then to `emit_row(&[ScalarValue])`. | R* |
| Driver chunk arenas charged to the ledger | DEVIATES | vector.rs:426, 440; string_view.rs:228-232, 315-322 | Not wired: `ChunkArena::set_ledger` / `with_ledger` have no callers. `alloc_bytes` allocates even when a grant is refused. | R |

## 2.4 Pipelines and the effect protocol

| Plan statement | Verdict | Evidence | Note | Mark |
|---|---|---|---|---|
| `resume` returns one step: page, keys, host step, yield, done | CONFORMS | driver/types.rs:213-224 (`Step::{NeedPage, NeedKeys, Host, Yield, Done}`) | | R |
| A full sink stops the pipeline at that row, which yields | CONFORMS for `emit_row`; DEVIATES for `emit_chunk` | stages.rs:424-468 | After Full, the rest of a row page is still decoded into owned rows. The staged batch path loses rows (C1). | R* |
| Work budget in rows | DEVIATES (partial) | driver/mod.rs:235, 247-279, 287-298 | Counts only emitted or drained rows. Decode, filter and blocking-sink feeding are uncounted. Finalize takes `budget_left.max(64)`. | R* |
| Long internal work yields when the budget is spent | CONFORMS for `SortMergeCursor` and `GroupFinalizeCursor`; DEVIATES elsewhere | driver/exec.rs:169-246; blocking/group.rs:521-676 | The following run to completion in one `resume`: `sorter.into_cursor()` (an in-memory sort of all rows, sort.rs:175), `topk.finish`, `HashJoinTable::seal`, a whole spilled join partition (exec.rs:308-343), `load_next_partition`, `DistinctState` / `SetOpState` / rank-fusion `finish`, and spill serialization. | R |
| Errors are values: an error step mapped by the dialect | NOT BUILT | types.rs:213-224; sagax-core/src/plugs/dialect.rs:129 | Errors return as `Result::Err`. `Dialect::map_error` has no callers. | R |
| Helpers are `extern "C"`, with a panic backstop | CONFORMS | sagax-jit/src/helpers.rs:13-26 (`catch_unwind`) | | R |
| A source can be rows the host holds, with the same step | CONFORMS (protocol) | driver/decode.rs:212-271, 647 | Rows must be owned `ScalarValue` rows (`ResumeInput::DecodedRows`). A `RowPage` is refused. | R |
| A nested result is streamed, with children asked for by page | DEVIATES | driver/sinks.rs:379-466 | Builds a hash map of all children and clones each parent's list into one `ScalarValue::List`. `open_list` / `close_list` wrap the whole row. | R |
| Rows into and out of every operator are counted | DEVIATES (partial) | sagax-vm/src/state.rs:182-187; bytecode/mod.rs:458-514 | Sources and blocking sinks have no `op_index`; only totals are kept. | R |

## 2.5 Tiers, and 2.12 Compiling

| Plan statement | Verdict | Evidence | Note | Mark |
|---|---|---|---|---|
| Interpreter primitives are SIMD kernels | DEVIATES (partial) | interpreter/helpers.rs:333-455, 563-741 | See the interpreter table below. | R |
| Cranelift "calls the same primitives" | DEVIATES | sagax-jit/src/helpers.rs:16-35 (`HelperTable`); compiler/filter.rs:144-200 | No `SimdTable` entries. Generated code is scalar per row. | R |
| Tier switch at any step boundary, either direction | CONFORMS | sagax/src/engine.rs:719-743 (`QueryRun::resume`) | | R* |
| No relocation and no trap; checked on every compile | CONFORMS | sagax-jit/src/compiler/mod.rs:118-122, 193-204 | | R |
| A scalar function works over whole vectors and both tiers call it | DEVIATES | interpreter/eval_ext.rs:539-584; dialect.rs:51-73 | `eval_vector` takes `&[&[ScalarValue]]`, with arguments built row by row. Native code never calls a dialect function. | R |
| Inline lowering per function, tested against the function | NOT BUILT | | | R |
| Compile when interpreted time passes the measured compile cost (running averages) | DEVIATES | engine.rs:120, 775-797; sagax-cache/src/cache.rs:731-744 | A constant `compile_threshold_ns` (50,000) is compared with a synthetic `rows*25+200` ns per run (`PlanRecord::record_run`, record.rs:219-224). Measured compile ns are collected and unused. | R* |
| Time read from the cycle counter around a sampled kernel call | NOT BUILT | state.rs:169 | `elapsed_cycles` is always 0. | R |
| Compile requests answered hottest first | DEVIATES (partial) | cache.rs:364-367, 500-541 | Priority is `use_count + rows_processed`, ordered only among up to 16 popped jobs. | R |
| Optimizer on, backtracking allocator, verifier on in tests only | CONFORMS | compiler/mod.rs:103-117 | | R |
| A plan that runs very often over one row earns native code | DEVIATES | sagax/src/single_doc.rs:53-55; driver/single_row.rs:137, 156 | `eval_single_doc` never calls `record_run` and forces `NativeHooks::default()`. | R |
| One native kernel per plan (implied by classes) | DEVIATES (inferred) | engine.rs:784 | A compile is requested only while `native_slot` is empty, so the first class compiled blocks the others. | I |
| Phase 5: three-way differential on every kernel class | DEVIATES | pbt/tests/parity_three_way.rs:179-194 | Filter plans only. | I |
| Phase 5: a kernel class ships only where it is faster | DEVIATES | sagax-cache/src/heuristic.rs:80-114; sagax/src/dissemination.rs:17-67 | See "Phase 5 ship gate" below. | R* |

### Phase 5 ship gate against `infer_compile_spec_for_program` (heuristic.rs:80-114)

- `ship_multi_filter = force_jit_multi_filter || !is_avx512 || !all_i64 || terms.len() > 4`, with `is_avx512 = simd.tier == SimdTier::Avx512` (dissemination.rs:21).
- E5's policy differs:
  - E5 treats AVX2 as wide SIMD. The code ships native `MultiFilter` on AVX2 at every selectivity.
  - E5 conditions on selectivity. The code reads none: `filter_last_selectivity` and `RunStats.filter_stats` are not consulted.
  - E5 measured i64 only. The code ships f64, bool and string parts natively.
- Native `MultiFilter` is tried first in `eval_filter_stage_with_scratch` (interpreter/mod.rs:86-94) on any flat chunk, including lent column batches (decode.rs:361-371). There it is a scalar loop plus a mask-to-indices loop (interpreter/helpers.rs:226-248) in place of the SIMD interpreter.
- When `MultiFilter` is withheld (AVX-512, all-i64 parts, at most 4 parts), the next rule returns `CompileSpec::FixedDecode` for any `PipelineSource::Scan` whose schema is all Int64. `infer_engine_compile_spec` overrides it only when a TaggedPartList layout is registered.
- On a column-batch plan, that `FixedDecode` kernel never runs: the Batch path never reads `native.layout_decode`. It still occupies the plan's only native slot.
- No class is gated per input form. `PlanRecord` does not record an input form.

## 2.9 Thread-per-core embedding

| Plan statement | Verdict | Evidence | Mark |
|---|---|---|---|
| No thread, runtime, timer, waker or lock on a worker | CONFORMS | A grep of sagax-vm, sagax-data, sagax-simd and sagax/src finds no `std::thread`, `Mutex`, `RwLock`, `Condvar`, `Instant`, `SystemTime`, `std::fs` or `sleep`. One `OnceLock` static is initialized once (interpreter/prepared.rs:169). | R* |
| Every file and mapping call is inside a job | CONFORMS | `mmap` and `File` appear only in sagax-jit/src/loader.rs. `SegmentMapping::drop` pushes a `MappingRelease` onto a queue instead of calling munmap (sagax-cache/src/record.rs:102-115). | R* |
| (same, edge cases) | CANNOT TELL; minor DEVIATES | Whether `ExecutableMapping::drop` (munmap, loader.rs:390-397) can run on a worker: not traced. A full release queue silently leaks the mapping (record.rs:111-114). | R* |
| "What a worker writes to shared memory, in full": the record's reference count and use counters per query | DEVIATES | Also written per query: global `QueryCache::hits` / `misses` (cache.rs:299, 303), global `tick` via `next_tick` (cache.rs:290-291, from engine.rs:776), `Arc` clones of `EngineInner` (engine.rs:356) and of the dialect, layouts, fallback and key-bounds snapshots in `start_with_scratch` (engine.rs:538-541), and `shadow_counter` when shadow mode is on (engine.rs:547). | R* |
| "Per page and per row it writes nothing shared"; the ledger is touched per grant | DEVIATES | Every kept sort row (`ExternalSorter::reserve_bytes`, sort.rs:58-73, 98), every join build row (join.rs:130), and every new group (group.rs:195) calls the engine-wide `Ledger::try_reserve`. For `CappedLedger` that is an atomic CAS on one shared `AtomicUsize` (sagax-core/src/plugs/runtime.rs:125-160). | R* |

## 2.12 Who does which work

| Work | Interpreter: code vs plan | Cranelift: code vs plan | Mark |
|---|---|---|---|
| Arithmetic, comparison and selection over fixed width | **DEVIATES.** SIMD only for the fused i64/f64 compare and for i64/f64 add, sub and mul, with a flat selection and all rows valid. Second and later filter parts use `filter_*_selected`, which is scalar on every tier. Div, Mod, mixed Int64/Float64 and Timestamp arithmetic run per row (helpers.rs:578-615, 699-739). | **DEVIATES.** `MultiFilter` emits per-row compares (filter.rs:126-207) instead of calling the primitive. | R |
| Decoding a layout, wanted fields only | **CONFORMS.** One `decode_stage_with_scratch` per chunk. | **DEVIATES.** Fixed and Tagged decode only; one call per row; never on the staged path or for DFV1; FixedDecode reads the wrong bytes (C4). | R |
| A filter of several parts over strings | **CONFORMS (shape).** Parts run one at a time with the selection written between them, but string parts are per-row `StringView` loops (helpers.rs:440-453). | **CONFORMS.** One loop exits at the first failing part. | R |
| Hashing multi-column keys | **DEVIATES.** `hash_key_slice` runs rapidhash over a `Vec<ScalarValue>` per row (join.rs:329-335; group.rs:109-114). | **DEVIATES.** Called only for a single Int64 key; its hash mismatches the probe (C2). | R* |
| Sort, spill, join build | **CONFORMS.** Rust code. | Not called from native code. | I |

### Interpreter per expression class

`ColumnVector::get_scalar` allocates for String, Bytes, List, Json and FixedVector (vector.rs:247-271).

In `eval_expr_view_with_tables` (interpreter/eval.rs), on every chunk and every expression:
- every register is allocated with `ColumnVector::with_capacity` (eval.rs:103-107);
- `RegInst::LoadCol` deep-clones the source column, `src.clone()` or `clone_reintern_views` (eval.rs:113-118);
- `RegInst::LoadParam` broadcasts the parameter with `push_scalar` per row (eval.rs:119-127).

`eval_expr_chunk_in_arena` builds `PreparedParamTables::default()` per call, so IN sets and LIKE patterns are rebuilt every chunk (eval.rs:49; called from stages.rs:111). `R*`

The Project stage avoids the clone only for a bare `LoadCol` column forward (stages.rs:86-130).

| Class | Path | Allocation per row |
|---|---|---|
| Column vs parameter, same type, in a filter | i64/f64: SIMD on a flat selection, bitmap form at survivor share >= 0.32, otherwise `filter_*_selected` (scalar); a per-row closure if any row is invalid. Bool and String run per row. | no |
| Column vs parameter in a projection or under OR | SIMD only if flat and all valid; otherwise per-row `ScalarValue` | strings yes |
| Column vs column, same type | SIMD only if flat and all valid; allocates `matched` plus an output column per chunk (helpers.rs:618-653) | no |
| Mixed types (Int64 vs Float64) | Not fused (lower/expr.rs:113-117); broadcast, then per row | no |
| Div / Mod | Always per row (helpers.rs:699-739) | no |
| AND / OR inside an expression, NOT | Per row; `LogicLazy` allocates per chunk (eval_ext.rs:148-227) | strings yes |
| OR-wrapped predicate in a filter | Generic eval, then a bit set or `filter_in_place` (interpreter/mod.rs:145-202) | depends |
| IN list | Per-row `get_scalar` plus a hash probe (eval.rs:223-243; prepared.rs:314-328) | strings yes |
| LIKE / prefix | Per row; wildcard patterns build a `Vec<char>` each row (eval.rs:244-285; prepared.rs:95-113) | yes |
| IS NULL, CASE, Cast | Per row (eval.rs:195-299; eval_ext.rs:49-147) | strings yes |
| Dialect function | One `eval_vector` per chunk; arguments as `Vec<Vec<ScalarValue>>` (eval_ext.rs:539-584) | yes |
| Distance | `RegInst::Distance`, one SIMD call per row (eval_ext.rs:366-423) | fallback path `to_vec` |

### Primitive inventory (sagax-simd)

N = native SIMD body; s = delegates to scalar. Every primitive also has a scalar reference.

| Primitive | SSE2 | AVX2 | AVX-512 | NEON | simd128 |
|---|---|---|---|---|---|
| add/sub i64 and f64; sum i64/f64; bitmap and/or; dot/euclidean/cosine f32 | N | N | N | N | N |
| mul_i64 | N | N | N | s | N |
| checked add/sub i64 | N | N | N | s | N |
| checked_mul_i64 | s | s | s | s | s |
| filter_i64_param, filter_i64_col | s (E5) | N | N | N | N |
| filter_f64_param | N | N | N | N | N |
| filter_f64_col | N | N | N | s | s |
| filter_i64_param_bitmap | N (emulated, not measured in E5) | N | N | N | N |
| filter_f64_param_bitmap | N | N | N | s | s |
| filter_i64_selected / filter_f64_selected | s | s | s | s | s |
| min/max i64 | N (emulated) | N | N | N | N |
| min/max f64 | s | s | s | s | s |

- **Missing on every tier:**
  - string and bytes: equality, compare, prefix / LIKE;
  - IN probe, bool compare, validity / IS NULL;
  - div and rem, cast;
  - per-column key hash;
  - mask to indices, gather / compact;
  - selection-aware arithmetic.
- **Selections:** arithmetic and reduction primitives take no selection (sagax-simd/src/lib.rs:46-100), against "whole vectors with a selection".
- **Tier table:** `SimdTable::detect(max_simd)` builds one function-pointer table once (engine.rs:295; lib.rs:105-140): CONFORMS.
- **Default tier:** `Avx512` (engine.rs:117), not "the widest tier CI tested": DEVIATES. `R`

## 2.12 Fused primitives, vectors, choices from counts

| Plan statement | Verdict | Evidence / what the code does | Mark |
|---|---|---|---|
| Fused: a field compared with a parameter | CONFORMS for i64/f64 | `RegInst::FusedColCmpParam` (lower/expr.rs:150-189). The Bool and String variants are per-row loops. | R |
| Fused: two fields compared | CONFORMS (lowering) | `FusedColCmpCol`; no in-place filter fast path (interpreter/mod.rs:122-143) | R |
| Fused: one field decoded and compared | NOT BUILT | No fused decode-and-compare instruction | R |
| Fused shapes kept only where E5 measures them faster | NOT BUILT | E5 has no fused vs unfused number | R |
| Chunks of at most 1,024 rows | CONFORMS for scan chunks | sagax-data/src/lib.rs:26; state.rs:72 (`ExecutionKnobs::chunk_cap`) | R |
| (same, other sources) | DEVIATES | Join output, unnest and `BlockingBuffer` sources make chunks of any size (stages.rs:276, 387; exec.rs:318-338) | R |
| Bitmap vs selection, chosen per chunk from the share that survived the chunk before | DEVIATES | Chosen from the current chunk's active share before each part. The bitmap form exists only for `filter_{i64,f64}_param`. One threshold (0.32, measured on AVX-512) applies to every tier (helpers.rs:265-269, 340, 354). | R |
| Pack a sparse chunk with the following ones before a join probe, aggregate or sort | Probe DEVIATES; aggregate and sort CONFORM | Before a probe there is only in-chunk compaction into a new `DataChunk` (stages.rs:53-63). Cross-chunk packing into `scratch.pack_chunk` happens before blocking sinks (stages.rs:476-507). | R |
| The packing threshold follows each operator's counts | DEVIATES | Fixed `compact_threshold` 0.25 (state.rs:73) | R |
| Filter parts reordered by drops per cost; fallible parts fenced | CONFORMS in the interpreter | interpreter/mod.rs:223-251 | R |
| (same) | DEVIATES when native | The native path skips the counters and the reorder (mod.rs:86-94) | R |
| Counts added to the plan record once, when the run ends | DEVIATES (partial) | Once at `Step::Done`, but only total rows and an estimate. Filter, probe and operator counts are not folded (engine.rs:770-779; record.rs:219-224). | R* |
| The next run starts from the record's averages | NOT BUILT | `ExecState::reset_for_program` zeroes everything (state.rs:137-178) | R |

## 2.12 Keys, hashing and sorting

| Plan statement | Verdict | Actual data structure and per-row work | Mark |
|---|---|---|---|
| Sort: one byte-string key per row, std sort on the bytes | CONFORMS (keys) | `ExternalSorter` holds `KeyedRow { sort_key: Vec<u8>, tie_key: Vec<u8>, row: Vec<ScalarValue> }` and uses `sort_unstable_by`. Per row in `PipelineSink::Sort` (sinks.rs:60-98): a full-row copy through `chunk_to_rows`, `get_scalar` per key column, `encode_prefixed_sort_key`, `key_buf.clone()` and `tie_buf.clone()`, and a ledger CAS. `Dialect::encode_sort_key` has no callers: `default_encode_sort_key` is always used. | R* |
| Sort: a long string contributes a prefix; equal prefixes settled on full values | DEVIATES | The composite key is split at a fixed 24 bytes into `sort_key` plus `tie_key`. Both are stored, so nothing is saved. The per-string prefix encoder (`encode_one_prefix`) is unused (blocking/mod.rs:74-88). | R |
| Top-k: a bounded heap over the same keys | CONFORMS | std `BinaryHeap<TopKEntry { sort_key: Vec<u8>, tie_key: Vec<u8>, seq, row: Vec<ScalarValue> }>`, capped at limit+offset. With a single numeric key a rejected row allocates nothing. With multi-column or string keys, rows allocate whether rejected or not (sort.rs:445-603; sinks.rs:124-175). | R |
| Join table: built once, then only read | CONFORMS | `HashJoinTable::seal` (join.rs:159-191) | R |
| Join table: rows stored together | DEVIATES | `HashJoinTable` holds `rows: Vec<Vec<ScalarValue>>` (one heap allocation per row), `keys: Vec<HashableKey>` (`HashableKey(Vec<ScalarValue>)`), and a separate `hashes: Vec<u64>` (join.rs:17-22). | R* |
| Join table: slot directory with a one-byte tag checked first | CONFORMS | `slots: Vec<(u8, u32)>`, linear probing, tag = `h >> 56`, then `hashes[r]`, then `keys_equal` (join.rs:183, 260-280) | R* |
| Join probe, per row | (not in plan) | Per probe row: a row `Vec` and a key `Vec`, a hits `Vec` from `probe_indices`, then per match `lrow.clone()` plus a clone of the right row. An ON filter re-clones the candidates. Output goes back through `rows_to_chunk`. | R |
| Group table: open addressing | CONFORMS | `ExternalHashGroupBy::slots: Vec<Option<usize>>`, linear probing, load factor 3/4 (group.rs:44, 183-235) | R* |
| Group table: hash stored beside each slot | DEVIATES | The hash lives in `groups[i].hash` (`GroupSlot`), so each probe step dereferences into `groups` (group.rs:26-31) | R* |
| Group rows in pages addressed by page number and offset | DEVIATES (partial) | Only member rows (`keep_members`) go into `pages: Vec<Vec<Vec<ScalarValue>>>`, addressed by `RowAddr { page_idx, row_idx }`. Keys and accumulators are owned heap values in `GroupSlot { key: HashableKey, accs: Vec<Accumulator>, member_addrs: Vec<RowAddr> }`. | R* |
| A group page is spilled and read back as it is | DEVIATES | Serialized group by group into 16 hash partitions (group.rs:350-388, 521-676) | R |
| Group per-row work | (not in plan) | General `push`: a key `Vec<ScalarValue>` plus strings on every row. CountDistinct allocates `vec![val.clone()]` on every update (acc.rs:54). `group_fast` (single str or i64 key): no key allocation on a hit, but string aggregate inputs allocate. Ungrouped Count/Sum/Avg is vectorized only on a flat, all-valid selection; otherwise per-row `get_scalar` (group_fast.rs:12-81). | R |
| Output order never depends on a hash | CONFORMS unspilled; DEVIATES once spilled | After a spill, output goes partition by partition by `(hash >> 4) & 15` (group.rs:292, 358; join_spill.rs:58, 95) | R |
| Keyed lookups as one `NeedKeys` per chunk | CONFORMS | stages.rs:180-203 | R |
| Prefetch probing not in 0.1 | CONFORMS | not built | R |

## 2.12 One-row requests

| Plan statement | Verdict | Evidence | Mark |
|---|---|---|---|
| No allocation in `prepare` on a hit | CONFORMS | `Engine::prepare_workspace` / `prepare` (engine.rs:343-393) | R* |
| No allocation in `start`, one `resume` and the drop on a hit | DEVIATES, except in the E7 shape | Allocations remain: (a) String, Bytes, List or Json parameters (`ParamValue::to_owned`); (b) string or bytes output through `emit_row`; (c) a DFV row page on the staged path (the `drain(..)` reallocation); (d) shadow sampling copies the page and the parameters (engine.rs:547-556, 917-970); (e) a Project that changes the schema rebuilds both pooled chunks (see the lent column path section). | R |
| Which API a host calls | DEVIATES | `PreparedPlan::start(&Workspace, ..)` ignores the workspace and builds a fresh scratch (E7 measured 36 allocations and 3,448 B). Zero allocation needs `start_in_workspace` plus `QueryRun::recycle_into`; a plain drop loses the scratch (engine.rs:508-521, 899-901). | R* |

## Section 5 and the Phase 6 gates

| Plan statement | Verdict | Evidence / what the code does | Mark |
|---|---|---|---|
| Every allocation charged to the ledger before it exists | DEVIATES | An estimate (`row_approx_bytes`) is charged after the row, key and Vecs exist. Uncharged: join key bytes, Vec growth, spill serialize and read buffers, `DriverScratch::buffers`, per-chunk arenas, and partitions rebuilt with `UnlimitedLedger` (join.rs:225). | R |
| Released through the same seam | CONFORMS (seam) | The amounts do not match, and cursors hold the full charge until exhausted (sort.rs:130-134, 410-415) | R |
| Kept rows held within the granted budget, then spilled | DEVIATES | No per-query grant: one engine `Ledger` plus a fixed 64 MiB `soft_spill_budget` per operator (engine.rs:119, 200). `NestJoinState`, `DistinctState`, `SetOpState` and `RankFusionState` never spill; they error (join.rs:404, 492, 561). | R |
| Spill through the effect protocol, to the host | DEVIATES | There is no spill `Step`. A synchronous `SpillStore` plug is called inside `resume`. The default `MemorySpillStore` keeps spilled bytes in RAM, uncharged (engine.rs:253-258). | R |
| Memory never above the grant (Phase 6 gate) | DEVIATES | Spilling builds a second full serialized copy, so the peak is about 2x. The k-way merge opens every run at once, each with an uncharged 256 KiB buffer. Partition read-back is unbounded (one level of 16 partitions). | R |
| Emit of a large sort or aggregate is streamed | DEVIATES | `SortMergeCursor::next_batch` and `GroupFinalizeCursor::next_batch` push every row into `scratch.buffers[buf_id]` (`Vec<Vec<ScalarValue>>`, uncharged). The next pipeline turns the whole buffer into one `DataChunk` with `rows_to_chunk` (driver/mod.rs:247-279; stages.rs:374-389). | R* |
| Top-k bounded by k | CONFORMS | sort.rs:492 | R |
| A nested result holds one page of parents and their children | DEVIATES | Holds all children | R |
| Working memory: chunk vectors plus a per-query arena from the Workspace | DEVIATES | Arenas are made per chunk with `ChunkArena::default()` (sinks.rs:62 and others), not from the `Workspace` | R |
| Combine partial aggregates or sorted runs | DEVIATES (partial) | `Accumulator::merge_from` (acc.rs:119-183, `pub(super)`) is used only to fold spilled partials back in. The k-way merge works over one operator's own runs. Neither is reachable across workers. | R |

## List 1: deviations on the document-store path, ranked by expected cost (inferred)

Shape: DFV row pages, at most 256 per page; `Project(Limit | TopK | Sort(Filter(Scan)))` and Aggregate with and without group keys; interpreter only; host sink with `emit_chunk` and `emit_row`.

1. Sort and aggregate output is fully materialized. Kept rows are owned `Vec<ScalarValue>` with a `String` per value. Finalize copies them into `scratch.buffers` and then into one unbounded `DataChunk` (2.3 row 279, 2.3 output, 2.12 chunk size).
2. Sort sink, per row: a full-row `chunk_to_rows`, `get_scalar` per key, `key_buf.clone()` plus `tie_buf.clone()`, and a shared ledger CAS (2.3 row 279; 2.9 per grant).
3. DFV1 staged decode: each surviving record is parsed twice and to the end, and text and bytes over 12 bytes are copied into the arena per value (2.3 stage order; "never copied").
4. Interpreter, per chunk: `LoadCol` deep-clones each referenced column; registers are allocated; parameters are broadcast; `PreparedParamTables` is rebuilt. Filter then Project rebuilds `scratch.chunk` and `proj_chunk` every chunk whenever the schema changes (copy table "None").
5. String, IN and LIKE predicates run as per-row loops; IN and LIKE allocate a `String` per row, LIKE also a `Vec<char>` (2.12 "one primitive per part").
6. Output through `emit_row` (chunk larger than the budget, nested output, or a sink without `emit_chunk`): `get_scalar` per value, which allocates for strings (2.3 "sagax hands the sink views").
7. Staged row path: `batch_pred_chunk.columns.drain(..)` reallocates the predicate columns every chunk, plus a second scatter copy of the survivors.
8. Top-k with a string or multi-column key allocates per row, including rejected rows.
9. Aggregates: the general group path allocates a key `Vec` per row; the ungrouped vector path needs a flat, all-valid selection; CountDistinct allocates on every update.
10. String parameters are copied on every query; scan bounds are rebuilt on every page.
11. Long internal work ignores the row budget (the in-memory sort, `topk.finish`). This costs latency, not throughput.

## List 2: deviations on the columnar path, ranked by expected cost (inferred)

Shape: lent batches of 8,192 rows; filter plus project, group-by count/sum/avg, hash inner join, full sort, top-k.

1. Hash join. Build rows are `Vec<Vec<ScalarValue>>` with separate key Vecs, hashed by rapidhash over `ScalarValue`, plus a ledger CAS per row. The probe allocates a row and a key `Vec` per row and clones both rows per match. Output chunks are unbounded. Native `KeyHash` returns wrong results (C2). Plan: rows stored together, one primitive per column.
2. Full sort. A full-row copy per row plus two key Vecs, a pointer-chasing sort over `KeyedRow`, a ledger CAS per row, and finalize into an uncharged buffer and one giant chunk.
3. Lent buffers. Fixed-width columns are copied with `extend_from_slice` for predicates. Outputs are copied twice (`load_selected_range`, then `scatter_dense_col_into`). Validity is rebuilt bit by bit per column per chunk. `scratch.chunk` and `proj_chunk` are rebuilt every chunk under Filter then Project. Rows after a mid-batch step are lost (C1).
4. Native `MultiFilter` (a scalar loop plus mask to indices) replaces the SIMD interpreter on AVX2, on f64, bool or string parts, and on more than 4 parts, at any selectivity, against the E5 ship policy. On AVX-512 with all-i64 parts, `FixedDecode` is compiled instead; it never runs on batches and takes the plan's only native slot.
5. Project. `LoadCol` clones each column per chunk. Arithmetic is SIMD only when the selection is flat and all valid, so after a filter it runs per row. Div and mixed Int64/Float64 are always per row. Arithmetic primitives take no selection.
6. Second and later filter parts use `filter_*_selected`, which is scalar on every tier. The bitmap form exists only for column vs parameter, and the bitmap or selection choice ignores the previous chunk.
7. Group-by. The general path allocates a key `Vec<ScalarValue>` per row, and the hash is not beside the slot. `group_fast` covers only one i64 or str key.
8. Top-k with multi-column or string keys allocates per row.

## List 3: needed by a fast engine; the plan neither specifies nor rejects

| Need | Closest plan text | Assessment |
|---|---|---|
| Division and remainder primitives | 2.12 "Arithmetic, comparison and selection over fixed-width vectors: A SIMD primitive"; 2.5 "Integer division, remainder ... go through checked helpers" | Arguably specified ("arithmetic") |
| Int64 to Float64 promotion inside a primitive (mixed-type compare and arithmetic) | 2.5 "Guards exist only in decode stages and typed dispatch" | Not specified |
| String equality, prefix, LIKE and IN primitives over views | 2.12 who-does-which, row 3, "One primitive per part"; 2.3 "Most comparisons end at the first 4 bytes" | Specified in intent, not by name |
| Selection-aware arithmetic and compare primitives on every tier | 2.12 "A primitive is a Rust function over whole vectors with a selection" | Specified |
| Combining per-worker partial aggregates or sorted runs when the host runs one plan on several workers | 2.9 "Run: one per query, not Send", "Placement is the host's"; Phase 6 "Lean proofs of accumulator merge laws" | Not specified. A host-driven partials-plus-merge API is open. A sagax-owned pool is rejected (below). |
| A hash function per key shape, the same in both tiers | 2.12 who-does-which, row 4, "one loop per key shape"; 2.5 "Both tiers are the same function over the same state" | Implied |
| Late materialization (keep key and row id, fetch payload columns after a join or sort) | 2.3 row 279 "Copy of kept columns, or a pinned page" | Close, not explicit |
| Runtime filter from the join build into the probe-side scan | none | Not specified |
| Partitioned (radix) join and aggregation for cache locality | 2.12 "Probing with prefetch ... not in 0.1 unless Phase 6 measures a gain" | Not specified; prefetch alone is deferred |
| Ledger grants in blocks per run, from the `Workspace` | 2.9 "Memory comes from the host's ledger in blocks" | Specified, not built |
| Kernel-class gate per input form (rows vs columns) | 2.12 "Native code is generated only for the rows above where the two columns differ"; Phase 5 "ships only where it is faster" | Implied by the gate |

### Rejected or deferred by the plan: must not be proposed

**Rejected:**
- LLVM;
- WebAssembly as the code target (wasmtime, afterburner);
- expression kernels only;
- host decodes into columns as the only contract;
- Substrait;
- one file per compiled query;
- any thread or runtime owned by sagax, which includes an internal pool for parallel scans or merges;
- a plan cache per worker;
- a second, faster native compiler in front of Cranelift (for now; E4 can reopen it);
- copy-and-patch;
- Pulley;
- tail-call dispatch;
- a varint format built for SIMD;
- a dependency on Arrow, DataFusion or Parquet crates (2.3 "sagax does not depend on Arrow's crates");
- reading a clock in kernels (2.4);
- locks, blocking calls or index writes on a worker (2.9, D9).

**Deferred:**
- probing with prefetch, unless Phase 6 measures a gain;
- racing versions of a primitive against a timer;
- running on dictionary or run-length encoded columns;
- sorting `NeedKeys` requests (E6).

## Could not determine

- **Magnitudes.** No number here is measured, and the rankings are inferred.
- Whether upstream plans project away unused columns before blocking sinks.
- Whether `ExecutableMapping::drop` can run on a worker thread.
- Whether `LoadedKernel::clone` or `LayoutRegistry::digest` allocate.
- Whether CI runs the NEON, simd128 and AVX-512 tiers, and what the Phase 3 gates (allocation counts, pinned-worker file calls, throughput per worker) report today.
- The real speed of the `LayoutDecode` and `KeyHash` kernels. E5 used a hand-written stand-in for decode and has no `KeyHash` number.
- Whether native `KeyHash` produces duplicate groups (C3), or an out-of-bounds read when a multi-column join kernel is called with one column pointer, in practice.
- Whether proofs/tla/SpillProtocol.tla and proofs/lean/SagaxProofs/AccumulatorLaws.lean match the Rust code. The Lean file does not cover the f64 `Sum` and `Avg`.
- Copy-table rows 281 to 286 (`.sgax` file, mapping, copied mode, eviction): not audited.
- How often the Project chunk rebuild fires in real plans. The mechanism is read; the frequency depends on whether the projection's output types equal the scan schema.
