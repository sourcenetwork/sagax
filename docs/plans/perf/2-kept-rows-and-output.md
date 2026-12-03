# Phases 2, 3 and 9: kept rows, output, sort and top-k, ledger grants

Read at commit 20b4791 (branch vclq/readiness), 2026-12-03. Parent: [../performance-conformance.md](../performance-conformance.md). Evidence: [../performance-conformance-audit.md](../performance-conformance-audit.md). Nothing here was built or run.

## Plan text restored

- 2.3 copy table: "Rows kept across pages (sort, group, join build) | Copy of kept columns, or a pinned page | Per kept row | A pinned regolith value keeps its whole block alive, so pinning is charged by block".
- 2.3 copy table: "Output | sagax hands the sink views. The sink writes each value once into its buffer".
- 2.4: "The sink bounds itself in bytes and can answer that it is full; the pipeline then stops at that row and returns yield". "Long internal work (a merge, a final aggregation pass) returns yield when the budget is spent." "The sink is told where a list opens and where it closes".
- 2.9: "Memory comes from the host's ledger in blocks, so the ledger is touched per grant, not per allocation." "Per page and per row it writes nothing shared."
- 2.12: "All sort keys of a row become one byte string whose plain byte order is the wanted order. The dialect supplies the encoder ... Rows are sorted by these bytes with the standard library's sort. A long string contributes a prefix, and equal prefixes are settled on the full values." "Top-k keeps a bounded heap over the same keys." "Its rows live in pages addressed by page number and offset, never by pointer, so a page can be spilled and read back as it is." "A page is worked through in chunks of at most 1,024 rows".
- 5: "Every allocation is charged to the host's ledger before it exists and released through the same seam." "Operators that keep rows hold at most their granted budget, then spill ... Top-k is bounded by k."
- Phase 6 gate: "TLA+ model of the spill protocol; Lean proofs of accumulator merge laws; memory never above the ledger's grant."

## Today

Kept rows (paths under `crates/`):
- `chunk_to_rows`, `chunk_to_rows_range` (sagax-vm/src/driver/sinks.rs:669-686): one `Vec<ScalarValue>` per row and one `String` or `Vec<u8>` per string or bytes value through `ColumnVector::get_scalar` (sagax-data/src/vector.rs:237-272). `rows_to_chunk` (sinks.rs:657) rebuilds one chunk of any size.
- Sort sink in `feed_blocking_sink_inner` (sinks.rs:61-104), per row: a full-row copy, `get_scalar` per key value, `encode_prefixed_sort_key` (blocking/mod.rs:74-88, always the default encoder; `Dialect::encode_sort_key` has no caller), `key_buf.clone()` and `tie_buf.clone()`, then `ExternalSort::push_full` (blocking/sort.rs:81-106), which charges `row_approx_bytes` through `reserve_bytes` (sort.rs:58-73) after the row exists.
- `KeyedRow { sort_key, tie_key, row }` (blocking/mod.rs:91-104): three heap blocks per row. `sort_unstable_by(KeyedRow::cmp_key)` (sort.rs:117, 143, 175) compares keys only, so rows with equal keys leave in no defined order; the reference sorts stably (sagax-plan/src/reference/mod.rs:688-730).
- Top-k (sinks.rs:105-178): with a string or multi-column key, `get_scalar` per key value for every row, rejected or not; an accepted row costs a row `Vec`, two key clones and a ledger CAS (sort.rs:529-579). A negative limit becomes 0 rows (driver/exec.rs:62-63) where the reference returns every row (reference/mod.rs:217-222): a correctness defect, reported to Phase 0 and closed by step 10 at the latest.
- Spill: `spill_current_run` (sort.rs:141-158) serializes the whole run into one uncharged `Vec<u8>`. `SpillRunReader` (sort.rs:262-321) gets a fresh `Vec<u8>` per 256 KiB from `read_spill`, then `drain` and `extend`; `deserialize_keyed_row` allocates per row; every run is open at once.
- `ExternalSort::into_cursor` (sort.rs:171-239) sorts every in-memory row in one call; `BoundedTopK::finish` (sort.rs:582-593, called at exec.rs:178-183) likewise.

Output:
- `FinalizingSort` and `FinalizingAggregate` (driver/mod.rs:247-279) fill `scratch.buffers[buf_id]: Vec<Vec<Vec<ScalarValue>>>` (driver/scratch.rs:26, uncharged) and return Yield with nothing emitted. The next pipeline reads the buffer through `DrainingBufferEmit` (mod.rs:317-353, `emit_row` per row) or `continue_stages_from` (stages.rs:374-389) with `rows_to_chunk` of the whole buffer (mod.rs:572).
- `feed_chunk_to_sink` (stages.rs:408-474) calls `emit_chunk` only when the result is not nested, the mode is `Rows` and the chunk fits the budget; `Some(n)` with n short drops the rest (C5). Otherwise `get_scalar` per value into `emit_row_buf`, then `emit_row`. A budget or Full stop mid-chunk turns the rest into owned rows for `DrainingEmit` (mod.rs:280-316).
- `RowSink` (driver/types.rs:21-41): `emit_row(&[ScalarValue])` required, `emit_chunk -> Option<usize>` optional. `emit_one_slice` (types.rs:245-263) wraps every nested row in `open_list` and `close_list`.

Ledger: one engine `Arc<dyn Ledger>`; `CappedLedger::try_reserve` is a CAS on one shared `AtomicUsize` (sagax-core/src/plugs/runtime.rs:125-160) per kept sort row, top-k row, join build row (join.rs:130) and new group (group.rs:195). `ChunkArena::alloc_bytes` allocates when its grant is refused (sagax-data/src/string_view.rs:309-328); arenas are `ChunkArena::default()` per call (sinks.rs:62, 106, 185).

Lowering: `PlanNode::Sort` and `TopK` keep every input column (sagax-vm/src/lower/mod.rs:371-426). There is no pruning pass, so in `Project(Sort(Filter(Scan)))` filter-only columns are copied into kept rows.

## Design

### Phase 9 seam: `PagePool` and `RunMemory`

```rust
// sagax-data/src/kept/pool.rs
pub struct PageBuf { words: Box<[u64]> }  // 8-byte aligned; size classes are powers of two from 4 KiB
pub struct PagePool { free: Vec<PageBuf>, charged: usize, ledger: Option<Arc<dyn Ledger>> }
pub struct RunMemory { pool: PagePool, ledger: Arc<dyn Ledger>, held: usize }  // in DriverScratch, so in the Workspace
impl RunMemory {
    pub fn take_page(&mut self, min_bytes: usize) -> Result<PageBuf>; // pool first (already charged), else try_reserve(class) then allocate
    pub fn give_page(&mut self, p: PageBuf);                         // to the pool, no ledger write
    pub fn reserve_vec<T>(&mut self, v: &mut Vec<T>, extra: usize) -> Result<()>; // charge the capacity delta, then try_reserve_exact
}
```

- Invariant P1: the pool's charge equals the bytes of every page held by the run or the pool. P2: the ledger is written only on a pool miss, once at run end (one release of the excess above the retention bound) and once at drop. P3: a store holds at most its budget (`soft_spill_budget`, per store as today), then spills; a ledger refusal spills at once.
- A Workspace first used with another ledger releases its pool to the old one (one write).
- `ChunkArena` takes its blocks from the run's pool; `alloc_bytes` is deleted, `try_alloc_bytes` stays; per-call `ChunkArena::default()` becomes a pooled arena.

### A. The kept-row store

```rust
// sagax-data/src/kept/mod.rs (pub, used by sagax-vm, not re-exported by `sagax`)
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RowAddr(u64);  // page << 16 | slot; page numbers rise with arrival and are never reused in a store
pub struct KeptStore { cols: Box<[KeptCol]>, pages: Vec<PageSlot>, rows_per_page: u16, budget: usize, held: usize }
enum PageSlot { Mem(Page), Spilled { handle: SpillHandle, len: u32 }, Released }
struct Page { buf: PageBuf, rows: u16, heap_top: u32, dead: u16 }
```

Page layout, columnar within the page, all offsets relative to the page start:
- Header: byte length, rows, column count, heap start, heap top, format tag.
- Per kept column, a region for R rows: validity (one bit per row); Int64, Float64 bits, Timestamp: one word per row; Bool: one byte; FixedVector: R x dim f32; String and Bytes: a 16-byte page view per row, identical to `StringView` when the length is 12 or less, and `{len, prefix[4], off: u32}` into the heap otherwise; Json, List, Tuple: `(off, len)` of the serialized value (`write_scalar`, blocking/mod.rs:107).
- Key slots, in sort and top-k stores only: `(off, len)` of the row's encoded key in the heap.
- Heap: variable-length bytes, growing upward.
- R is the run's chunk cap (1,024 by default). The heap size comes from the data: the first page from the long bytes of the first chunk appended, later pages from the running bytes per row; a value larger than the heap gets a page of its own size class. Every page is charged before it exists.

Operations:
- `append_selected(chunk, cols, keys, mem, addrs_out)`: per page, the rows that fit (row slots, and heap bytes from a pass over view lengths); fixed columns copied column by column for the selected positions; validity bits; short views copied as 16 bytes; long bytes copied once into the heap. Keys are encoded row by row straight into the heap through a `KeyWriter`; on overflow the page closes before that row (its long bytes become dead, at most one row) and the row restarts on a new page. Addresses go into a caller scratch slice whose capacity is charged.
- `gather(addrs, cols, out: &mut DataChunk)`: at most 1,024 addresses into a pooled chunk; fixed values copied; long views rebuilt as `StringView` over the page heap. No value byte is copied.
- `spill_page`: `write_spill(handle, words_as_bytes(&buf[..len]))`, the buffer back to the pool. `read_page`: a pooled page of the class, `read_spill_into`, header checked. `release_page`: buffer to the pool.

Safety:
- `words_as_bytes(&[u64]) -> &[u8]` and its `_mut` form use `slice::from_raw_parts(ptr.cast::<u8>(), len * 8)`: u64 has no padding, any byte is a valid u8, u8 needs alignment 1, and the length is that of an existing slice. It is the only new `unsafe` besides views.
- `StringView::from_borrowed(heap_slice)`: a `PageBuf` never reallocates, and a page stays `Mem` while any chunk gathered from it is pending: a cursor releases pages it has passed only at its next gather or when its pending output ends (`fence`). Views handed to a sink are valid for that `emit_chunk` call only, as documented on `RowSink`.
- Every `off + len` is checked against `heap_top` at gather, so a damaged spilled page is an error ("a page read back from the spill store is damaged"), never an out-of-bounds view.

Pinned page: deferred, written into STATUS.md. Pinning keeps the host's page alive past the call that lent it; `ResumeInput::Page` borrows for one call, the integration contract (2.10) has no pin or release call, and regolith's adapter (D7) exposes no block size to charge. The plan's other option, a copy of kept columns, fits every input. Revisit with D7.

Kept columns only: `PipelineSink::Sort` and `TopK` gain `keep_cols: Vec<u16>`. When the buffer's consumer is a `Project` reached through column-transparent stages (`Limit`), lowering of that `Project` narrows the producer to the columns its expressions read and remaps `LoadCol`; otherwise every column is kept. Sort key columns are not kept for the key's sake: the encoded key is in the page. The bytecode version rises, so old cache records become misses.

### B. Output

```rust
pub struct Accepted { pub rows: usize, pub status: SinkStatus }
pub trait RowSink {
    /// Views in `chunk` are valid during this call only; the sink copies what it keeps.
    fn emit_chunk(&mut self, chunk: &DataChunk) -> Result<Accepted>;
    fn open_list(&mut self) -> Result<()> { Ok(()) }
    fn close_list(&mut self) -> Result<()> { Ok(()) }
}
```

- Contract: the sink took selected positions `0..rows`; `rows` may be short only with `Full`, else `SagaxError::Protocol`; `Full` with every row means stop after them. The first `emit_chunk` of a `resume` that takes 0 rows is a protocol error ("the sink accepted no row after the host flushed it"): 2.4 has the host flush before it calls again, so this ends a yield loop.
- `emit_row` is removed. A host that wants rows iterates `DataChunk::rows()`: `RowRef::cell(i) -> Result<CellRef<'_>>` borrows (Null, Bool, Int64, Float64, Timestamp, `Str(&str)` after a UTF-8 check without copy, `Bytes(&[u8])`, `Json(&JsonValue)`, `FixedVector(&[f32])`, `Tuple(&[ScalarValue])`, `List { child, range }`). Nothing allocates inside sagax.
- One driver function, `emit_output(chunk, from, budget_left, sink)`: offers `min(active - from, budget_left)` positions. Offering fewer than all, or from a later position, sets the selection to a slice of `scratch.emit_sel` (the selection materialized once, at most 2 KiB copied into the selection's own buffer). If positions remain, `PipeStageWait::PendingOutput { chunk, from, fence }` and Yield; the next `resume` emits from there first.
- A chunk whose views point into memory the run owns (store pages, chunk arena) is kept as it is. A chunk over a host page or lent batch cannot outlive the call: its remaining positions are appended to the run's pending store (output schema, no keys) and emitted from there by gather. At most one chunk is copied per yield. The undecoded rest of a host page is Phase 1's continuation.
- `SinkMode::DocIds`: the id is column 0 (documented); `KeySink` reads columns 0 and 1.
- Nested result (last column `List<Tuple>`): per row `open_list`, `emit_chunk` of a one-row slice, `close_list`, as today but with views. Streaming children by page (2.4) is its own later item with Phase 5, since children are owned `Tuple` rows today.
- Blocking output: `scratch.buffers` is removed. Each `buf_id` holds a `KeptResult { store, order }`, order being Arrival, Sorted (`SortCursor`) or TopK (sorted entries). `PipelineSource::BlockingBuffer` gathers at most `min(chunk_cap, budget_left)` rows into a pooled chunk, runs the stages and calls `emit_output`. `FinalizingSort`, the buffer fill of `FinalizingAggregate`, `DrainingEmit`, `DrainingBufferEmit`, `rows_to_chunk` and `continue_stages_from` over rows go. Producers not yet on the store (`GroupFinalizeCursor`, Distinct, SetOp, RankFusion) append their rows into an Arrival store under the budget until Phases 4 and 5 write to the store directly.

### C. Sort and top-k on the store

```rust
// sagax-core
pub struct KeyWriter<'a> { buf: &'a mut [u8], len: usize, overflow: bool } // push, extend, written_mut(from), overflowed
fn encode_sort_key(&self, val: ParamValue<'_>, dir: SortDir, nulls: NullOrder, out: &mut KeyWriter<'_>);
// sagax-vm
#[repr(C)] struct SortEntry { p0: u64, p1: u64, key_len: u32, _pad: u32, addr: RowAddr } // 32 bytes
```

- Encoder: bytes of `default_encode_sort_key` unchanged; `max_prefix_len` and `SortKeyEncoder::encode_one_prefix` (unused) are deleted. A write past the slice sets `overflow` and is dropped; the caller takes a larger page (charged first) and encodes again. Values come from `CellRef` as `ParamValue`; `ScalarValue::as_param` serves owned values. A List-typed key column is the exception: one owned value per row through `get_scalar` (open question 5).
- `p0`, `p1`: the first 16 key bytes, big-endian, zero padded. `entry_cmp`: `(p0, p1)`; if equal, `key_len` when both are 16 or less, else the full keys from the pages; then `addr`. Addresses are unique and rise with arrival, so this is a strict total order whose ties follow arrival, which is the reference's stable sort; `sort_unstable_by` therefore returns the reference order. NULL placement and descending order are the encoder's: a 0x00 or 0xFF marker outside the body, the body complemented for Desc, so NULL placement does not depend on direction, as in the reference comparator (reference/mod.rs:702-726). The contract "byte order of `encode_sort_key` equals `compare` under dir and nulls" is written on `Dialect`.
- Ingest: per chunk, `append_selected` with keys, entries pushed through `reserve_vec`. When a `resume` that appended rows ends, the unsorted tail is sorted with `sort_unstable_by(entry_cmp)` (work bounded by the rows that call took in) and becomes a segment. With `prefix_sorted_len`, a segment also closes when the leading keys change; such segments are already in order and are concatenated without a merge.
- Finish: `SortCursor` merges segments and spilled runs with a heap that takes a comparator (`ctx_heap`, one helper shared with top-k), gathering at most `min(chunk_cap, budget_left)` rows per chunk; Yield when the budget is spent.
- Spill: when, after a page, a store passes its budget minus one page, the driver enters `SpillRun`: it merges the in-memory segments, gathers rows and keys into one run page at a time, writes each page as it is, yields on budget, then frees the in-memory pages and asks for the next page. A ledger refusal inside a page spills at once (bounded by what is held). Runs cover consecutive arrival ranges, so (key, run, position) equals (key, arrival). Merge fan-in F is the pages the budget allows minus one output page; with more runs, a budgeted cascade pass merges F runs into one. One page per run is resident, read with `read_spill_into`.
- Top-k: k = limit + offset; a negative limit means no limit (sort path with offset), as in the reference. The candidate's key is encoded into a pooled scratch page and compared with the heap's worst; equal keys reject the candidate, since its address is larger. A rejected row writes nothing, allocates nothing and touches no ledger. An accepted row is appended with its key, pushed, and the worst popped and marked dead; when dead rows exceed live rows and one page, live rows are compacted into fresh pages (amortized O(1) per accepted row; at most about 2k rows plus a page). Finish runs in-place heapsort pops counted against the budget, with Yield, then emits in order skipping `offset`.

Rejected, one line each:
- Row-wise pages: output gathers by column and would stride over whole rows; fixed-width columns could not be copied a column at a time.
- Absolute pointers in kept views: a page read back lands at another address.
- A truncated key with ties settled by comparing kept values: needs key columns kept and a second comparator that must agree with the encoder.
- One standard sort of all entries at finish: runs in one call whatever the budget (2.4).
- `std::collections::BinaryHeap`: its `Ord` cannot read the store for long keys.
- A provided `emit_row` over chunks: needs an owned value per string inside sagax, and two mutually provided methods recurse when neither is implemented.

## Formal artefacts

Gates (Justfile): `just tla` passes every green config and needs every red config to violate (exit 12 or 13); `just lean` builds with no `sorry`, `admit` or `axiom`. The `tla` recipe changes to run every `${m}_red*.cfg` and its model list gains `KeptStore`.

TLA+:
1. `proofs/tla/KeptStore.tla`, new, the Phase 6 "model of the spill protocol". It replaces `SpillProtocol.tla`, which counts rows as memory units and has no read-back charge; its `LedgerBounded`, `RowConservation` and `ZeroLeakAtDone` carry over. Constants: `Keys` (one small key per row, duplicates included, arrival order = index), `RowsPerPage`, `GrantPages`, `Budget`, `Bug` in {"none", "ChargeAfterAlloc", "DoubleRelease", "ReadTwice"}. Variables: `mem`, `spilled`, `released` (sets of pages), `pageOf`, `charged`, `held`, `runs`, `out`, `work`, `phase` in {"Ingest", "Spill", "Merge", "Done"}. Actions: `AllocPage` (charge and hold in one step; with ChargeAfterAlloc, hold first and charge in a later step), `AppendRow`, `SpillPage`, `ReadBack` (with ReadTwice the page also stays in `spilled`), `Release` (with DoubleRelease it may release a released page), `CascadeMerge`, `EmitRow` (spends `work`), `Yield`, `HostResume` (`work' = Budget`), `Finish`.
   - `ChargedCoversHeld == charged >= held`; `HeldWithinGrant == held <= GrantPages`; `PageOneState` (`mem`, `spilled`, `released` pairwise disjoint); `ReadBackExactlyOnce` (`out` repeats no row and is a prefix of `Expected`, the arrival-stable sort of the rows by `Keys`); `RowConservation`; `ZeroLeakAtDone == phase = "Done" => held = 0 /\ charged = 0 /\ out = Expected`.
   - `FinishCompletes == <>(phase = "Done")` under weak fairness of `HostResume` and the other actions.
   - Configs: `KeptStore.cfg` (Bug "none", 4 rows, keys with duplicates, `RowsPerPage = 1`, `GrantPages = 2`, `Budget = 1`, so spill and cascade both occur); `KeptStore_red_charge_after_alloc.cfg` must violate `ChargedCoversHeld`; `KeptStore_red_double_release.cfg` must violate `ChargedCoversHeld`; `KeptStore_red_read_twice.cfg` must violate `PageOneState` and `ReadBackExactlyOnce`.
   - Not modeled: pages a Workspace keeps between runs (P1 is a unit test).
2. `proofs/tla/PipelineDriver.tla`, extended: `EmitChunk` offers `c = min(rows left, stepBudget)` rows and the sink takes any `j` in `0..c`; `j < c` means Full and Yield; the next resume starts at the first row not taken; `j = 0` on the first emit after a resume leads to `Error`. Invariants: existing `RowSequenceValid` (emitted rows are exactly 1..n, no loss, no repeat) and new `DoneEmitsAll == done => Len(emitted) = MaxRows`. `Bug` gains "DropRest" (cursor advances by `c` whatever `j`, today's C5) and "RepeatRow" (cursor advances by `j - 1`): red configs `PipelineDriver_red_drop_rest.cfg` and `PipelineDriver_red_repeat.cfg`; `PipelineDriver_red.cfg` stays. `Terminates` holds under fairness of a sink that takes a row after a flush.
3. No change: `ZeroAllocExecution.tla` (scratch ownership and await boundaries; the pool lives in the scratch it models), `CacheFindOrAdd`, `CacheDiskLifecycle`, `PincDissemination`.

Lean (`proofs/lean/SagaxProofs`):
4. `SortKeyOrder.lean`, extended. `lexCmp_flip_prefixFree`: complementing two byte strings, neither a prefix of the other, reverses `lexCmp` (extends `lexCmp_flip_eq_len` to escaped strings). A per-column encoder `enc` with hypotheses `enc_order` (lexCmp of encodings equals the dialect compare) and `enc_prefixFree`; `encodeCell` (null marker, body or its complement) and `encodeRow` (concatenation). `encodeRow_eq_refCmp`: lexCmp of encoded rows equals the reference comparator, column by column, NULL placement independent of direction, Desc reversed. `entryCmp_eq_lexCmp`: the 16-byte padded prefix, then `key_len` or full bytes, equals lexCmp of full keys (from `lexCmp_split_take_drop` at k = 16). `sort_by_key_addr_eq_stable`: any sorted permutation by (key, arrival) equals the stable sort by key (uniqueness of a sorted permutation under a strict total order, proved without Mathlib). Stated plainly: that StandardDialect's encoder meets `enc_order` and `enc_prefixFree` per type is a hypothesis in Lean, checked by pbt/tests/sort_keys.rs, not proved.
5. `TopKFastGroup.lean`, extended: `topk_heap_eq_take_sort`: folding "insert when fewer than k are kept or the row is below the worst, then drop the worst" over the input, under (key, arrival), gives `take k (sort input)`; `topk_offset_eq_reference`: dropping `offset` of it equals the reference's `take limit (drop offset (sort input))`.
6. `KeptStore.lean`, new, imported from `SagaxProofs.lean`: a page as bytes with fixed regions and a heap, `append` and `gather` as functions. `gather_append_roundtrip`: gathering the returned addresses gives the appended cell values, inline and long. `gather_rebase`: the same page bytes at any base address denote the same values. `spill_readback_same_rows`: bytes written and read back unchanged denote the same rows.
7. `AccumulatorLaws.lean`: no change; no accumulator changes here (its f64 gap is Phase 5's).

## Public API changes

1. sagax-core: `Dialect::encode_sort_key(val: ParamValue<'_>, dir, nulls, out: &mut KeyWriter<'_>)`, was `(&ScalarValue, dir, nulls, max_prefix_len, &mut Vec<u8>)`; `default_encode_sort_key` likewise; new `KeyWriter`, `ScalarValue::as_param`; the encoder-equals-`compare` contract documented.
2. sagax-core: `SpillStore::read_spill_into(&self, handle, offset, out: &mut [u8]) -> Result<usize>`, provided over `read_spill`; `MemorySpillStore` implements it without allocating.
3. sagax-vm: `RowSink::emit_chunk` required, returns `Result<Accepted>`; `emit_row` removed; new `Accepted`. `MemoryRowSink`, `KeySink`, `DocIdSink` keep their fields and Full behaviour over chunks.
4. sagax-data: `DataChunk::rows`, `RowRef`, `CellRef`, `ColumnVector::cell`; `KeptStore`, `PagePool`, `RunMemory`; removed: `ChunkArena::alloc_bytes`, `SortKeyEncoder::encode_one_prefix`.
5. sagax-vm: removed `ExternalSort`, `SortMergeCursor`, `BoundedTopK`, `encode_composite_sort_key`, `encode_prefixed_sort_key`. Bytecode version rises.
6. Engine builder: `workspace_retained_bytes` (open question 3). `resume`, `Step` and `ResumeInput` do not change.

## What the host must change (defradb.rs)

- `JsonRowSink::emit_chunk` (crates/engine/query/src/sagax_bridge/exec.rs:255): return `Accepted { rows: n, status: SinkStatus::Ok }` for `Rows`, and every selected row for `TopLevelAggregate`.
- Delete `JsonRowSink::emit_row` and `render_scalar_cell`: sort, top-k and aggregate results, and chunks larger than the budget, now arrive as chunks.
- `DefraDialect` overrides no sort-key method: no change. The `resume` loop, `WORK_BUDGET` and pages of 256 documents stay. A byte bound in the sink answering Full now loses no row.

## Steps

Each step leaves the tree compiling with the gate green, and updates its formal artefact in the same step.
1. sagax-core: `KeyWriter`, the new encoder signature, `as_param`, `read_spill_into`; today's callers moved to a wrapper. pbt: overflow and retry give the one-shot bytes. Lean: step 4 of Formal artefacts.
2. sagax-data: `CellRef`, `RowRef`, `rows()`, `cell()`, with tests.
3. Phase 9 seam: `PagePool`, `RunMemory` in `DriverScratch`, retention at recycle, ledger rebinding, `ChunkArena` from the pool; replaces `alloc_bytes` and the per-call arenas in sinks.rs. Ledger-call-count test.
4. `KeptStore`: layout, `append_selected`, `gather`, `spill_page`, `read_page`, release and fence. Unit and pbt tests. Lean `KeptStore.lean`; TLA `KeptStore.tla` with its four configs and the Justfile loop (SpillProtocol stays until step 9, as `ExternalSort` still exists).
5. Output, part one: `Accepted`, `emit_output` with slicing, `PendingOutput`, the pending store; replaces the `emit_row` loop and `chunk_to_rows_range` in `feed_chunk_to_sink`, and `DrainingEmit`. For one step `emit_chunk` has a provided body over `emit_row` so every sink still compiles. TLA `PipelineDriver.tla` extension and its two red configs.
6. Output, part two: every `RowSink` in the repo moves to `emit_chunk` (tests, benches/src/lib.rs, bench sinks, sagax/src/single_doc.rs, engine.rs, benches/datafusion sinks in coordination with the agent editing that crate); `emit_row`, the provided body and `emit_one_slice` are deleted.
7. Blocking output through `KeptResult` and the gather source; every producer, the old sort and top-k included, appends into an Arrival store under the budget. Replaces `scratch.buffers`, the buffer fill of `FinalizingSort` and `FinalizingAggregate`, `DrainingBufferEmit`, `rows_to_chunk`, `continue_stages_from` over rows.
8. Lowering: `keep_cols`, remap, bytecode encode, decode and verifier, version bump.
9. Sort on the store: `SortEntry`, segments, `SortCursor`, `SpillRun`, cascade, prefix groups; replaces `ExternalSort`, `SortMergeCursor`, `KeyedRow` and its serialization, and the per-row charge. `SpillProtocol.tla` and its configs deleted; `KeptStore.tla` is the gate.
10. Top-k on the store: `ctx_heap`, rejection, compaction, budgeted finish, negative limit; replaces `BoundedTopK`. Lean `topk_heap_eq_take_sort`, `topk_offset_eq_reference`.
11. STATUS.md (pinned pages deferred, allocation exceptions, nested streaming item) and the programme's status table.

Reused later. Phase 4 (join build): `KeptStore` pages as "rows stored together", `RowAddr` in the slot directory, gather for probe output, page spill per partition, `RunMemory` (removes the CAS at join.rs:130). Phase 5 (group): stores for keys and members, fixed regions for accumulators updated in place, Arrival output by gather, page spill in place of group.rs:350-388, `RunMemory` (removes the CAS at group.rs:195). Both emit through `emit_output` and `PendingOutput`.

## Tests

Expected to fail before and pass after; each is run before the change to confirm it fails:
- `tests/tests/zero_alloc_kept_rows.rs`, counting allocator as in tests/tests/zero_alloc_hot_hit.rs: warm Workspace, DFV row pages of 256 documents with a 40-byte string column; `Project(Sort(Filter(Scan)))`, `Project(Limit(Sort(..)))` and `Project(TopK(..))` with Int64, String and (Int64, String) keys, at row budgets 1,000,000 and 7. Allocations of a 2N-row run minus an N-row run: 0 with retained pages, the page count otherwise. Top-k input where every row after the first k is rejected: 0 allocations and 0 ledger writes per rejected row. String output through `emit_chunk`: 0.
- Ledger: a counting ledger shows `try_reserve` calls per run at most pages taken plus a constant, independent of rows; peak never above the budget plus one page; nothing held after the run but the retained pool.
- Differential against `ReferenceEvaluator` (tests/tests/phase6_blocking_and_spill.rs, pbt/tests/blocking_ops.rs), order included: duplicate keys (stability; expected to fail today), NULLs first and last with Asc and Desc, strings equal in their first 16 bytes, Float64 with fractions, signed zero and NaN, multi-column keys, limit 0, negative limit (expected to fail today), offset past the end, prefix-sorted input; budgets forcing 1, 2 and more than F runs; every row budget 1..=n for small n; `MemoryRowSink::with_yield_every(j)` for j in 1..=chunk cap; a sink taking random prefixes.
- pbt/tests/kept.rs: append and gather round trip for every type; a page spilled and read back is byte-identical and gives the same rows; damaged bytes give an error, never a panic. pbt/tests/driver.rs: random prefix acceptance loses and repeats no row; 0 rows on the first emit after a flush is a protocol error. pbt/tests/sort_keys.rs: encoder byte order equals `StandardDialect::compare` under dir and nulls; `entry_cmp` equals the full-key compare.
- Builds: wasm32 (`cargo build --target wasm32-unknown-unknown -p sagax --no-default-features`) and `cargo test --no-default-features`. Proofs: `just tla`, `just lean`.

Most at risk: crates/sagax-vm/tests/vm_tests.rs (uses `ExternalSort`, `BoundedTopK` and a chunk sink), tests/tests/pbt_properties.rs:183, tests/tests/zero_alloc_hot_hit.rs, tests/tests/phase6_blocking_and_spill.rs, tests/tests/project_forwarding.rs, pbt/tests/{blocking_ops,spill,kept,sort_keys,nested,driver}.rs, every bench sink, benches/datafusion/src/sagax_side/sinks.rs, crates/sagax/src/single_doc.rs.

## Measurements

No number is predicted. Lines that should move: benches/benches/analytics_ops.rs `sort_full_50k_rows_desc`, `topk_50k_rows_limit_50_desc`, and `agg_groupby_50k_rows_1k_groups_3aggs` (output path only); workload_e2e.rs `e2e_topk_25_of_10k`, `e2e_filter_project_10k` (slicing, no `emit_row`), `e2e_groupby_sum_10k` (output), and `e2e_warm_workspace_1row_hot_hit`, which must not regress; phase0_alloc.rs allocation counts. Comparison crate: `Query::Sort` and `Query::Topk` at 1M, 10M and 100M rows (time, peak ledger bytes, spill bytes); `Query::Filter` and `Query::Groupby` to show the output path did not regress. DefraDB shape: a new workload_e2e.rs line, sort and top-k over DFV row pages of 256 documents; `e0_proxy_dfv_row_pages_100k_10pct` unchanged. Each step records allocations and ledger calls per run.

## Open questions for the operator

1. Row budget. Exact slicing copies the rest of a host-page chunk into the pending store at a yield (at most one chunk per yield); chunk granularity lets a `resume` overrun the budget by less than one chunk and copies nothing. 2.4 says "a work budget in rows". Recommended: exact.
2. Spill "through the effect protocol" (5): there is no spill step; this design keeps the synchronous `SpillStore` plug inside `resume`, as the brief asks. Recommended: a spill step becomes its own item after Phase 5; the plug stays meanwhile.
3. Pages a Workspace keeps between runs, charged while kept; without them a one-row top-k or sort allocates a page per run against the one-row gate (2.12). Recommended: keep the last run's pages up to a builder value `workspace_retained_bytes`, default 1 MiB.
4. Long string keys: the full encoded key sits in the page beside the value (key strings are held twice) so ties are settled by the dialect's own bytes. "A long string contributes a prefix" could also mean a truncated key plus a compare of full values. Recommended: full encoded key, one function decides order.
5. Allocations left after this phase: a List-typed sort key (an owned value per row), and Json, List and Tuple kept columns (serialized in the page, rebuilt as owned values at gather, as their column types are owned today). Recommended: accept, record in STATUS.md, close with a view form for nested values in the nested-results item.
