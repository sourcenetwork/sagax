# Phases 2, 3 and 9: kept rows, output, sort and top-k, ledger grants

Read at commit dd6561a (branch vclq/readiness; crates last changed at 996e6c6), 2026-12-04, and revised for the decisions of 2026-12-04 in [../../decs/performance-conformance_DECS.md](../../decs/performance-conformance_DECS.md). Parent: [../performance-conformance.md](../performance-conformance.md). Evidence: [../performance-conformance-audit.md](../performance-conformance-audit.md). Nothing here was built or run.

## Plan text restored

- 2.3 copy table: "Rows kept across pages (sort, group, join build) | Copy of kept columns, or a pinned page | Per kept row | A pinned regolith value keeps its whole block alive, so pinning is charged by block". "Output | sagax hands the sink views. The sink writes each value once into its buffer". A view holds "its length, its first 4 bytes, and then either the rest of a value of 12 bytes or less, or a pointer into the page".
- 2.4: "The sink bounds itself in bytes and can answer that it is full; the pipeline then stops at that row and returns yield". "A kernel call is bounded by one page and by a work budget in rows". "Long internal work (a merge, a final aggregation pass) returns yield when the budget is spent." "The sink is told where a list opens and where it closes".
- 2.9: "a worker thread only ever runs `prepare`, `start` and `resume`". "Nothing of its own: no thread, runtime, timer, waker or lock." "Memory comes from the host's ledger in blocks, so the ledger is touched per grant, not per allocation." "Per page and per row it writes nothing shared."
- 2.12: "All sort keys of a row become one byte string whose plain byte order is the wanted order. The dialect supplies the encoder ... Rows are sorted by these bytes with the standard library's sort. A long string contributes a prefix, and equal prefixes are settled on the full values. Bytes compared as bytes are always a total order, so no comparator can make the sort panic." "Top-k keeps a bounded heap over the same keys." "Its rows live in pages addressed by page number and offset, never by pointer". "A page is worked through in chunks of at most 1,024 rows".
- 5: "regolith allows a value up to 64 MiB". "Every allocation is charged to the host's ledger before it exists and released through the same seam." "Operators that keep rows hold at most their granted budget, then spill ... Top-k is bounded by k." Phase 6 gate: "TLA+ model of the spill protocol; Lean proofs of accumulator merge laws; memory never above the ledger's grant."

## Today

Kept rows (paths under `crates/`):
- `chunk_to_rows`, `chunk_to_rows_range` (sagax-vm/src/driver/sinks.rs:610-627): one `Vec<ScalarValue>` per row and one `String` or `Vec<u8>` per string or bytes value through `ColumnVector::get_scalar` (sagax-data/src/vector.rs:237). `rows_to_chunk` (sinks.rs:598) rebuilds one chunk of any size.
- Sort sink in `feed_blocking_sink_inner` (sinks.rs:60-103), per row: a full-row copy, `get_scalar` per key value, `encode_prefixed_sort_key` (blocking/mod.rs:74-88, always the default encoder; `Dialect::encode_sort_key` has no caller), `key_buf.clone()` and `tie_buf.clone()`, then `ExternalSort::push_full` (blocking/sort.rs:81-106), which charges `row_approx_bytes` through `reserve_bytes` (sort.rs:58-73) after the row exists. Sort keys are expressions, evaluated per chunk by `borrow_or_eval_col` (sinks.rs:63-72).
- `KeyedRow { sort_key, tie_key, row }` (blocking/mod.rs:91-104): three heap blocks per row. `sort_unstable_by(KeyedRow::cmp_key)` (sort.rs:116, 143, 175) compares keys only, so rows with equal keys leave in no defined order; the reference sorts stably (sagax-plan/src/reference/mod.rs:688-730).
- Encoder (sagax-core/src/plugs/dialect.rs:609-735): a marker (0x00 or 0xFF for NULL, 0x80 otherwise), then a type tag and body, the body complemented for Desc; strings and bytes escaped (0x00 becomes 0x00 0x01) and ended by 0x00 0x00. With `max_prefix_len` the value is cut and still ended by 0x00 0x00 (dialect.rs:720-735), so a cut value encodes like a complete shorter one. `Dialect::compare` takes owned values (dialect.rs:88-91); the reference calls it per column after NULL placement (reference/mod.rs:702-726).
- Top-k (sinks.rs:104-180): with a string or multi-column key, `get_scalar` per key value for every row, rejected or not; an accepted row costs a row `Vec`, two key clones and a ledger CAS (sort.rs:529-579). A negative limit becomes 0 rows (driver/exec.rs:61) where the reference returns every row (reference/mod.rs:218-224): a correctness defect, reported to Phase 0 and closed by step 10 at the latest.
- Spill: `spill_current_run` (sort.rs:141-158) serializes the whole run into one uncharged `Vec<u8>`. `SpillRunReader` (sort.rs:262-321) gets a fresh `Vec<u8>` per 256 KiB from `read_spill`, then `drain` and `extend`; `deserialize_keyed_row` allocates per row; every run is open at once. `SpillStore::write_spill` appends and `read_spill` reads a range (sagax-core/src/plugs/runtime.rs:212-224).
- `ExternalSort::into_cursor` (sort.rs:171-239) sorts every in-memory row in one call; `BoundedTopK::finish` (sort.rs:582-593, called at exec.rs:182) likewise.
- Long values: `StringView::from_borrowed` caps the length at `u32::MAX` with only a debug assertion (sagax-data/src/string_view.rs:71-72) and `from_arena` copies the first `u32::MAX` bytes (string_view.rs:102-103), so a longer value is silently cut in release builds. Reported to Phase 0.

Output:
- `FinalizingSort` and `FinalizingAggregate` (driver/mod.rs:247-279) fill `scratch.buffers[buf_id]: Vec<Vec<Vec<ScalarValue>>>` (driver/scratch.rs:26, uncharged) and return Yield with nothing emitted. The next pipeline reads the buffer through `DrainingBufferEmit` (mod.rs:317-353, `emit_row` per row) or `continue_stages_from` (stages.rs:374-389, `rows_to_chunk` of the whole buffer, called at mod.rs:572-575).
- `feed_chunk_to_sink` (stages.rs:408-490) calls `emit_chunk` only when the result is not nested, the mode is `Rows` and the chunk fits the budget; a short `Some(n)` keeps the rest as owned rows for `DrainingEmit` (phase 0, stages.rs:435-446). Otherwise `get_scalar` per value into `emit_row_buf`, then `emit_row`; a budget or Full stop turns the rest into owned rows (`chunk_to_rows_range`) for `DrainingEmit` (mod.rs:280-316).
- `RowSink` (driver/types.rs:21-41): `emit_row(&[ScalarValue])` required, `emit_chunk -> Option<usize>` optional. `emit_one_slice` (types.rs:247-265) wraps every nested row in `open_list` and `close_list`.

Ledger: one engine `Arc<dyn Ledger>`; `CappedLedger::try_reserve` is a CAS on one shared `AtomicUsize` (sagax-core/src/plugs/runtime.rs:125-160) per kept sort row, top-k row, join build row (blocking/join.rs:105-106) and new group (blocking/group.rs:170-171). `ChunkArena::alloc_bytes` allocates when its grant is refused (sagax-data/src/string_view.rs:308-328); arenas are `ChunkArena::default()` per call (sinks.rs:61, 105, 187).

Lowering: `PlanNode::Sort` and `TopK` keep every input column (sagax-vm/src/lower/mod.rs:371-426). There is no pruning pass, so in `Project(Sort(Filter(Scan)))` filter-only columns are copied into kept rows.

## Design

### Phase 9 seam: `PagePool` and `RunMemory`

```rust
// sagax-data/src/kept/pool.rs
pub struct PageBuf { words: Box<[u64]> }  // 8-byte aligned; size classes are powers of two from 4 KiB to PAGE_MAX
pub struct PagePool { free: Vec<PageBuf>, charged: usize, ledger: Option<Arc<dyn Ledger>> }
pub struct RunMemory { pool: PagePool, ledger: Arc<dyn Ledger>, held: usize }  // in DriverScratch, so in the Workspace
impl RunMemory {
    pub fn take_page(&mut self, min_bytes: usize) -> Result<PageBuf>; // pool first (already charged), else try_reserve(class) then allocate
    pub fn take_exact(&mut self, bytes: usize) -> Result<PageBuf>;    // one large value (A): try_reserve(bytes rounded to 8), never pooled
    pub fn give_page(&mut self, p: PageBuf);                         // to the pool, no ledger write; an exact buffer is released instead
    pub fn reserve_vec<T>(&mut self, v: &mut Vec<T>, extra: usize) -> Result<()>; // charge the capacity delta, then try_reserve_exact
}
```

- Invariant P1: the pool's charge equals the bytes of every page held by the run or the pool. P2: the ledger is written only on a pool miss, per large value, once at run end (one release of the excess above `workspace_retained_bytes`) and once at drop. P3: a store holds at most its budget (`soft_spill_budget`, per store as today), then spills; a ledger refusal spills at once.
- `PAGE_MAX` is 1 MiB to start, a constant set by the sweep in Measurements. A Workspace first used with another ledger releases its pool to the old one (one write). `ChunkArena` takes its blocks from the run's pool; `alloc_bytes` is deleted, `try_alloc_bytes` stays; per-call `ChunkArena::default()` becomes a pooled arena.

### A. The kept-row store

```rust
// sagax-data/src/kept/mod.rs (pub, used by sagax-vm and the `sagax` part API, not re-exported by `sagax`)
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RowAddr(u64);  // page << 16 | slot; page numbers rise with arrival and are never reused in a store
pub struct KeptStore { cols: Box<[KeptCol]>, pages: Vec<PageSlot>, larges: Vec<LargeSlot>, rows_per_page: u16, budget: usize, held: usize }
enum PageSlot { Mem(Page), Spilled { handle: SpillHandle, len: u32 }, Released }
struct Page { buf: PageBuf, rows: u16, heap_top: u32, dead: u16 }
struct LargeSlot { len: u32, mem: Option<PageBuf>, spilled: Option<(SpillHandle, u64)> }
```

Page layout, columnar within the page, all offsets relative to the page start:
- Header: byte length, rows, column count, heap start, heap top, format tag.
- Per kept column, a region for R rows: validity (one bit per row); Int64, Float64 bits, Timestamp: one word per row; Bool: one byte; FixedVector: R x dim f32; String and Bytes: a 16-byte page view per row, identical to `StringView` when the length is 12 or less, and `{len, prefix[4], loc: u32}` otherwise, where `loc` below 2^31 is a heap offset and with the top bit set its low 31 bits index `larges`; Json, List, Tuple: `(off, len)` of the serialized value (`write_scalar`, blocking/mod.rs:107), or a large index.
- Key slots, in sort and top-k stores only: `(off: u32, len: u16, cut: u16)` of the row's encoded key in the heap (C).
- Heap: variable-length bytes, growing upward. R is the run's chunk cap (1,024 by default). The heap size comes from the data: the first page from the long bytes of the first chunk appended, later pages from the running bytes per row. Every page is charged before it exists.

Large values. A value longer than `PAGE_MAX / 4` is stored out of line, so no single value fills a page and a page write stays bounded by `PAGE_MAX`:
- Ingest: one copy from the input into `take_exact(len)` when the store's budget can hold it; otherwise the store spills its in-memory segments first (C), and a value larger than the whole budget is written from the borrowed input straight to the store's large-value spill handle (one `write_spill`, no sagax buffer) and its row closes a one-row run of its own. So an in-memory page never refers to a value that is only in spill.
- Spill: a page's in-memory large values are written once and their buffers released; the slot keeps `(handle, offset)`. A cascade merge copies the view, never the value. Read back (a comparison in a merge, or an output gather): whole, into `take_exact`, charged first; it keeps its spill copy, so evicting it again writes nothing. Output gives the sink a view over it for that `emit_chunk` call (2.3: the sink gets the whole value). What is copied: one copy at ingest or one spill write, at most one spill write in all, one read back per eviction, and the sink's own copy. A sort, merge or cascade never copies the value.
- Limits that remain: a value is at most `u32::MAX` bytes (the view's length, 2.3); a longer value at append returns "a value longer than 4 GiB cannot be kept by this query" instead of today's silent cut. At most 2^31 large values per store, pages below 2 GiB (`loc`), 65,536 rows per page (`RowAddr` slot), key length below 64 KiB (C). Spill offsets are 64-bit.

Operations:
- `append_selected(chunk, cols, keys, mem, addrs_out)`: per page, the rows that fit (row slots, heap bytes from a pass over view lengths, and the key bound of C per row); fixed columns copied column by column for the selected positions; validity bits; short views copied as 16 bytes; long bytes copied once into the heap or `larges`. Keys are encoded row by row straight into the reserved heap space (C), so there is no overflow and no retry. Addresses go into a caller scratch slice whose capacity is charged.
- `gather(addrs, cols, out: &mut DataChunk)`: at most 1,024 addresses into a pooled chunk; fixed values copied; long views rebuilt as `StringView` over the page heap or a large value. No value byte is copied. `cell(addr, col) -> CellRef<'_>`: one borrowed value, for the comparator of C.
- `spill_page`: `write_spill(handle, words_as_bytes(&buf[..len]))`, the buffer back to the pool. `read_page`: a pooled page of the class, `read_spill_into`, header checked, string bytes checked as UTF-8 once per page. `release_page`: buffer to the pool.

Safety:
- `words_as_bytes(&[u64]) -> &[u8]` and its `_mut` form use `slice::from_raw_parts(ptr.cast::<u8>(), len * 8)`: u64 has no padding, any byte is a valid u8, u8 needs alignment 1, and the length is that of an existing slice. Every `off + len` is checked against `heap_top` at gather, so a damaged spilled page is an error ("a page read back from the spill store is damaged"), never an out-of-bounds view.
- `StringView::from_borrowed(heap_slice)`: a `PageBuf` never reallocates, and a page or large value stays in memory while any chunk gathered from it is held: a cursor releases what it has passed only at its next gather or when its held chunk is emitted (`fence`). Views handed to a sink are valid for that `emit_chunk` call only, as documented on `RowSink`. `cell` on a String column uses `str::from_utf8_unchecked`: page bytes are written by `append_selected` from input checked as UTF-8 (phase 1) or checked at `read_page`, and afterwards only by `set_fixed`, `region_mut` and `overwrite_bytes`; `overwrite_bytes` writes bytes checked as UTF-8 for a String column and runs only while no chunk gathered from that page is held.

Pinned page: deferred, written into STATUS.md, reconsidered for large values (open question 3). A pin keeps the host's page alive past the `NeedPage` that ends the host's duty (phase 1 contract), which is the "run that keeps pointers" the operator turned down for continuation; 2.10 has no pin or release call; regolith's adapter (D7) exposes no block size to charge. The copy, or the write straight to spill, serves every input.

Kept columns: `PipelineSink::Sort` and `TopK` gain `keep_cols: Vec<u16>`. When the buffer's consumer is a `Project` reached through column-transparent stages (`Limit`), lowering of that `Project` narrows the producer to the columns its expressions read and remaps `LoadCol`; otherwise every column is kept. Sort key values are kept from the first key whose encoding can be cut (C) onward: a key that is a column reference keeps that column even if no output reads it; a computed key becomes a hidden kept column. Fixed-width keys before it are never read back. The bytecode version rises, so old cache records become misses.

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
- One driver function, `emit_output(chunk, held: &mut HeldChunk, sink) -> Result<Emitted>`, `Emitted` being `All` or `Stopped`. It offers the selected positions from `held.emit_pos` to the end; from a later position it sets the selection to a slice of `scratch.emit_sel` (materialized once per chunk, at most 2 KiB). It adds `rows` to `emit_pos`; `Full` with rows left is `Stopped`, and the driver returns Yield.
- Budget (phase 1 "Work budget", decision of 2026-12-03): one unit per row admitted from an input or gathered from a store, charged at admission; a chunk is admitted or gathered only while `budget_left > 0`, up to the chunk cap, so a call does at most `budget + chunk_cap - 1` rows of work. Emission charges nothing and never slices a chunk for the budget; only `Full` stops at a row.
- Where a stopped chunk waits; nothing is copied in either case, so the pending store of the earlier draft is gone:

| Chunk's views point into | Held by | On the next `resume` |
|---|---|---|
| A host page or lent batch | Phase 1's `HeldChunk` (slot, `emit_pos`) in `InputCursor` | The host passes the same input again; lent columns are rebound from the verified input; emission goes on from `emit_pos` |
| Run-owned memory: store pages and large values (gather), the chunk arena, owned inputs moved into the run (`DecodedRows`, `Keys`, `HostColumns`) | The same `HeldChunk` in `PipeStageWait::PendingOutput`, with the page fence | Emission goes on from `emit_pos` before anything else |
| Both: a join output whose probe columns are views into a host page or lent batch and whose build columns are views into store pages | The input's `HeldChunk` with the page fence | The host passes the same input again; emission goes on from `emit_pos` |

- `SinkMode::DocIds`: the id is column 0 (documented); `KeySink` reads columns 0 and 1. Nested result (last column `List<Tuple>`): per row `open_list`, `emit_chunk` of a one-row slice, `close_list`, as today but with views; a stop is at a row of the held chunk. Streaming children by page (2.4) is its own later item with Phase 5, since children are owned `Tuple` rows today.
- Blocking output: `scratch.buffers` is removed. Each `buf_id` holds a `KeptResult { store, order }`, order being Arrival, Sorted (`SortCursor`) or TopK (sorted entries). `PipelineSource::BlockingBuffer` gathers a chunk into a pooled chunk while the budget lasts, runs the stages and calls `emit_output`. `FinalizingSort`, the buffer fill of `FinalizingAggregate`, `DrainingEmit`, `DrainingBufferEmit`, `rows_to_chunk` and `continue_stages_from` over rows go. Producers not yet on the store (`GroupFinalizeCursor`, Distinct, SetOp, RankFusion) append their rows into an Arrival store under the budget until Phases 4 and 5 write to the store directly.

### C. Sort keys, sort and top-k on the store

```rust
// sagax-core
pub struct KeyWriter<'a> { buf: &'a mut [u8], len: usize, seg_end: usize, cut: bool } // begin_segment(width), push, extend, is_full, written_mut(from)
fn encode_sort_key(&self, val: ParamValue<'_>, dir: SortDir, nulls: NullOrder, out: &mut KeyWriter<'_>); // Dialect
fn compare(&self, a: ParamValue<'_>, b: ParamValue<'_>) -> Ordering;                                       // Dialect, was owned
pub fn sort_cmp_column(d: &dyn Dialect, dir: SortDir, nulls: NullOrder, a: ParamValue<'_>, b: ParamValue<'_>) -> Ordering;
// sagax-vm
#[repr(C)] struct SortEntry { p0: u64, p1: u64, addr: RowAddr, key_off: u32, key_len: u16, cut: u16 } // 32 bytes; cut = u16::MAX when none
```

Key. Per key column, a segment: the marker (0x00 or 0xFF for NULL, 0x80 otherwise, never complemented), then the dialect's encoded body, complemented for Desc, of which at most `W` bytes are written. A body longer than `W` is cut there, for every type: the writer drops the rest and sets `cut`, and an encoder stops as soon as `is_full` (the default one does), so a 512 MiB value costs `W` bytes of work, not its length. The key ends after the first cut segment; later columns are not encoded and `cut` records that column. A key is therefore at most `ncols x (1 + W)` bytes whatever the values; a Bool, Int64, Float64 or Timestamp body never reaches `W` (the longest, a Float64 with a fraction, is 18 bytes, dialect.rs:650-653, 737-762), while a long FixedVector is cut like a string. The 0x00 0x00 terminator and escaping of today stay; `max_prefix_len` and `SortKeyEncoder::encode_one_prefix` are deleted.

Width. `W = KEY_PREFIX_BYTES`, one constant for every column, 32 to start and set by the sweep in Measurements. It is fixed, not chosen from the data, because every entry of a run, its spilled runs and other workers' parts compare against each other and must use one width chosen before the first row; the order is correct for every `W >= 1` (Lean below), so the width only trades key bytes against full-value comparisons; and a constant gives the bound that lets keys be written into reserved page space. Choosing it per plan from the run's counts (2.12) is open question 4.

Comparator, one function for sort, merge and top-k:

```rust
fn key_cmp<A: Cells, B: Cells<Error = A::Error>>(a: &KeyRef<'_, A>, b: &KeyRef<'_, B>, cx: &KeyCx<'_>) -> Result<Ordering, A::Error> {
    let o = (a.p0, a.p1).cmp(&(b.p0, b.p1)); if o != Equal { return Ok(o) } // 1. first 16 key bytes, big-endian, zero padded
    if a.key_len > 16 || b.key_len > 16 {                                     // 2. key bytes after the first 16, in the page heaps
        let o = a.tail().cmp(b.tail()); if o != Equal { return Ok(o) } }
    let o = a.cut.cmp(&b.cut); if o != Equal { return Ok(o) }                 // 3. never decides when the encoder meets its contract
    for c in a.cut as usize..cx.keys.len() {                                  // 4. full values from the cut column on (none if NO_CUT = u16::MAX)
        let (dir, nulls) = cx.keys[c];
        let o = sort_cmp_column(cx.dialect, dir, nulls, a.cell(c)?, b.cell(c)?); if o != Equal { return Ok(o) } }
    Ok(a.order.cmp(&b.order))                                                 // 5. (part, RowAddr): arrival
}
```

- Cost with no long values: step 1 is two word compares on the entries; step 2 runs only when the first 16 key bytes are equal and a key is longer than 16, one `memcmp` of at most the key bound per side; no value is read. Step 4 runs only when two values of one column are both longer than `W` and agree on their first `W` encoded bytes.
- Which function decides: where the key bytes differ, the encoder; where they are equal and cut, `sort_cmp_column`, which is the reference's per-column body (reference/mod.rs:702-726) moved to sagax-core and called by the reference evaluator too, so the tie path and the reference are one function. The bytes agree with it because a cut body is a prefix of a prefix-free encoding: two cut bodies that differ, differ where the full bodies differ, and a complete body can never equal the first `W` bytes of a longer one (Lean `cut_cmp`, `keyCmp_eq_refCmp`, from the hypotheses `enc_order` and `enc_prefixFree`). That StandardDialect meets the hypotheses is tested (pbt/tests/sort_keys.rs), not proved. A dialect that overrides `encode_sort_key` or `compare` must keep both (documented on `Dialect`).
- Why it cannot panic: (p0, p1, tail, cut, columns from the cut, order) is a lexicographic product, a total order whenever `compare` is a total preorder, whatever the encoder writes (Lean `keyCmp_total`). The reference already requires that of `compare`. A disagreeing encoder gives a wrong order that the contract test catches, never a panic of the standard sort.
- `Cells` for rows in in-memory pages and for a top-k candidate's input chunk has `Error = Infallible` (no in-memory page refers to a value only in spill, A), so the standard sort gets an infallible instance of the same function; for a merge it reads spilled large values and returns `Result`. A cut Json or List key reads its owned form (decision Q5).

Ingest: per chunk, `append_selected` with keys and entries pushed through `reserve_vec`. When a `resume` that appended rows ends, the unsorted tail is sorted with `sort_unstable_by(key_cmp)` (work bounded by the rows that call took in) and becomes a segment. With `prefix_sorted_len`, a segment also closes when the leading keys change: the writer keeps the byte length of the first `prefix_sorted_len` segments of the previous row, and the change test is `key_cmp` over those columns; such segments are already in order and are concatenated without a merge.

Finish: `SortCursor` merges segments and spilled runs with a heap that takes a fallible comparator (`ctx_heap`, one helper shared with top-k and D), gathering a chunk while the budget lasts; Yield when it is spent.

Spill: when, after a page, a store passes its budget minus one page, the driver enters `SpillRun`: it merges the in-memory segments, gathers rows, key slots and key bytes into one run page at a time, writes each page as it is, yields on budget (gathered rows count as read back), then frees the in-memory pages and asks for the next page. A ledger refusal inside a page spills at once (bounded by what is held). Runs cover consecutive arrival ranges, so (key, run, position) equals (key, arrival). Merge fan-in F is the pages the budget allows minus one output page; with more runs, a budgeted cascade pass merges F runs into one. One page per run is resident, read with `read_spill_into`; entries are rebuilt from its key slots.

Large values in a comparison: in memory they are compared in place. A spilled one is read back whole when step 4 first needs it (A); if the grant cannot hold it after the run has spilled what it holds, the run returns "a sort value of N bytes does not fit in the memory granted to this query" (open question 1 removes this for strings and bytes). Time is not bounded by the budget: 2.4 counts rows, and a comparison inside the standard sort cannot yield, so one comparison costs up to the shorter value's length and a call's sort of the r rows it admitted makes O(r log r) of them. Open question 2.

Top-k: k = limit + offset; a negative limit means no limit (sort path with offset), as in the reference. The candidate's key is encoded into a scratch slice of the key bound, taken once per run, and compared by `key_cmp` with the heap's worst, the candidate's cells read from the input chunk; equal keys and values reject the candidate, since its order is larger. A single fixed-width key under a dialect that declares engine order is rejected in registers by comparing its rank with the cached rank of the heap's worst key, before any key byte is written, and step 10 keeps this test on the store. A rejected row writes nothing, allocates nothing and touches no ledger. An accepted row is appended with its key, pushed, and the worst popped and marked dead; when dead rows exceed live rows and one page, live rows are compacted into fresh pages (amortized O(1) per accepted row; at most about 2k rows plus a page). Finish runs in-place heapsort pops counted against the budget, with Yield, then emits in order skipping `offset`.

### D. Merge across workers

The host may run one plan on several workers, each over its own share of the input, and merge their results on one worker it chooses. sagax starts no thread, takes no lock and writes nothing shared for it (2.9); the worker calls are `start` and `resume`, plus one consuming accessor.

```rust
// sagax
pub struct Part<'e> { engine: &'e Engine, key: PartKey, kind: PartKind, store: KeptStore, order: PartOrder, charged: usize }
// Send, not Sync. PartKey: the plan record's key and a 64-bit hash of the arguments. PartKind: Sorted or TopK (Groups with phase 5).
impl<'e> PreparedPlan<'e> {
    pub fn start_part<'p>(&mut self, ws: &mut Workspace, params: &'p [ParamValue<'p>]) -> Result<QueryRun<'e, 'p>>;
    pub fn start_merge<'p>(&mut self, ws: &mut Workspace, params: &'p [ParamValue<'p>], parts: impl IntoIterator<Item = Part<'e>>) -> Result<QueryRun<'e, 'p>>;
}
impl<'e, 'p> QueryRun<'e, 'p> { pub fn into_part(self) -> Result<Part<'e>>; }
```

- What a worker hands over: a run started with `start_part` runs every pipeline up to the plan's last sort or top-k and returns `Done` without running the output pipeline; `into_part` moves out the `KeptResult`: its pages, large values, sorted segments (entries) and spilled runs, and sorts nothing more. Before `Done` it returns `Protocol` ("the run has not finished its part"). A plan whose last boundary is a group, Distinct or SetOp gets parts with phase 5's partial aggregates; until then `start_part` returns "merging this plan across workers needs grouped parts, which are not built yet", recorded in STATUS.md. A plan with no such boundary needs no merge: the host concatenates the outputs.
- Ownership and ledger: the `Part` owns its pages and buffers, still charged to the engine's ledger by the worker that took them; `into_part` moves them out of that worker's `RunMemory` without a ledger write (its `held` falls, the Part's `charged` rises), and pages the result does not use stay in that Workspace's pool. Spilled runs are handles in the engine's `SpillStore` (`Send + Sync`), owned by the Part. `&'e Engine` is a borrow, so a Part writes no reference count. Dropping a Part releases `charged` in one ledger call and drops its handles.
- Hand-over: the host moves the Part to the merging worker by its own means. Pages hold offsets, never pointers (2.12), so they move as they are. `start_merge` checks that every part comes from this engine, this plan and the same arguments, else `Protocol` ("the parts come from different plans or arguments"); this is a misuse check, not a security boundary. It adopts the parts' pages and buffers into its `RunMemory` (its `held` rises, no ledger write); if they pass its budget, it spills segments first as one run would.
- Merge and output: the merge run is an ordinary run. Its source is a `SortCursor` over every part's segments and runs with `key_cmp`, `order` being (position of the part in `parts`, `RowAddr`), so ties follow the order the host passes the parts in, which equals the reference's stable sort over the workers' inputs concatenated in that order. Top-k parts hold at most k rows each, ordered by budgeted heapsort pops as in C; the merge takes the first k and skips `offset`. Each `resume` gathers chunks while the budget lasts, runs the plan's output pipeline (Limit, Project), emits through `emit_output`, and returns Yield on budget or `Full` (the held chunk is run-owned, B) and `Done` at the end. Fan-in above F cascades as in C, with Yield.
- Phase 5 seam: `PartKind::Groups` carries group pages with accumulators, merged by the functions whose laws `AccumulatorLaws.lean` states; the same `Part`, `start_part`, `into_part` and `start_merge` carry it.

### Rejected

- The full encoded key beside the value (this spec's earlier draft): the key grows with the value, so a 512 MiB value is held twice and no key bound exists; rejected by the operator on 2026-12-04 ("Prefix, then full values"). Encoding later columns after a cut one, with a flag: the comparator would have to find inside the bytes where the cut column ends, a second parser of the encoding that must agree with the encoder.
- Settling ties by running the encoder over the full values: the encoder takes whole values and a dialect's encoder cannot be resumed over windows; `sort_cmp_column` is the function the reference already uses. A prefix width chosen from the run's data: one width must hold for every entry, run and part before the first row.
- Power-of-two classes for large values: up to twice the value held and charged. A run-owned copy of a stopped host-page chunk (the earlier pending store): the host passes the page again (operator, 2026-12-04).
- Row-wise pages: output gathers by column and would stride over whole rows. Absolute pointers in kept views: a page read back or handed to another worker lands at another address.
- One standard sort of all entries at finish: runs in one call whatever the budget (2.4). `std::collections::BinaryHeap`: its `Ord` can neither read the store nor fail. A provided `emit_row` over chunks: needs an owned value per string inside sagax, and two mutually provided methods recurse when neither is implemented.

## Formal artefacts

Gates (Justfile): `just tla` passes every green config and needs every red config to violate (exit 12 or 13); `just lean` builds with no `sorry`, `admit` or `axiom`. The `tla` recipe runs every `${m}_red*.cfg` (phase 1) and its model list gains `KeptStore` and `PartMerge`.

TLA+:
1. `proofs/tla/KeptStore.tla`, new, the Phase 6 "model of the spill protocol". It replaces `SpillProtocol.tla`, which counts rows as memory units and has no read-back charge; its `LedgerBounded`, `RowConservation` and `ZeroLeakAtDone` carry over. Constants: `Keys` (one small key per row, duplicates included, arrival order = index), `Large` (rows whose value is large), `RowsPerPage`, `GrantPages`, `Budget`, `Bug` in {"none", "ChargeAfterAlloc", "DoubleRelease", "ReadTwice", "RewriteLarge"}. Variables: `mem`, `spilled`, `released` (sets of pages), `largeSpilled`, `largeWrites`, `pageOf`, `charged`, `held`, `runs`, `out`, `work`, `phase` in {"Ingest", "Spill", "Merge", "Done"}. Actions: `AllocPage` (charge and hold in one step; with ChargeAfterAlloc, hold first and charge later), `AppendRow`, `SpillPage` (writes its large values once; with RewriteLarge a cascade writes them again), `ReadBack` (with ReadTwice the page also stays in `spilled`), `Release` (with DoubleRelease it may release a released page), `CascadeMerge`, `EmitRow` (spends `work`), `Yield`, `HostResume` (`work' = Budget`), `Finish`. Invariants: `ChargedCoversHeld == charged >= held`; `HeldWithinGrant == held <= GrantPages`; `PageOneState`; `ReadBackExactlyOnce` (`out` repeats no row and is a prefix of `Expected`, the arrival-stable sort by `Keys`); `RowConservation`; `LargeWrittenOnce == \A v : largeWrites[v] <= 1`; `ZeroLeakAtDone == phase = "Done" => held = 0 /\ charged = 0 /\ out = Expected`. `FinishCompletes == <>(phase = "Done")` under weak fairness. Configs: `KeptStore.cfg` (Bug "none", 4 rows, keys with duplicates, one large, `RowsPerPage = 1`, `GrantPages = 2`, `Budget = 1`, so spill and cascade both occur); red configs `_charge_after_alloc` and `_double_release` violate `ChargedCoversHeld`, `_read_twice` violates `PageOneState` and `ReadBackExactlyOnce`, `_rewrite_large` violates `LargeWrittenOnce`. Not modeled: pages a Workspace keeps between runs (P1 is a unit test).
2. `proofs/tla/PipelineDriver.tla`, on top of phase 1's extension (held chunk, admission budget): `EmitChunk` offers the held chunk's rows from `emitPos` and the sink takes any `j` in `0..c`; `j < c` means Full and Yield with `emitPos' = emitPos + j`; `j = 0` on the first emit after a resume leads to `Error`; a chunk gathered from a store is held with `origin = "Run"` and needs no host page. New `DoneEmitsAll`. `Bug` gains "DropUnaccepted" (cursor advances by `c` whatever `j`, today's C5 before phase 0) and "RepeatAccepted" (advances by `j - 1`), red configs that violate phase 1's `ExactlyOnceInOrder`.
3. `proofs/tla/PartMerge.tla`, new: workers own charged pages; actions `TakePage(w)`, `IntoPart(w)`, `HandOver(w, m)`, `Adopt(m)`, `Release`, `DropPart`, `MergeEmit`. Invariants: `ChargeConserved` (ledger use equals the pages owned by workers, parts in flight and the merge run), `OneOwner` (a page has exactly one owner), `ZeroLeakAtDone`. Red configs: `_double_release` (a Part's drop also releases adopted pages) and `_charge_twice` (adopt charges again) violate `ChargeConserved`.
4. No change: `ZeroAllocExecution.tla` (the pool lives in the scratch it models), `CacheFindOrAdd`, `CacheDiskLifecycle`, `PincDissemination`.

Lean (`proofs/lean/SagaxProofs`):
5. `SortKeyOrder.lean`, extended. `lexCmp_flip_prefixFree` (complementing two byte strings, neither a prefix of the other, reverses `lexCmp`). A per-column encoder `enc` with hypotheses `enc_order` (lexCmp of encodings equals the per-column compare) and `enc_prefixFree`; `segment W v` (marker, body cut to `W` bytes, complemented for Desc); `encodeKey W row` (segments up to and including the first cut one) and `cutOf W row`. `cut_cmp`: for prefix-free `x y` and `W >= 1`, if `take W x != take W y` then `lexCmp (take W x) (take W y) = lexCmp x y`, and if equal then `x = y` or both are longer than `W`. `cut_eq_of_key_eq`. `keyCmp W` (lexCmp of keys, then cut, then the reference compare of columns from the cut) with `keyCmp_eq_refCmp`: for multi-column rows and every `W >= 1`, `keyCmp W r s = refCmp r s`, NULL placement independent of direction, Desc reversed. `entryCmp_eq_keyCmp`: the 16-byte padded prefix, then the tail, equals lexCmp of keys (from `lexCmp_split_take_drop` at 16 and prefix-free keys). `keyCmp_total`: if the per-column compare is a total preorder, the comparator with arrival is a strict total order, with no hypothesis on `enc`. `sort_by_key_addr_eq_stable` (no Mathlib). `merge_parts_eq_stable_sort`: merging lists each sorted by (key, addr) under (key, part, addr) equals the stable sort of their concatenation. That StandardDialect's encoder meets `enc_order` and `enc_prefixFree` per type stays a hypothesis, tested in pbt.
6. `TopKFastGroup.lean`, extended: `topk_heap_eq_take_sort`; `topk_offset_eq_reference` (dropping `offset` equals the reference's `take limit (drop offset (sort input))`); `topk_parts_eq`: `take k (merge (map (take k . sort) parts)) = take k (sort (concat parts))`.
7. `KeptStore.lean`, new: a page as bytes with fixed regions and a heap, `append` and `gather` as functions. `gather_append_roundtrip` (inline, long and large values); `gather_rebase` (the same page bytes at any base address denote the same values); `spill_readback_same_rows`.
8. `AccumulatorLaws.lean`: no change; phase 5's grouped parts rest on it.

## Public API changes

1. sagax-core: `Dialect::encode_sort_key(val: ParamValue<'_>, dir, nulls, out: &mut KeyWriter<'_>)`, was `(&ScalarValue, dir, nulls, max_prefix_len, &mut Vec<u8>)`; `default_encode_sort_key` likewise; `Dialect::compare(ParamValue<'_>, ParamValue<'_>)`, was owned; new `KeyWriter`, `sort_cmp_column`, `ParamValue::total_cmp` (`ScalarValue::total_cmp` calls it), `ScalarValue::as_param`. Documented on `Dialect`: `compare` is a total preorder; the encoding is prefix-free and its byte order equals `sort_cmp_column`; the encoder stops when the writer is full.
2. sagax-core: `SpillStore::read_spill_into(&self, handle, offset, out: &mut [u8]) -> Result<usize>`, provided over `read_spill`; `MemorySpillStore` implements it without allocating.
3. sagax-vm: `RowSink::emit_chunk` required, returns `Result<Accepted>`; `emit_row` removed; new `Accepted`. `MemoryRowSink`, `KeySink`, `DocIdSink` keep their fields and Full behaviour over chunks.
4. sagax-data: `DataChunk::rows`, `RowRef`, `CellRef`, `ColumnVector::cell`; `KeptStore`, `PagePool`, `RunMemory`; removed: `ChunkArena::alloc_bytes`, `SortKeyEncoder::encode_one_prefix`. sagax-vm: removed `ExternalSort`, `SortMergeCursor`, `BoundedTopK`, `encode_composite_sort_key`, `encode_prefixed_sort_key`. Bytecode version rises.
5. sagax: `Part`, `PreparedPlan::start_part`, `PreparedPlan::start_merge`, `QueryRun::into_part` (D). Builder: `workspace_retained_bytes`, default 1 MiB. `resume`, `Step` and `ResumeInput` do not change.

## What the host must change (defradb.rs)

- `JsonRowSink::emit_chunk` (crates/engine/query/src/sagax_bridge/exec.rs:255): return `Accepted { rows: n, status: SinkStatus::Ok }` for `Rows`, and every selected row for `TopLevelAggregate`. Delete `JsonRowSink::emit_row` and `render_scalar_cell`.
- `DefraDialect` overrides no sort-key method (as read for the earlier draft); if it overrides `compare`, its signature takes borrowed values (not re-read for this revision: unverified). The `resume` loop, `WORK_BUDGET` and pages of 256 documents stay. A byte bound in the sink answering Full now loses no row.
- Merge across workers is optional: a host that runs one plan on several workers uses `start_part`, `into_part` and `start_merge`.

## Steps

Each step leaves the tree compiling with the gate green, and updates its formal artefact in the same step.
1. sagax-core: `KeyWriter` with segment width and cut, the new encoder signature, borrowed `compare`, `ParamValue::total_cmp`, `sort_cmp_column` (the reference evaluator calls it), `as_param`, `read_spill_into`; today's callers moved to a wrapper. pbt: the contract tests below. Lean: item 5 except the merge statement.
2. sagax-data: `CellRef`, `RowRef`, `rows()`, `cell()`, with tests.
3. Phase 9 seam: `PagePool`, `RunMemory` (`take_exact` included) in `DriverScratch`, retention at recycle, ledger rebinding, `ChunkArena` from the pool; replaces `alloc_bytes` and the per-call arenas in sinks.rs. Ledger-call-count test.
4. `KeptStore`: layout, large values, `append_selected`, `gather`, `cell`, `spill_page`, `read_page`, release and fence; the over-4 GiB error. Unit and pbt tests. Lean `KeptStore.lean`; TLA `KeptStore.tla` with its configs (SpillProtocol stays until step 9).
5. Output, part one: `Accepted`, `emit_output`, `HeldChunk` in `PendingOutput`; replaces the `emit_row` loop and `chunk_to_rows_range` in `feed_chunk_to_sink`, and `DrainingEmit`. For one step `emit_chunk` has a provided body over `emit_row`. TLA `PipelineDriver.tla` items and red configs.
6. Output, part two: every `RowSink` in the repo moves to `emit_chunk` (tests, benches/src/lib.rs, bench sinks, sagax/src/single_doc.rs, engine.rs, benches/datafusion sinks in coordination with the agent editing that crate); `emit_row`, the provided body and `emit_one_slice` are deleted.
7. Blocking output through `KeptResult` and the gather source; every producer, the old sort and top-k included, appends into an Arrival store under the budget. Replaces `scratch.buffers`, the buffer fill of `FinalizingSort` and `FinalizingAggregate`, `DrainingBufferEmit`, `rows_to_chunk`, `continue_stages_from` over rows.
8. Lowering: `keep_cols` with kept key values, remap, bytecode encode, decode and verifier, version bump.
9. Sort on the store: `SortEntry`, `key_cmp`, segments, `SortCursor`, `SpillRun`, cascade, prefix groups; replaces `ExternalSort`, `SortMergeCursor`, `KeyedRow` and its serialization, and the per-row charge. `SpillProtocol.tla` and its configs deleted.
10. Top-k on the store: `ctx_heap`, rejection, compaction, budgeted finish, negative limit; replaces `BoundedTopK`. Lean `topk_heap_eq_take_sort`, `topk_offset_eq_reference`.
11. Parts: `Part`, `start_part`, `into_part`, `start_merge`, adoption into `RunMemory`. TLA `PartMerge.tla`; Lean `merge_parts_eq_stable_sort`, `topk_parts_eq`.
12. STATUS.md (pinned pages deferred, allocation exceptions, nested streaming item, grouped parts with phase 5) and the programme's status table.

Reused later. Phase 4 (join build): `KeptStore` pages as "rows stored together", `RowAddr` in the slot directory, gather for probe output, page spill per partition, `RunMemory` (removes the CAS at join.rs:105-106). Phase 5 (group): stores for keys and members, fixed regions for accumulators updated in place, Arrival output by gather, page spill in place of group.rs:325-365, `RunMemory` (removes the CAS at group.rs:170-171), grouped parts (D). Both emit through `emit_output`.

## Tests

Expected to fail before and pass after; each is run before the change to confirm it fails:
- `tests/tests/zero_alloc_kept_rows.rs`, counting allocator as in tests/tests/zero_alloc_hot_hit.rs: warm Workspace, DFV row pages of 256 documents with a 40-byte string column; `Project(Sort(Filter(Scan)))`, `Project(Limit(Sort(..)))` and `Project(TopK(..))` with Int64, String and (Int64, String) keys, at row budgets 1,000,000 and 7. Allocations of a 2N-row run minus an N-row run: 0 with retained pages, the page count otherwise. Top-k input where every row after the first k is rejected: 0 allocations and 0 ledger writes per rejected row. String output through `emit_chunk`: 0.
- Ledger: a counting ledger shows `try_reserve` calls per run at most pages taken plus large values plus a constant, independent of rows; peak never above the budget plus one page plus the largest value read back; nothing held after the run but the retained pool.
- Differential against `ReferenceEvaluator` (tests/tests/phase6_blocking_and_spill.rs, pbt/tests/blocking_ops.rs), order included: duplicate keys (stability; expected to fail today), NULLs first and last with Asc and Desc, multi-column keys with a cut String or Bytes column first, in the middle and last, values equal in their first `W` bytes and differing after, a cut value tied on full value so a later column decides, Float64 with fractions, signed zero and NaN, limit 0, negative limit (expected to fail today), offset past the end, prefix-sorted input; budgets forcing 1, 2 and more than F runs; every row budget 1..=n for small n; `MemoryRowSink::with_yield_every(j)` for j in 1..=chunk cap; a sink taking random prefixes.
- pbt/tests/sort_keys.rs: for `W` in 1..=40 and every type, `key_cmp` equals `sort_cmp_column` row order; the cut encoding equals the first `W` bytes of the full one; StandardDialect's encoder is prefix-free and its order equals `compare` under dir and nulls; `key_cmp` is antisymmetric and transitive on random triples with an encoder that disagrees on purpose (no panic in `sort_unstable_by`).
- Large values: values of `2 x PAGE_MAX` with a shared prefix longer than `W`, sorted under a grant that holds them, one that holds one, and one that holds none (straight to spill, one-row runs); spill writes per large value at most 1; a value over `u32::MAX` bytes gives the error, not a cut (a synthetic length, no 4 GiB buffer). Two 512 MiB values differing in their last byte, under both grants: `#[ignore = "needs about 2 GiB of memory"]`, run by hand before step 4 merges and the result put in its PR.
- pbt/tests/kept.rs: append and gather round trip for every type; a page spilled and read back is byte-identical and gives the same rows; damaged bytes give an error, never a panic. pbt/tests/driver.rs: random prefix acceptance loses and repeats no row, for host-page and run-owned chunks; 0 rows on the first emit after a flush is a protocol error.
- pbt/tests/parts.rs: input split into 1 to 4 parts at random cuts, each part run on its own Workspace, merged in part order, equals the reference over the concatenation, for sort and top-k with offset and negative limit, with spill forced in parts and in the merge, at every small budget. tests/tests/parts_threads.rs: parts built on scoped threads and merged on another; a counting ledger is back to the retained pools after every drop; an unmerged dropped Part releases its charge and spill handles; parts of other arguments give `Protocol`; a static assertion that `Part` is `Send`.
- Builds: wasm32 (`cargo build --target wasm32-unknown-unknown -p sagax --no-default-features`) and `cargo test --no-default-features`. Proofs: `just tla`, `just lean`.

Most at risk: crates/sagax-vm/tests/vm_tests.rs (uses `ExternalSort`, `BoundedTopK` and a chunk sink), tests/tests/pbt_properties.rs:183, tests/tests/zero_alloc_hot_hit.rs, tests/tests/phase6_blocking_and_spill.rs, tests/tests/project_forwarding.rs, pbt/tests/{blocking_ops,spill,kept,sort_keys,nested,driver}.rs, every bench sink, every dialect in the repo that overrides `compare`, benches/datafusion/src/sagax_side/sinks.rs, crates/sagax/src/single_doc.rs.

## Measurements

No number is predicted. Lines that should move: benches/benches/analytics_ops.rs `sort_full_50k_rows_desc`, `topk_50k_rows_limit_50_desc`, and `agg_groupby_50k_rows_1k_groups_3aggs` (output path only); workload_e2e.rs `e2e_topk_25_of_10k`, `e2e_filter_project_10k` (no `emit_row`), `e2e_groupby_sum_10k` (output), and `e2e_warm_workspace_1row_hot_hit`, which must not regress; phase0_alloc.rs allocation counts. Comparison crate: `Query::Sort` and `Query::Topk` at 1M, 10M and 100M rows (time, peak ledger bytes, spill bytes); `Query::Filter` and `Query::Groupby` to show the output path did not regress. DefraDB shape: a new workload_e2e.rs line, sort and top-k over DFV row pages of 256 documents; `e0_proxy_dfv_row_pages_100k_10pct` unchanged. New: `W` swept over 16, 32, 64 and 128 and `PAGE_MAX` over 256 KiB, 1 MiB and 4 MiB on string sorts with short values, with values sharing a long prefix, and with large values (time, key bytes, step-4 count); the constants are set from it. Parts: the same sort at 1, 2 and 4 parts, time of the merge run and ledger peak. Each step records allocations and ledger calls per run.

## Decided

Recorded in ../../decs/performance-conformance_DECS.md. Q1, row budget at output: phase 1's contract; nothing of a host page is copied at a yield; emission is not charged. Q2, spill: the synchronous `SpillStore` plug stays inside `resume`; a spill step in the effect protocol is its own item after Phase 5. Q3, retained pages: a Workspace keeps the last run's pages, charged while kept, up to `workspace_retained_bytes`. Q4, sort keys (operator): a bounded prefix of each long value, ties settled on the full kept values, for values of 512 MiB and more and for types added later (C). Q5, owned values: a List-typed sort key and Json, List and Tuple kept columns still build owned values, recorded in STATUS.md and closed with the nested-results item. Merge across workers (operator): D; partial aggregates with phase 5.

## Open questions for the operator

1. A tie between two spilled large values needs both in memory, so a grant smaller than two values fails the run. For String and Bytes the order is the order of the raw bytes under the default `compare`; a new dialect method `orders_bytewise(&DataType) -> bool` (true for String and Bytes by default, checked by the contract test) would let the merge compare them in `PAGE_MAX` windows read with `read_spill_into`, two pooled pages whatever the size. The plan neither specifies nor rejects it. Recommended: add it in step 9.
2. 2.4's budget counts rows, so copying, spilling or comparing a large value is one row of work whatever its size. Recommended: charge one unit per `PAGE_MAX` bytes a call copies, writes or compares beyond a key prefix, so later admissions in that call stop sooner; one comparison still runs to its end inside the standard sort.
3. A pinned page for large values would save their copy. Recommended: stay deferred (see A), revisit only if a measurement shows the copy of large values dominates a DefraDB workload.
4. `W` per plan from the run's counts (2.12 "choices from counts"), frozen for each run. Recommended: a measured constant first; the counters (`sort_keys_cut`, `sort_ties_full_value`) are added now so the question can be answered from data.
