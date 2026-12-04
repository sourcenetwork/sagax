# Phase 7: row decode

Read at commit 20b4791 (branch vclq/readiness) on 2026-12-03. Nothing built, run or measured.
Parent: [../performance-conformance.md](../performance-conformance.md). Evidence:
[../performance-conformance-audit.md](../performance-conformance-audit.md) section 2.3.

## Plan text restored

- 2.3: "The interpreter interprets it and the Cranelift tier compiles it, so the two tiers cannot
  disagree about a format." "Bytes behind a pointer are never copied while the page is alive."
  "Stages run in this order: decode the fields the predicates need, evaluate predicates, then decode
  the output fields for surviving rows only." "A row the layout cannot handle ... goes to the host's
  fallback decoder for that row and is patched into the vectors. It is slower, never rejected."
  Copy table: "What is not in this table is not copied"; "A value the host had to build: one copy".
- 2.12 who does which work: "Decoding a declared layout, wanted fields only: one decode primitive
  per chunk, driven by the list of wanted fields | Code generated for that layout and those fields".
  Fused primitives: "one field decoded and compared ... each stays only where E5 measures it faster".
- 2.5: "Guards exist only in decode stages and typed dispatch. A failed guard sends the row to the
  generic path." Rejected forks: "a varint format built for SIMD": the stored format is not changed.

## Today

All per-row unless marked. Paths under `crates/`.

- `LayoutDecoder::decode_stage_with_scratch` (sagax-data/src/layout/mod.rs:369-425): resolves wanted
  fields by linear search per call (386-399); dispatches the encoding per row in
  `try_decode_row_slices` (469-478); truncates every column on a failed row (479-483).
- `decode_single_entry` (mod.rs:427-458): the fast path builds a `SagaxError::Layout(String)` before
  the fallback runs; `FallbackDecoder::decode_fallback` (295-303) returns an owned `Vec<ScalarValue>`
  patched by `push_scalar`, which copies strings into the arena.
- `decode_defra_dfv1` (layout/dfv1.rs:259-437): frames every part to the end (285-352), compares the
  part name with every unmatched wanted name (338-351, first occurrence wins), checks trailing bytes
  (354), then decodes. Names are never UTF-8 checked. `decode_cbor_scalar_into` (75-256) matches
  `col.data` per value and copies text and bytes over 12 bytes into the arena (161, 184); several
  misses `format!` a message (107, 136, 250, 430).
- `decode_tagged_parts` (mod.rs:487-565): validates the UTF-8 of every part name (527), compares the
  tag with every wanted field (543-548, the last occurrence wins), checks trailing bytes (550).
- `decode_fixed_tuple` (567-612) and `decode_key_tuple` (614-644): walk to the largest wanted index;
  trailing bytes are checked only when the last declared field is wanted (598, 633).
- Text and bytes in tagged, fixed and key layouts are already borrowed from the page
  (layout/codec.rs:404-435). Opaque fields decode as raw bytes (codec.rs:163, 246).
- Staged driver, `decode_row_chunk_into_scratch` (sagax-vm/src/driver/decode.rs:421-651): predicate
  stage into `batch_pred_chunk`, whose `drain(..)` (483-490) makes the next `reset_for_schema`
  reallocate every predicate column per chunk; output stage walks survivors again from byte 0
  (530-539) into dense columns, then `scatter_dense_col_into` copies them into full width (540-549,
  730-812). A failing row can reach the fallback in both stages. `CountingFallback` (18-37) does an
  atomic add per call. Same decoder in `eval_single_row_filter` (driver/single_row.rs:166-200).
- `fill_meta_cols` (driver/sinks.rs:637-655): `ScalarValue::Bytes(doc_id.to_vec())` per row.
- Native decode (decode.rs:560-579, 653-699): FixedTuple and TaggedPartList, all-Int64, one call per
  row, unstaged only. Owned by phase 8 (and C4 by phase 0).

## Design

One design: a decode program built once per run, a slot table filled by one frame walk per row
per chunk, and column-at-a-time conversion per stage from the recorded slots.

```rust
pub struct DecodeProgram {           // sagax-data/src/layout/program.rs
    framing: Framing,                // matched once per chunk, never per row
    slots: Vec<Slot>,                // union of both stages, deduplicated by destination column
    stage1: u16,                     // slots[..stage1]: every row; slots[stage1..]: survivors
    cand: Vec<u64>,                  // 256 masks: bucket(name or tag) -> wanted slots that may match
    names: Vec<u8>,                  // wanted DFV1 names, concatenated; Slot::key indexes it
    walk_limit: u16,                 // Fixed/Key: largest wanted position + 1
    union_fids: Vec<FieldId>,        // slot order; what a fallback is asked for
}
enum Framing { Dfv1, Tagged { magic_len: u8, has_priority: bool, has_name: bool }, Fixed { bitmap: u16 }, Key }
struct Slot { dst_col: u16, conv: Conv, key: SlotKey }   // Conv: (encoding, column type) resolved once
enum SlotKey { Name { off: u32, len: u32 }, Tag(u32), Position(u16) }
pub struct SlotTable { start: Vec<u32>, end: Vec<u32>, kind: Vec<u8>, row: Vec<RowState> } // column-major
enum RowState { Pending, Miss(DecodeMiss), Filled }   // Filled: the fallback wrote every union slot
#[derive(Clone, Copy)] pub enum DecodeMiss { Frame, Tail, Kind, Type, Utf8, Range, TooLong }
```

Item 1, one walk. `walk_chunk` frames each row once, before stage 1, recording the union of
predicate and output slots. Stage 1 converts `slots[..stage1]` for every row; stage 2 converts
`slots[stage1..]` for survivors only, from the table: no re-walk. A column both filtered and output
is a stage-1 slot and is decoded once. Validation on bytes not read, as the reference defines it:

| Layout | Checked today on unread bytes | Kept as |
|---|---|---|
| DFV1 | every frame header in bounds, count bound (`/21`), no trailing bytes | same |
| Tagged | every frame, UTF-8 of every part name, no trailing bytes | same |
| Fixed, Key | frames up to the largest wanted index; tail only if the last field is wanted | same, over the union |
| All | unread values: nothing (no UTF-8, no CBOR check) | same |

A decoder that stops at the last wanted field would no longer see a truncated later frame, trailing
bytes, or (Tagged) a bad later name; such rows go to the fallback today, so stopping changes results
on mangled input. The Rust reference defines these as misses; the Lean files say nothing about a
whole record (per-part statements only). So matching and conversion stop once every union slot is
found (DFV1, first occurrence wins), while framing continues to the end in skip mode: length hops
and bounds checks, no lookup. Tagged keeps matching every part (cheap mask lookup) because the last
occurrence wins there. Results stay identical; a lenient tail is open question 1.

Item 2, matching. `bucket(name) = (len * 31 + first + 7 * last) & 255` (0 for an empty name);
`cand[bucket]` holds the bits of the wanted slots with that bucket. Per part: two byte loads, one
table load, `mask & unmatched`; usually zero, so no compare; on a candidate, one length check and
one slice compare. Exact for any field order and duplicates because a bucket is a function of the
name and the compare decides. Tagged uses `tag & 255`. More than 64 union slots: a second mask
word per bucket (`cand` length 256 x ceil(slots/64)), no other path. Allocation: once per program,
in `Vec`s reused through the run scratch. Rejected: a position hint from the previous row (state
across rows; exactness under duplicates needs the old name kept); a perfect hash (build cost, hashes
every byte of every name even when no wanted name could match); memcmp per wanted (today).

Item 3, values stay in the page. DFV1 text and bytes use `StringView::from_borrowed`, as codec.rs
already does. Contract P, one for row pages and lent batches (input.rs:130-132): a view built from
a `RowEntry` points into bytes the host lent for the current `resume`; no view into a lent page is read after the call that received it returns, unless the next call is passed the same input and the driver verified it (held chunk). The pack takes views without copying and is handed on before the call returns. Every other holder that outlives the call copies first: pending rows after a
step (today `chunk_to_rows`, phase 2 the kept-row store), blocking sinks (kept-row store), `IndexScan` keys
(owned). `scratch.chunk` is reset before each decode. A copy is still needed only for fallback
values the host built (`FallbackRow::set_*_copied`). The fast path takes definite-length CBOR only
(indefinite length is a `Kind` miss) and CBOR has no escapes, so no value needs a transform copy.

Item 4, dispatch and loop shape. `framing` is matched once per chunk, each arm a row loop. Stage
conversion is per slot, column at a time: `match (slot.conv, &mut col.data)` once per slot per
chunk, then a loop over the selection writing `dst[r]` and a validity bit; output columns are sized
to the chunk with `ColumnVector::reset_rows(n)` (memset, no allocation), so survivors land at their
row, with no dense copy and no scatter. Fixed-width slots (FixedTuple fields, DFV1 counter kinds)
run in two passes: gather the 8 bytes per row into a pooled `u64` scratch, then a plain loop over
that slice for byte swap, zigzag or float conversion, which the compiler can vectorize; CBOR heads
are data dependent and stay a scalar loop. No SIMD format is introduced (rejected fork).

Item 5, fallback. Fast paths return `DecodeMiss` (Copy, no allocation); a message is formatted only
when no fallback exists and the query fails. After a stage's conversions, each `Miss` row gets one
call, `decode_fallback_into(layout, entry, &union_fids, &mut FallbackRow)`, which writes every union
slot of that row in place and marks it `Filled`; stage 2 skips `Filled` rows. A row reaches the
fallback at most once per chunk. If a stage-2 slot misses, the fallback also overwrites that row's
stage-1 columns, so the row is fallback-decoded as a whole, which is what "for that row" says and
what the unstaged path does today; the filter decision was made on fast-path values, identical
under the consistency contract below. The miss count is a plain `u64` on the run stats.

Item 6, meta columns: `fill_meta_cols` pushes `from_borrowed(doc_id)` into the Bytes column and the
flag and version straight into their vectors, under contract P. No `ScalarValue`.

Item 7, the fused "one field decoded and compared" belongs to phase 6: the plan makes it a fused
primitive picked by the lowering and named in bytecode. Phase 7 exposes what it needs:
`convert_slot` over a `SlotTable` with a selection, so a fused primitive reads the slot and compares
without a column. It stays only if E5 (per CPU tier, chunk sizes 256 to 4,096, selectivity 1 to
100 percent) measures it faster than `convert_slot` plus the compare primitive; E0's profile names
the candidate first.

Opaque fields: not built (codec.rs:163, 246 return the encrypted or unmigrated bytes as the value).
Not in this phase (open question 3); `Conv::Opaque` slots record their ranges like any slot so a
host step per page reads them without a new walk.

Native tier (phase 8) shares the format through `DecodeProgram`: generated code compiles
`walk_chunk` for one program and must fill the same `SlotTable` and `RowState`; conversions are the
interpreter's `convert_slot` primitives, called through the context table. The program is plain
data, so phase 8 tests both walks on the same program and bytes.

Safety. No new `unsafe` except `from_borrowed` in DFV1 and meta columns, each with the comment
"SAFETY: contract P (layout/program.rs): the bytes are the page lent to this resume; every holder
that outlives it copies". Every byte access is safe indexing on a range the walk checked; offsets
are `u32` and a row longer than `u32::MAX` bytes is a `TooLong` miss (`vertexia:` marker; views
already cap lengths at `u32`). No `unwrap` on any path. wasm32 and `--no-default-features`: plain
Rust, no target code.

Consistency contract (documented on `FallbackDecoder`): for any field the layout decodes, the
fallback returns the value the layout decodes. Today's staged path already relies on it.

## Public API changes

- `FallbackDecoder::decode_fallback_into(&self, LayoutId, &RowEntry<'p>, &[FieldId],
  &mut FallbackRow<'_, 'p>) -> Result<()>`, default body calls `decode_fallback` and `set_scalar`.
  Additive; `decode_fallback` stays.
- `FallbackRow<'a, 'p>`: `set_null`, `set_bool`, `set_i64`, `set_f64`, `set_str_in_page(&'p str)`,
  `set_bytes_in_page(&'p [u8])` (a view, no copy; the lifetime ties it to the page),
  `set_str_copied`, `set_bytes_copied`, `set_scalar`; each takes the wanted index and returns a
  `Layout` error on a type mismatch or an index out of range. Re-exported from `sagax`.
- `sagax_data::layout::{DecodeProgram, SlotTable, DecodeMiss}` and `LayoutDecoder::decode_staged`
  (program, entries, stage, selection, columns, arena, fallback, table): public in sagax-data for the
  VM and the JIT, not re-exported from `sagax`.
- `LayoutDecoder::decode_stage` and `decode_stage_with_scratch` keep their signatures and row-atomic
  semantics, rebuilt on a one-stage program. `DecodeScratch` keeps `Default`.
- sagax-data gains feature `reference-decoder` (off by default): `layout::reference` holds today's
  row-at-a-time decoder unchanged, the executable specification for tests and benches.

## What the host must change

Nothing is required. To drop the per-row `Vec` on legacy CBOR rows, defradb.rs implements
`decode_fallback_into` in its adapter, using `set_*_in_page` for definite-length CBOR strings
(PR 3850, after sagax). Host-visible effects: one fallback call per failing row instead of up to
two, asked for the union of predicate and output fields (more fields per call, fewer calls); the
consistency contract and contract P are written down (the `RowPage` doc already says "valid for the
duration of the `resume` call").

## Steps

Each step is one coding session; gate, `just pbt`, `just lean` and `just tla` green after each.

1. Baseline. Add `benches/benches/row_decode.rs` and a DFV row-page shape in `phase0_alloc.rs`; add
   feature `reference-decoder` with `layout::reference` (today's code moved verbatim, production
   calls unchanged). Record before-numbers. Lean: `Dfv1Record.lean` (record framing, below).
2. Misses and fallback. `DecodeMiss` in all four fast paths; message built only on the final error;
   `decode_fallback_into`, `FallbackRow`; `CountingFallback` becomes a plain counter. No change to
   which rows miss.
3. Program and walk. `DecodeProgram::build`, `bucket`, `walk_chunk` (four arms), `convert_slot`,
   `LayoutDecoder::decode_staged`; `decode_stage(_with_scratch)` rebuilt on it; DFV1 views borrowed.
   Lean: `RowDecode.lean` strict-walk and matching theorems, same step.
4. Staged driver. Program cached beside `proj_arcs` (driver/scratch.rs:147-166, plus the layout
   registry digest); `decode_row_chunk_into_scratch`, `eval_single_row_filter` and the `IndexScan`
   arm decode straight into `scratch.chunk`; remove `batch_pred_chunk`, `batch_out_chunk` and the
   row-path use of `scatter_dense_col_into`; one fallback per row. Lean: two-stage theorem, same step.
5. Meta columns and contract P. `fill_meta_cols` without copies; contract P written on `RowPage`,
   `StringView::from_borrowed` and every holder (the pack takes views and is handed on before the call
   returns); TLA+ `RowViewLifetime` in the same step.
6. Numbers. Run the benches, record after-numbers and allocation counts in the status table.

## Tests

Must fail before and pass after:

- Allocation counts (counting allocator, as `phase0_alloc`): a warm staged run over DFV pages of 256
  documents (3, 10, 20 fields, strings of 5 and 40 bytes, 1 percent survivors) allocates 0 bytes per
  chunk; a page with 10 legacy rows and a host using `decode_fallback_into` allocates 0; the arena
  takes 0 bytes for DFV1 values (today one copy per long value).
- Fallback calls: a row whose output field misses calls the fallback exactly once per run (today
  twice when both stages miss).
- Differential, valid input: `decode_staged` (both stages, every chunk size 1 to 1,024, any
  selection) equals `reference` over the union of fields, for DFV1, Tagged, Fixed and Key layouts,
  fields in random order per row, duplicate names and tags.
- Differential, mangled input (pbt `mangle`, plus tail truncation and appended bytes): equal to the
  reference with a consistent fallback (per field, the reference's single-field decode, else a
  sentinel); with a null fallback, rows missing in stage 1 equal the reference. Fails today for a
  row whose only bad field is an output field, where staged and unstaged disagree.
- Never panic, never out of bounds: the mangled suites under `cargo test` and the wasm32 check.
- Page poison: the host rewrites page bytes in place after each `resume`; results through yields,
  pending rows, packing and sort equal a run without poison.

Existing tests at risk: crates/sagax-data/tests/data_tests.rs (`mangled_row_routes_to_fallback_safely`,
`defra_dfv1_roundtrip_staged_and_fallback`, and any test reading a DFV1 chunk after dropping the
encoded bytes, which becomes a use after free and must keep the bytes alive);
tests/tests/phase2_layouts_and_vectors.rs:160 (fallback count 1, should hold);
tests/tests/phase5_jit_and_tier_switch.rs:284; tests/tests/pbt_properties.rs:207-280;
pbt/tests/layout.rs. Fallback counts in stats drop where a row used to miss twice.

## Formal artefacts

Today, Lean: `LayoutRoundtrip.lean` proves round trips of a bool byte, `u64` LE, `u32` LE and a
`u32`-LE-length byte slice. It does not model the varint length prefix the Rust uses, any record,
wanted-field selection, or a tail rule. `Dfv1Codec.lean` proves `u32`/`u64` BE, compact CBOR (null,
bool, uint up to 23) and one LWW part (`decodeDfv1LwwPart_encodeDfv1LwwPart`, rest preserved). It
does not cover the magic and count, counter or custom kinds, CBOR heads 24 to 27, text or bytes,
or the end of a record. No statement changes; all are added. `just lean` forbids sorry, admit and
axiom.

Assumption about tails, shared by the proofs and item 1: `frameRecord` returns `none` when a frame
is truncated, the count bound fails, or bytes remain after the last frame. `none` is a miss (the
fallback). Strict-walk theorems hold on every byte list; the lenient theorem only on well-formed
records, which is exactly the gap open question 1 asks about.

`proofs/lean/SagaxProofs/Dfv1Record.lean` (step 1):
- `framePart`, `encodePart` for any kind (custom kind with its name), `frameRecord`, `encodeRecord`.
- `framePart_encodePart`, `frameRecord_encodeRecord` (round trip, lengths below 2^32).
- `decodeCborUInt_encodeCborUInt` (heads 0 to 27, all widths), `decodeCborText_encodeCborText`
  (definite length).

`proofs/lean/SagaxProofs/RowDecode.lean` (steps 3 and 4), over `Part := (name, kind, val)`,
reference `decodeFull ws b := (frameRecord b).map (fun ps => ws.map (lookupFirst ps))`:
- `walkStrict_eq_decodeFull`: matching stops once every wanted name is found and framing continues;
  equal to `decodeFull` on every byte list.
- `walkStop_eq_decodeFull_of_wellFormed`: a walk that stops framing too returns the same values for
  the wanted fields as the full decode whenever `frameRecord b = some ps`.
- `walkStop_some_decodeFull_none_tail`: when they differ, the record frames correctly up to the
  last wanted field and is malformed after it.
- `matchByBucket_eq_lookupFirst`: for any bucket function and any part list (any order, any
  duplicates), mask-plus-compare matching equals first-occurrence matching by name;
  `matchTagByBucket_eq_lookupLast` for Tagged.
- `recordedOffset_reframes`: the offset the walk records for a found part reframes to that part.
- `twoStage_eq_union`: stage 1 on predicate names, then stage 2 for a survivor from the recorded
  offsets, equals `decodeFull (wp ++ wo)` split at `wp.length`.
- `LayoutRoundtrip.lean` gains `decodeUVarint_encodeUVarint` (step 3) so the Tagged instance of the
  walk theorems uses the varint the Rust reads. Fixed and Key are covered by the same two-stage
  theorem with positional slots; their early stop is already the reference.

The Rust reference decoder is the executable counterpart of `decodeFull`; the differential tests
tie the production walk to it.

TLA+: `proofs/tla/RowViewLifetime.tla` with `.cfg` and `_red.cfg` (step 5). State: the lent page
epoch, views per holder (scratch chunk, pack chunk, pending rows, kept store, sink call), actions
`Lend`, `Decode`, `Step` (mid-page yield or need), `Pack`, `Keep`, `Return`, `Resume`.
Invariant `NoStaleView`: no holder read after `Return` holds a view of a returned epoch. The pack
takes views without copying and the call returns only with none in it. The red config returns
from a call while the pack holds views and must fail. Worth it because the hazard is an
interleaving across calls that no single-call test reaches. The walk and the fallback need no
model: they run inside one call with no interleaving.

## Measurements

New `row_decode` bench lines: DFV1 pages of 256 documents x {3, 10, 20} fields x wanted {1, 3, all}
x survivors {1, 10, 100 percent} x field order {stable, shuffled} x legacy rows {0, 1 percent};
Tagged and Fixed pages of the same shape; a decode-only line (walk plus conversion, no filter).
Should move: `row_decode` throughput and the skip-walk share; `phase0_alloc` DFV shape bytes and
allocations per run; `phase0_derisking` E5 `LayoutDecoder::decode_stage` line. Must not move:
`benches/datafusion` (columnar only). DefraDB end to end is measured in defradb.rs after PR 3850.
No number is predicted.

### Before, at 386a29b

Recorded 2026-12-04 on the Xeon W-2295, one pinned core, 3 rounds, median of the per-round
minimum. Microseconds per run of 16 pages of 256 documents (4,096 documents), production decoder,
stable field order, no legacy rows; each cell is the normal build, then the build with branches
kept off 32-byte boundaries. The two builds differ by up to 25% on the same code, so a step is read
against both. The whole matrix (384 lines with shuffled order, legacy rows and the reference
decoder) comes from `cargo bench --bench row_decode` at that commit.

| Layout | Fields | Wanted | Decode only | 1% kept | 10% kept | 100% kept |
|---|---:|---:|---:|---:|---:|---:|
| DFV1 | 3 | 1 | 192 / 178 | 189 / 158 | 209 / 174 | 380 / 310 |
| DFV1 | 3 | 3 | 412 / 368 | 204 / 172 | 245 / 208 | 599 / 512 |
| DFV1 | 10 | 1 | 445 / 399 | 320 / 310 | 367 / 351 | 748 / 685 |
| DFV1 | 10 | 3 | 859 / 720 | 339 / 326 | 430 / 401 | 1270 / 1010 |
| DFV1 | 10 | 10 | 1940 / 1680 | 396 / 384 | 595 / 556 | 2260 / 1950 |
| DFV1 | 20 | 1 | 708 / 609 | 584 / 547 | 646 / 610 | 1230 / 1110 |
| DFV1 | 20 | 3 | 1430 / 1190 | 579 / 567 | 708 / 669 | 1990 / 1700 |
| DFV1 | 20 | 20 | 5630 / 4760 | 742 / 727 | 1230 / 1130 | 6180 / 5230 |
| Tagged | 3 | 1 | 154 / 127 | 186 / 155 | 202 / 168 | 334 / 275 |
| Tagged | 3 | 3 | 319 / 269 | 202 / 170 | 234 / 199 | 496 / 423 |
| Tagged | 10 | 1 | 358 / 276 | 334 / 256 | 373 / 286 | 677 / 519 |
| Tagged | 10 | 3 | 507 / 410 | 348 / 270 | 402 / 317 | 830 / 664 |
| Tagged | 10 | 10 | 1260 / 983 | 401 / 323 | 532 / 431 | 1500 / 1240 |
| Tagged | 20 | 1 | 544 / 405 | 562 / 428 | 611 / 464 | 1090 / 807 |
| Tagged | 20 | 3 | 788 / 634 | 582 / 446 | 653 / 503 | 1340 / 1050 |
| Tagged | 20 | 20 | 2860 / 2280 | 721 / 584 | 967 / 784 | 3390 / 2680 |
| Fixed | 3 | 1 | 170 / 171 | 137 / 128 | 152 / 145 | 298 / 289 |
| Fixed | 3 | 3 | 311 / 303 | 151 / 143 | 182 / 175 | 440 / 429 |
| Fixed | 10 | 1 | 458 / 458 | 142 / 135 | 191 / 184 | 583 / 579 |
| Fixed | 10 | 3 | 553 / 547 | 155 / 148 | 212 / 207 | 681 / 673 |
| Fixed | 10 | 10 | 1070 / 1020 | 207 / 199 | 322 / 311 | 1200 / 1150 |
| Fixed | 20 | 1 | 722 / 726 | 143 / 135 | 205 / 197 | 848 / 836 |
| Fixed | 20 | 3 | 851 / 858 | 160 / 153 | 234 / 227 | 973 / 971 |
| Fixed | 20 | 20 | 2060 / 1940 | 289 / 283 | 470 / 457 | 2190 / 2070 |

DFV1, 10 fields, 3 wanted, 10% kept, by field order and legacy share: stable, legacy0: 430 / 401; shuffled, legacy0: 500 / 437; stable, legacy1: 434 / 407; shuffled, legacy1: 510 / 445.

## Open questions for the operator

1. Lenient tail: stop framing at the last wanted field (DFV1, Tagged). Rows with a malformed tail
   would decode instead of reaching the fallback. Recommended: strict now (identical results);
   decide with the measured skip-walk share. Fixed and Key keep today's rule either way.
2. Fallback granularity: one call per row for the union of both stages' fields, overwriting stage-1
   columns on a stage-2 miss. Recommended: yes, the plan's "for that row", with the consistency
   contract written on the trait.
3. Opaque fields (one host step per page, 2.3) are specified and not built. Recommended: a phase 7b
   right after 7 (a protocol step and its resume, not decode speed); slot ranges are recorded here.
4. Rows over `u32::MAX` bytes become a miss. Recommended: yes; views already cap at `u32`.
