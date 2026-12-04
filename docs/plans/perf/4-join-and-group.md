# Phases 4 and 5: join table, group table, partial aggregates

Read at commit dd6561a (branch vclq/readiness), 2026-12-04. Parent: [../performance-conformance.md](../performance-conformance.md). Evidence: [../performance-conformance-audit.md](../performance-conformance-audit.md). Builds on [2-kept-rows-and-output.md](2-kept-rows-and-output.md) (`KeptStore`, `RowAddr`, `PagePool`, `RunMemory`, `emit_output`, `KeptResult`) and [1-scan-path.md](1-scan-path.md) (chunk pools, lent columns, `HeldChunk`, the continuation contract). It does not depend on the key layout of spec 2 section C. Nothing here was built or run.

## Plan text restored

- 2.12 who does which work: "Hashing and comparing keys of several columns (group, join) | One primitive per column | One loop per key shape"; "Sort, spill, building a join table | Rust code | The same Rust code, called".
- 2.12 keys: "A join table is built once and then only read: rows stored together, a directory of slots, and a one-byte tag per slot that is checked before a row is touched." "A group table uses open addressing with the hash stored beside each slot. Its rows live in pages addressed by page number and offset, never by pointer, so a page can be spilled and read back as it is." "Output order never depends on a hash. Where the host's rule is first seen, first out, groups are emitted in arrival order."
- 2.12 vectors: "A page is worked through in chunks of at most 1,024 rows". "A chunk in which few rows survive is packed together with the following ones before a costly operator (a join probe, an aggregate, a sort) sees it."
- 2.3 copy table: "Rows kept across pages (sort, group, join build) | Copy of kept columns"; "Packing a sparse chunk | The views and fixed-width values of surviving rows move inside sagax's vectors"; "Output | sagax hands the sink views".
- 2.4: "Long internal work (a merge, a final aggregation pass) returns yield when the budget is spent." 2.5: "Both tiers are the same function over the same state".
- 2.9: "Memory comes from the host's ledger in blocks, so the ledger is touched per grant, not per allocation." "Per page and per row it writes nothing shared." "Nothing of its own: no thread, runtime, timer, waker or lock."
- 5: "Every allocation is charged to the host's ledger before it exists". "Operators that keep rows hold at most their granted budget, then spill". "Largest input a pipeline can meet: any."
- Phase 6 gate and 6.1 `spill.rs`: "Lean proofs of accumulator merge laws"; "Sort, group and join equal the reference under any memory grant and any spill point; accumulator merges are associative and commutative where declared".

## Today

Paths under `crates/`. Costs are read from the code, not measured; "inferred" marks what was not traced end to end.

Hashing:
- Join and group hash with rapidhash over `ScalarValue::hash_into` (sagax-core/src/types.rs:402-464): `hash_key_slice` (sagax-vm/src/blocking/join.rs:308-314), `ExternalHashGroupBy::hash_key` (blocking/group.rs:84-89), and two hand copies of the same byte stream in the fast paths (blocking/group_fast.rs:182-190, 222-234). Four places must agree; one function in each is a row of `ScalarValue`. Key equality is `total_cmp` (blocking/mod.rs:410-419), which equates Int64 3 and Float64 3.0 (types.rs:358-366); `hash_into` matches it by hashing an exact-integer f64 as Int64 (types.rs:417-425).
- sagax-simd has no hash primitive (no match for "hash" in crates/sagax-simd/src). The native `KeyHash` kernel is still compiled for join build sinks (sagax-cache/src/heuristic.rs:95-106) but its hook is not consumed since phase 0 (sagax-vm/src/state.rs:38-50); it mixes with `helper_hash_mix_u64` (sagax-jit/src/helpers.rs:128-133), a different function.

Join (`HashJoinTable`, blocking/join.rs:17-31):
- Build: `chunk_to_rows` of every column and a key `Vec<ScalarValue>` per row (driver/sinks.rs:292-319); per row `rows: Vec<Vec<ScalarValue>>`, `keys: Vec<HashableKey>`, `hashes: Vec<u64>`, so a row is two heap blocks plus one per string. The charge `row_approx_bytes + 40` is taken after the row exists (join.rs:105-106) through `try_reserve`, a ledger CAS per build row (join.rs:72; the audit's join.rs:130 at commit 20b4791).
- Seal: the directory `slots: Vec<(u8, u32)>`, one slot per row, tag `h >> 56`, linear probing, built in one call (join.rs:138-170, called at driver/exec.rs:184-194). Null-key rows stay in `rows` for every join kind (join.rs:159-161).
- Probe (driver/stages.rs:205-280): `chunk_to_rows` of the probe chunk, a key `Vec` per row, `probe_indices` hashes per row and returns a `Vec` per row (join.rs:240-260); per match the left and right rows are cloned into a combined row (sinks.rs:462-464); an ON filter clones every candidate again and rebuilds a chunk (sinks.rs:475-477); the output becomes one chunk of any size (stages.rs:276). Before the probe only in-chunk compaction into a fresh `DataChunk` (stages.rs:53-63); cross-chunk packing exists before blocking sinks only (stages.rs:493-516).
- Spill: at the first refusal every held row is serialized row by row (join.rs:124-135) with a fresh `Vec` and one `write_spill` per row (join_spill.rs:52-54, 67-69); probe rows likewise (stages.rs:253-258). 16 partitions on hash bits 4..7 (join_spill.rs:58, 95), which overlap the slot bits (join.rs:163), so a partition's table clusters (inferred). A partition is read whole into one `Vec` (join_spill.rs:184-197), rebuilt with an `UnlimitedLedger` (join.rs:204) and joined in one `resume` (exec.rs:308-347); output leaves partition by partition, so its order depends on the hash. No recursion: a partition larger than memory is held anyway.
- Right and Full unmatched rows are cloned all at once (join.rs:279-289, exec.rs:388-397).

Group (`ExternalHashGroupBy`, blocking/group.rs:33-48):
- `slots: Vec<Option<usize>>` into `groups: Vec<GroupSlot { hash, key: HashableKey, accs: Vec<Accumulator>, member_addrs }>` (group.rs:25-30); each probe step reads `groups[existing].hash` (group.rs:203-205), not a hash beside the slot. Rehash rebuilds the whole directory in one call (group.rs:112-130).
- New group: a ledger CAS (group.rs:95 via 171, uncapped at 181; the audit's group.rs:195). Accumulators are enums updated through `ScalarValue` (acc.rs:46-117); Min and Max clone the value (acc.rs:104, 112); CountDistinct allocates `vec![val.clone()]` per update (acc.rs:54).
- Ingest (sinks.rs:181-291): a `ChunkArena` and two `Vec`s per chunk (187-199); `fill_agg_inputs` builds a `ScalarValue` per aggregate input per row (sinks.rs:646-664); one Int64 or String key takes the borrowed fast path (sinks.rs:244-272); every other shape builds a key `Vec` per row (280-289); members clone a full row per input row (275, 287). Ungrouped is vectorized only on a flat, all-valid selection (group_fast.rs:83-172), else per row (62-74).
- Spill: all groups serialized into 16 uncharged buffers (group.rs:325-363); after that every input row is written raw, one `Vec` each (group.rs:154-156, 260-299), with no aggregation before the spill. Read-back: a whole partition into one `Vec`, an uncharged table, in one call (group.rs:496-655); output partition by partition, so arrival order is lost once spilled.
- Finalize: `GroupFinalizeCursor::next_batch` is budgeted (group.rs:450-494) but fills `scratch.buffers` with owned rows (driver/mod.rs:247-279, spec 2).
- Sum: the reference fails on the first running total outside i64 (sagax-plan/src/reference/expr.rs:623-628); `Accumulator::update` likewise (acc.rs:67-71); the vectorized path adds a chunk in i128 and checks once per chunk (group_fast.rs:111-116). The two engine paths can disagree on overflow (inferred).

Reference order (sagax-plan/src/reference/mod.rs): join, per left row the matching right rows in build order, a padded row when none, then Right and Full unmatched right rows in build order (300-402); aggregate, groups in first-seen order, the key value of the first row (733-794).

Proofs: `AccumulatorLaws.lean` proves comm, assoc and identity for Int Count, Sum, Avg, Min, Max and membership of `distinctUnion`; no f64, no fold over an append. `TopKFastGroup.lean` has `vecSumInt_append`. No TLA+ model covers a join or a group table; `SpillProtocol.tla` counts rows (Justfile:51 lists the models).

## Design

### D1. One hash primitive per key column

- sagax-simd gains `hash_i64`, `hash_f64`, `hash_ts`, `hash_bool`, `hash_view` in `SimdTable`, on every tier, with phase 6's selection form: `fn(vals, validity, sel, h: &mut [u64])` sets `h[i] = hash_word(h[i], canon(v))` for selected `i`. `hash_word` is rapidhash v3 in its fast configuration (operator, 2026-12-04: "hash join must use rapidhash3 variant fast variant preferably"): for a fixed-width value it gives bit for bit what `rapidhash::v3::rapidhash_v3_nano_inline::<false, false>` (no final avalanche, unprotected multiply) gives over the value's 8 little-endian bytes with the seed `h[i]`, computed on the word without forming a byte slice. It is written once in scalar.rs and every tier computes it bit for bit; a unit test compares it with the crate function on random words and seeds. Whether the avalanche-free form spreads the tag and partition bits well enough is checked in step 1 (bucket occupancy and tag collision counts on sequential, clustered and random keys); if it does not, the avalanche form is used and the decision log says so. A null mixes `NULL_WORD`; each type mixes its tag first, as `hash_into` does.
- `hash_f64` hashes an f64 that is an exact i64 as that i64 with the Int64 tag, -0.0 as 0, every NaN as one NaN. So `total_cmp` equal implies equal hash across Int64 and Float64 columns. `hash_view` is the same rapidhash v3 over the value's bytes: the nano form up to 48 bytes, the micro form above (the variant is a function of the length alone, so two equal values always take the same one). An inline view (12 bytes or less) is hashed from its own bytes without touching a page and gives the same value as the long form of the same bytes.
- Json, List, Tuple and FixedVector key columns use `ScalarValue::key_hash` (sagax-core), one scalar function over the cell, inside the same column loop. It is also the test oracle: `key_hash(v)` equals the primitive's output for every cell.
- `hash_key_columns(cols, sel, h)` in sagax-vm seeds `h` and calls one primitive per key column. It is the only hash of build, probe, group update, partitioning and absorb. Build and probe cannot disagree: they call this one function, every tier equals the scalar tier (6.1 `primitives.rs`), and no other table hash remains (the `Hasher`-based rapidhash over `ScalarValue` leaves join.rs, group.rs, group_fast.rs; rapidhash v3 stays, as the function inside the primitives).
- Native tier: `KernelClass::KeyHash`, `helper_hash_mix_u64` and `helper_hash_string_view` are deleted (open question 2). If phase 8 measures a key-shape loop faster, generated code reaches the same primitives, or the scalar `hash_word`, through the context table; an inline lowering of `hash_word` is tested against it (2.5).
- Bits: tag = top 8 bits; partition at spill level l = 8 bits below the tag and below earlier levels; slot index = low bits. Slot and partition bits stay disjoint.

### D2. Join table (phase 4)

Build:
- Build rows are appended with `append_selected` into a `KeptStore` whose columns are the right columns, plus two fixed columns: the row hash (u64) and `next` (a `RowAddr`, chaining rows of one key). Pages come from `RunMemory`, charged before they exist; nothing is charged per row.
- A build row with a NULL key column is kept only for Right and Full (it can only come out unmatched) and is never put in the directory; for the other kinds it is dropped at ingest.
- Seal, once, after the build input ends: the directory is sized from the exact row count (load at most 1/2) and charged through `reserve_vec`: `tags: [u8; cap]` (0 = empty) and `heads: [RowAddr; cap]`, one slot per distinct key. Rows are inserted in arrival order; a row whose key is already in the directory is linked to the tail of that key's chain, so a chain is in build order. Seal counts one work unit per row and yields with its position saved (2.4). The table is read only after seal.

Probe, over a whole chunk with a selection:
1. Packing: a chunk whose active share is below the threshold is packed with the following ones into the pipeline's pack chunk before the probe, the mechanism of stages.rs:493-516 moved in front of the stage (long bytes copied, as spec 1 L2 states). The pack chunk is probed when full and at input end.
2. `hash_key_columns` over the chunk; a null mask from the key validity.
3. Per selected non-null row: slot from the low bits, walk while the tag differs; a tag match is a candidate (probe position, head address).
4. Per key column, one compare of the probe values at the candidate positions with the build values at the head addresses (fixed values by word, views by length and prefix, then bytes), after the stored hash. A failed candidate resumes its walk at the next slot.
5. Expansion: matched rows follow the chain; pairs (probe position, build address) fill a pair buffer of at most `chunk_cap` (1,024) pairs. The output chunk is built from it: left columns by position from the probe chunk (fixed values and 16-byte views), right columns by `KeptStore::gather`. No value byte is copied. An ON filter runs as a filter over this chunk.
6. Kinds, following the reference order: Inner and Right emit passing pairs; Left and Full also emit the probe row padded with an all-null right side when none of its pairs passed; Semi emits the probe row at its first passing pair and leaves the chain; Anti emits it when none passed; Right and Full set one matched bit per build row (bitmap charged with the directory). A null-key probe row has no candidates.
7. A `ProbeCursor { pos, chain: RowAddr, matched_any }` is saved when the pair buffer is full or the budget is spent. The probe chunk stays held (spec 1 `HeldChunk`); a stop inside an output chunk keeps it in its slot with its emit position, and the host passes the same page again, so nothing is copied at a yield.
- Budget: one unit per candidate pair examined, besides spec 1's unit per admitted row, so a row matching many build rows cannot run unbounded in one call (open question 3).
- After the probe input ends, Right and Full gather unmatched build rows in arrival order in chunks of at most 1,024 with an all-null left side (validity only), budgeted.
- Output goes through `emit_output` and the stages after the probe, as every chunk does.

Spill, by partition, pages written as they are:
- When the build store passes its budget minus the partition pages, or a grant is refused, the table enters spill mode with P partitions (P from the budget, at least 2, at most 256). Held rows are counting-sorted by partition (one u32 per row, charged) and gathered into partition pages in arrival order; each page is written with `spill_page` when full, so one page per partition is resident. Later build rows go straight to their partition's page.
- In spill mode the probe hashes its chunk with the same function and appends probe rows (the left columns the plan keeps, the hash, the probe arrival number) to probe partition pages. A null-key probe row goes to the output run directly (Left, Full, Anti) or is dropped.
- At probe end, per partition: its build pages are read back one at a time into a store, sealed, and its probe pages are streamed through the probe, one page resident. A partition still over budget is split on the next 8 hash bits. When the bits are spent (many rows of one key), the build partition is joined in budget-sized segments against the whole probe partition, with one matched bit per probe row for Left, Full, Semi and Anti.
- Order: output pairs of a partition are written as a run already sorted by (probe arrival, build arrival), since probe rows are appended in arrival order and chains are in build order. The runs are merged by that key with the run merge of phases 2 and 3 (one page per run, cascade when there are more runs than pages), then the unmatched runs by build arrival. Output order therefore never depends on the hash (open question 1).
- `JoinTable` replaces `HashJoinTable`, `HashJoinSpiller`, `eval_hash_join_over_table`, `rows_to_chunk` on the probe path and the drain in exec.rs:255-399.

### D3. Group table (phase 5)

Layout:
- Groups live in a `KeptStore` group store: key columns (spec 2 layout, long values in the page heap), the arrival `(ordinal u32, first_row u64)`, the row hash, and one fixed region per aggregate. Group id g sits at `RowAddr(g / R, g % R)` and ids rise with arrival.
- Directory: `slots: [(hash u64, addr RowAddr)]`, open addressing, linear probing, load at most 3/4, so a probe step compares the hash beside the slot and touches a group page only on equal hashes. Growth doubles through `reserve_vec`, charged first, and migrates the old directory incrementally: each chunk moves at most twice its rows of old slots, and lookups check the new directory, then the old, until migration ends. No call does work in proportion to the table (2.4).

Update, every key shape, one call per column per chunk:
1. `hash_key_columns` over the chunk.
2. Lookup, read only: candidates by hash, then one compare per key column between chunk values and stored keys, as in the probe. Result: `gid` per row or miss.
3. Misses in row order: look up again (an earlier miss of this chunk may have inserted the key), else append the key with `append_selected` and insert the slot. Groups are thereby created in arrival order; the stored key is that of the group's first row.
4. Per aggregate, one loop over (gids, input column, validity, filter selection) updating fixed regions in place: Count i64; Sum {i128, f64, has_float, count}; Avg {f64, count}; Min and Max of fixed types as word plus valid bit. The ungrouped case (every gid 0) uses phase 6's selection-aware reductions on every selection shape. No `ScalarValue` is built.
- Min and Max over String and Bytes keep a 16-byte page view in the region; a new extreme appends its bytes to the group's page heap. A full heap is compacted into a new buffer of the same or a larger class, charged first; the page number is unchanged, so no address moves. Json, List and Tuple Min and Max keep their serialized value and decode it to compare (allocation exception, as spec 2 Q5).
- CountDistinct: a second table of the same kind keyed on (group key, value), with no accumulator, partitioned by the group key's hash. Inserting a new pair increments the group's count region. After a spill the count is rebuilt at merge from the union of pairs; a pair partition still over budget splits on the pair hash, and counts add across those disjoint splits.
- Members (`keep_group_members`): member rows appended to a member store, chained per group through a `next` column, head and tail in the group's region. Output still builds the owned `List` per group (nested-results item, spec 2); DefraDB sets this flag false (defradb.rs lower.rs:739, 948).

Finalize: groups are gathered in id order into chunks of at most 1,024; keys as views over the group pages, accumulators finalized column by column (Sum's Int64 or Float64 rule and the overflow check as today, unless open question 4 changes it); one work unit per group; yield when spent; output through `KeptResult` and `emit_output` (spec 2). Ungrouped with no input emits one row, as group.rs:465-468.

Spill and merge, one mechanism:
- A run is a partial table: group pages with keys, regions, arrival and hash. At the budget, the in-memory table is counting-sorted by partition and gathered into partition pages that are written as they are (same format in memory and in the store); the table is emptied and aggregation goes on in memory, so repeated keys are aggregated before each spill.
- `absorb(page)`: for each group on the page, find or insert by stored hash and key, then merge regions with the accumulator merge (Count, Sum, Avg add; Min, Max compare; CountDistinct through pairs); a new group keeps its key and arrival. Partials are absorbed in order (runs in spill order, workers in ordinal order), so the first group found has the smallest arrival and keeps the first-seen key.
- Finalize after a spill, per partition: absorb its runs page by page, one page resident; a partition over budget splits on the next 8 hash bits. Its finalized rows go out as a run sorted by arrival (a sort of the partition's entries by the 12-byte arrival with phase 3's store sort, arrival-stable whatever its key layout), and the partition runs are merged by arrival. Output is in arrival order, never in hash order.

### D4. Partial aggregates across workers (phase 5, operator decision 2026-12-04)

```rust
// sagax (public)
pub struct PartialAggregate { /* plan identity, layout digest, runs: Vec<Vec<PageSlot>>, charged: usize, ledger: Arc<dyn Ledger> */ }
// Send, not Sync; no Clone. Dropping it releases its pages and spill handles and its charge, one ledger write.
impl PreparedPlan {
    pub fn start_partial_in_workspace<'p>(&mut self, ws: &mut Workspace, params: &'p [ParamValue<'p>]) -> Result<QueryRun<'p>>;
    pub fn start_merge_in_workspace<'p>(&mut self, ws: &mut Workspace, params: &'p [ParamValue<'p>],
                                        parts: Vec<PartialAggregate>) -> Result<QueryRun<'p>>;
}
impl QueryRun<'_> { pub fn into_partial(self) -> Result<PartialAggregate>; } // after Step::Done of a partial run
```

- A partial run executes the pipelines up to the plan's Aggregate over the pages its host feeds; at input end it returns `Done` without finalizing. `into_partial` moves its group pages, pair pages and spilled runs into the value. The host splits the input; sagax neither knows nor checks how.
- Ownership: the pages move with the value (`PageBuf` is `Send`); the worker's pool does not get them back. Spill handles belong to the engine's `SpillStore` (`Send + Sync`). No lock and no shared write: the host moves the value through its own channel and chooses the worker that merges.
- Ledger: the charge moves with the pages, with no ledger write at handover. The merge run takes absorbed page buffers into its own pool with their charge. `start_merge_in_workspace` fails with "a partial aggregate comes from another plan or engine" unless every part has this plan's identity and the same ledger (`Arc::ptr_eq`).
- The merge run absorbs parts in vector order (ordinal = index), page by page, one work unit per group absorbed, yielding when the budget is spent (resumed with `ResumeInput::None`). It spills and finalizes exactly as D3, then runs the pipelines after the Aggregate and emits as any run. Spill merge and worker merge are the same `absorb`.
- Admitted plans: one Aggregate whose input pipelines are row-wise (scan, filter, project, unnest, lookup join, hash probe with its build side complete on each worker). Otherwise `start_partial_in_workspace` fails with "this plan cannot be split across workers: an operator before the aggregate needs all rows" (open question 6).
- Distinct, if moved onto the group table (open question 7), merges the same way.

### D5. Memory

Every page through `RunMemory` (pool first, ledger on a miss); directories, tag arrays, bitmaps, counting-sort scratch and pair buffers through `reserve_vec`, charged before allocation; per-store budget `soft_spill_budget`, then spill; a refusal spills at once. This removes the per-row CAS at join.rs:72 and group.rs:95, 181. Read-back holds one page per run plus one partition table under its budget.

## Rejected

- One directory slot per build row (today): duplicates lengthen every chain and repeat the key compare per duplicate.
- Tags, slots and rows in one array of structs: the tag scan would stride over addresses.
- A hash function per table, per path or per tier: two functions over one table miss rows (phase 0, C2, C3).
- rapidhash through `Hasher` over `ScalarValue`: needs an owned value per key and one call per value. The algorithm is kept; only this way of calling it goes.
- A hash function of our own for fixed-width keys: the operator chose rapidhash v3.
- Partitioned group pages from the start: P pages per table on the unspilled path, which is DefraDB's.
- Serialized records in the spill (today): pages are written and read as they are.
- Raw rows after the first spill (today): repeated keys are aggregated before each spill instead.
- Rehash in one call: work in proportion to the table inside one `resume` (2.4).
- Output in partition order after a spill: order would depend on the hash (2.12).
- A sagax-owned thread or a shared table across workers: 2.9 and the rejected forks.

## Formal artefacts

Gates: `just tla` (spec 2 makes it run every `${m}_red*.cfg`; the model list gains `HashJoin` and `GroupTable`) and `just lean` (no `sorry`, `admit`, `axiom`).

TLA+:
1. `proofs/tla/HashJoin.tla`, new. Constants: `BuildKeys`, `ProbeKeys` (small keys, duplicates and NULL), `Kinds` (all six; Init picks one, so one config checks every kind), `GrantPages`, `RowsPerPage`, `Budget`, `Bug` in {"none", "TwoHashes", "ProbeBeforeSeal", "PartitionOrder", "DropNullRight"}. Variables: `phase` in {"Build", "Seal", "Probe", "Drain", "Merge", "Done"}, `store`, `dir`, `buildParts`, `probeParts`, `runs`, `matched`, `out`, `held`, `charged`, `work`, `cursor`. Actions: `AppendBuild`, `EnterSpill`, `SealStep`, `ProbeStep` (one candidate, spends `work`), `SinkFull`, `Yield`, `HostResume`, `SpillProbe`, `JoinPartition`, `DrainUnmatched`, `MergeRuns`, `Finish`.
   - Invariants: `OutPrefixOfReference` (`out` is a prefix of `RefJoin(kind)`, the reference definition, order included); `DoneEqualsReference`; `ProbeAfterSeal`; `ChargedCoversHeld`; `HeldWithinGrant`; `ZeroLeakAtDone`. Liveness `Completes == <>(phase = "Done")` under weak fairness of `HostResume` and the rest.
   - `HashJoin.cfg` (Bug "none", spill forced); red configs `HashJoin_red_two_hashes.cfg` (the probe routes by another function; violates `DoneEqualsReference`), `HashJoin_red_probe_before_seal.cfg` (violates `OutPrefixOfReference`), `HashJoin_red_partition_order.cfg` (runs emitted in partition order; violates `OutPrefixOfReference`), `HashJoin_red_drop_null_right.cfg` (violates `DoneEqualsReference`).
2. `proofs/tla/GroupTable.tla`, new. Constants: `Inputs` (one sequence of (key, value) per worker), `GrantPages`, `Budget`, `Bug` in {"none", "AbsorbOutOfOrder", "AbsorbTwice", "ReleaseOnHandover", "PartitionOrder"}. Variables: per worker `table`, `runs`, `wphase`; `inFlight` (partials the host holds); merge `mtable`, `mruns`, `out`; `owner` (page -> worker, host, merge, pool or released); `held`, `charged`, `work`. Actions: `Update`, `SpillRun`, `PartialDone`, `Handover` (host moves a partial; the only cross-worker step), `Absorb`, `SplitPartition`, `FinalizePartition`, `MergeByArrival`, `Yield`, `HostResume`, `Drop`.
   - Invariants: `OutPrefixOfReference` (first-seen order of the concatenated inputs, first key value, Count and Int Sum exact); `DoneEqualsReference`; `PageSingleOwner`; `ChargedCoversHeld`; `HeldWithinGrant`; `ZeroLeakAtDone`; liveness `Completes`.
   - `GroupTable.cfg` (2 workers, spill forced); red configs `GroupTable_red_absorb_out_of_order.cfg`, `GroupTable_red_absorb_twice.cfg`, `GroupTable_red_partition_order.cfg` (each violates `OutPrefixOfReference` or `DoneEqualsReference`), `GroupTable_red_release_on_handover.cfg` (violates `ChargedCoversHeld`).
3. No change to `KeptStore.tla` (page lifecycle, spec 2) or `PipelineDriver.tla`.

Lean (`proofs/lean/SagaxProofs`, imported from `SagaxProofs.lean`):
4. `JoinTable.lean`, new. A directory of `cap` slots with linear probing as a function of a hash `h` and key equality `eq`, hypothesis `hash_respects_eq : eq a b -> h a = h b`. `build_then_probe_eq_filter`: if `cap` exceeds the number of distinct keys, probing a non-null key returns exactly `rows.filter (eq k)` in build order. `tag_check_never_misses`: `tag (h a) != tag (h b) -> not (eq a b)`, so filtering by tag first drops no match. `null_key_never_matches`. `join_eq_reference`: probe plus drain equals the reference definition for each of the six kinds. `merge_sorted_runs_eq`: merging runs that split a list sorted by a unique key gives the list (spilled order).
5. `GroupTable.lean`, new. An accumulator as a monoid with `update v = merge (single v)`. `update_eq_reference`: feeding rows gives the groups in first-seen order, the first key, each accumulator the fold of its values. `absorb_partials_eq_concat`: absorbing `T xs1, ..., T xsn` in order equals `T (xs1 ++ ... ++ xsn)`, order and keys included; spill runs are its corollary `spill_runs_eq`. `partition_merge_by_arrival_eq`. `countDistinct_pairs_eq`: pairs-table counts equal the size of `distinctUnion` (from `mem_distinctUnion`).
6. `AccumulatorLaws.lean`, extended: `fold_append_eq_merge` for Count, Int Sum, Avg (Int sum, Nat count), Min, Max; `sum_range_check_order_free` if open question 4 is accepted.
- Assumed, not proved: that the Rust primitives compute the Lean `h` and satisfy `hash_respects_eq` (checked by pbt `primitives.rs` and the `key_hash` property); f64 Sum and Avg (not associative; open question 5); page encoding (spec 2 `KeptStore.lean`).

## Public API changes

1. sagax-simd: `SimdTable::{hash_i64, hash_f64, hash_ts, hash_bool, hash_view}`, `hash_word`, `HASH_SEED`, `NULL_WORD`.
2. sagax-core: `ScalarValue::key_hash`; its contract (`total_cmp` equal implies equal `key_hash`) documented.
3. sagax-vm: removed `HashJoinTable`, `ExternalHashGroupBy`, `GroupFinalizeCursor`, `NativeHooks::key_hash`; new crate-internal `JoinTable`, `GroupTable`, `hash_key_columns`.
4. sagax-jit, sagax-cache: `KernelClass::KeyHash`, `CompileSpec::KeyHash` and its two helpers removed; class id 2 stays reserved in `.sgax`; the codegen epoch rises, so old native records become misses.
5. sagax: `PartialAggregate`, `PreparedPlan::start_partial_in_workspace`, `PreparedPlan::start_merge_in_workspace`, `QueryRun::into_partial`. `Step`, `ResumeInput` and `RowSink` do not change.

## What the host must change

- defradb.rs: nothing for its grouped and ungrouped Aggregate over row pages of 256 documents beyond spec 2's sink change; no joins today. Results change only where an open question is answered so: an Int Sum whose running total leaves i64 but whose total fits (question 4).
- To aggregate one query on several workers (optional): each worker calls `start_partial_in_workspace` over its share of the pages, runs the `resume` loop, calls `into_partial` and hands the value to one worker through the pool's own channel; that worker calls `start_merge_in_workspace` with the parts in input order and runs the `resume` loop with its sink.
- benches/datafusion (with the agent editing that crate): `Query::Groupby` above one thread can use the partial API in place of its `GroupbyFinal` plan; the sinks follow spec 2.

## Steps

Each leaves the gate green and updates its formal artefact in the same step.
1. Hash primitives on every tier, `hash_word`, `key_hash`; pbt: tiers equal scalar; `total_cmp` equal implies equal hash. No formal artefact changes.
2. `hash_key_columns` replaces rapidhash in join.rs, group.rs and group_fast.rs (old structures stay); KeyHash class, hook and helpers removed; the `vertexia:` note at state.rs:40 deleted.
3. `JoinTable`: build into the store, budgeted seal, tags and chains, vectorized probe, pair buffer and output chunks, all six kinds, NULLs, packing before the probe, `ProbeCursor`, candidate budget, partitioned spill, recursion, segment fallback, ordered run merge. Replaces `HashJoinTable`, `join_spill.rs`, `eval_hash_join_over_table` and the drain in exec.rs. Lean `JoinTable.lean`; TLA `HashJoin.tla` and its five configs.
4. `GroupTable`: layout, incremental growth, update for every key shape, regions, string Min and Max with heap compaction, CountDistinct pairs, members, budgeted finalize to `KeptResult`, pre-aggregated partition spill, `absorb`, recursion, arrival merge. Replaces `ExternalHashGroupBy`, `group_fast.rs`, `GroupFinalizeCursor`, `Accumulator` serialization and `fill_agg_inputs`. Lean `GroupTable.lean` and `AccumulatorLaws.lean`; TLA `GroupTable.tla` with one worker and its red configs except handover.
5. Partial aggregates: the API of D4, plan admission, ledger identity check. TLA `GroupTable.cfg` at two workers and `GroupTable_red_release_on_handover.cfg`.
6. Answers to open questions 4 and 7, if accepted (reference Sum rule; Distinct and SetOp on the group table).
7. STATUS.md (allocation exceptions, deferrals), the programme's status table, DECS.

## Tests

Each fails before its step, confirmed by running it first:
- `tests/tests/zero_alloc_join_group.rs` (counting allocator, as zero_alloc_hot_hit.rs): warm Workspace; join with Int64, String (40 bytes) and (Int64, String) keys, build 10k rows, probe N and 2N rows; group by the same shapes and ungrouped, Count, Sum, Avg, Min, Max (String Min and Max included); DFV row pages of 256 documents and lent batches. Allocations of the 2N run minus the N run: 0 with retained pages.
- Ledger: a counting ledger shows `try_reserve` calls per run bounded by pages and directory grants plus a constant, not by rows.
- Differential against `ReferenceEvaluator`, order included (pbt/tests/blocking_ops.rs, spill.rs, tests/tests/phase6_blocking_and_spill.rs): six kinds, with and without ON filter; NULL keys on each side; duplicates (none, many, one key with more rows than a chunk and than the budget); Int64 against Float64 keys (3 and 3.0, -0.0 and 0.0, NaN); strings equal in their first 4, 12 and 16 bytes; group key shapes as above, first-seen key, empty ungrouped input, CountDistinct; budgets forcing no spill, spill, recursion, the segment fallback; every row budget 1..=n for small n; sinks yielding every j rows; packing thresholds 0 and 1. Order after a spill fails today.
- Output chunks never exceed 1,024 rows (a sink asserting it; fails today at stages.rs:276).
- Budget: a probe row matching 100k build rows, seal and finalize of 100k groups, and a merge of 4 partials each return within `budget + chunk_cap` units per call.
- Partials (pbt): input cut at every point into 1 to 4 parts, merged, equals one run and the reference; parts moved across `std::thread` in a test; a dropped part leaves the ledger at 0; a part from another plan is refused.
- Hash: pbt/tests/primitives.rs, every tier of every hash primitive equals scalar at every length and offset; `key_hash` equals the primitive on every cell type.
- Builds: wasm32 and `--no-default-features`; proofs: `just tla`, `just lean`.

Most at risk: tests/tests/native_key_hash_tables.rs (rewritten: the class is gone), crates/sagax-vm/tests/vm_tests.rs, sagax-cache/tests/cache_tests.rs:152, 299-306, sagax-jit/tests/jit_tests.rs:307, pbt/tests/{spill,blocking_ops,native,parity_three_way}.rs, benches/datafusion/src/sagax_side.

## Measurements

No number is predicted. Lines that should move: benches/benches/analytics_ops.rs `hash_join_50k_orders_x_10k_customers`, `agg_groupby_50k_rows_1k_groups_3aggs`; workload_e2e.rs `e2e_hash_join_5kx2k`, `e2e_groupby_sum_10k`; comparison crate `Query::Join` and `Query::Groupby` at 1M, 10M and 100M rows, one thread and several (partials), with peak ledger bytes and spill bytes; allocation and ledger-call counts per run. DefraDB shape: new workload_e2e.rs lines for grouped (String key) and ungrouped aggregates over DFV row pages of 256 documents; `e0_proxy_dfv_row_pages_100k_10pct` and `e2e_warm_workspace_1row_hot_hit` must not regress.

## Deferred

- Packing threshold from each operator's own counts (2.12): today's knob `compact_threshold` (sagax-vm/src/state.rs:64, 75) stays; needs E5's starting point.
- LookupJoin output as views (spec 1 rule P3 hands it here): its answers arrive as owned rows (form unverified); same pair-gather output once read.
- NestJoin on the join table, RankFusion, streamed member lists (nested-results item), Json, List and Tuple Min and Max without owned values.
- Named by the master plan: prefetch probing; spill as a step of the effect protocol (spec 2 Q2).

## Open questions for the operator

1. Join order after a spill. 2.12 says output order never depends on a hash; restoring it costs writing the spilled join's output as runs and merging them. Alternative: define join order as unspecified once spilled and test as multisets. Recommended: restore it, as the plan says; the cost falls on the spilled path only.
2. Native `KeyHash`. It is unused today and a second hash. Recommended: delete it now; phase 8 adds a key-shape loop only where measured faster, built from the same primitives.
3. Work unit for a probe: spec 1 Q4 counts admitted rows only, so one row matching a million build rows runs unbounded in one call. Recommended: also one unit per candidate pair examined.
4. Int Sum overflow. The reference fails on a running total outside i64; partials and spills cannot reproduce a running total. Recommended: accumulate in i128 and fail only when the total leaves i64, in the engine and the reference alike (a result change).
5. f64 Sum and Avg are not associative, so a spilled or merged result can differ from the sequential fold in the last bits. Recommended: keep the sequential order within a run (bit-exact unspilled), state "equal up to rounding" after a spill or merge in the docs and tests; alternative: an exact wide accumulator, paid on every update.
6. Partial mode admits only plans whose operators before the Aggregate are row-wise and fails others at start. Recommended: accept; such a plan cannot be split by input.
7. Distinct and SetOp (Union, Intersect, Except) return the ledger's refusal as an error instead of spilling (join.rs:471, 540; NestJoin 383, RankFusion 654). Recommended: run them on the group table in phase 5 (no accumulator; two counts for SetOp), which gives spill and merge for free.
8. Hybrid hash join (one partition kept in memory after a spill) and a host-set hash seed against crafted collisions: the plan is silent on both. Recommended: neither now; revisit with measurements.
