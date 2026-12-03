# Phase 6: primitives

Read at commit dd6561a (branch vclq/readiness), 2026-12-04. Parent: [../performance-conformance.md](../performance-conformance.md). Evidence: [../performance-conformance-audit.md](../performance-conformance-audit.md) (primitive inventory, interpreter per expression class, list 3). Builds on [1-scan-path.md](1-scan-path.md) (operands, lent `Buf` and `ValidityBitmap`, per-run parameter tables) and [7-row-decode.md](7-row-decode.md) (`SlotTable`, `convert_slot`). Nothing was built, run or measured for this spec.

## Plan text restored

- 2.12 who does which work: "Arithmetic, comparison and selection over fixed-width vectors | A SIMD primitive | The same primitive, called"; "A filter of several parts over strings and other variable-length values | One primitive per part, with a selection written between parts | One loop that leaves a row at its first failing part".
- 2.12 primitives: "A primitive is a Rust function over whole vectors with a selection. There is one set per CPU tier: scalar on every target, SSE2, AVX2 and AVX-512 on x86_64, NEON on aarch64, `simd128` on wasm32." "Nothing is chosen per row or per call." "The default is the widest tier the CPU reports and CI has tested. A tier no CI machine ran stays off." "The interpreter reaches a primitive by opcode and generated code reaches it through the context table, so each is written, tested and tuned once." "A dialect function has the same form: whole vectors and a selection in, a vector out, so one call serves a chunk. sagax ships an adapter for a host that only has a function of one value." Fused: "The lowering picks it when the shape matches, and the bytecode names it, so bytecode stays the same on every target ... each stays only where E5 measures it faster."
- 2.12 vectors: "chunks of at most 1,024 rows"; "Survivors of a filter are marked in a selection vector. When most rows survive, computing every row and marking survivors in a bitmap can be faster. That form is added per primitive only after E5 finds the crossover on that CPU tier, and it is then chosen per chunk from the share of rows that survived the chunk before." "The parts of a filter are reordered while it runs: the part that drops the most rows per unit of cost goes first. A function's cost class is declared by the dialect; the counts are the run's own. A part that can return an error is never moved, and no part moves across it, so the same rows fail as in the written order." "The answer never depends on a choice."
- 2.3: "Most comparisons end at the first 4 bytes."; copy table "A column the host lends | None for values and validity"; "Argument values | None".
- 2.5: "Its primitives are SIMD kernels chosen for the CPU"; "It calls the same primitives"; "Both tiers are the same function over the same state"; "A scalar function is one Rust function in the dialect, written over whole vectors (2.12). Both tiers call it."; "Integer division, remainder and float to integer conversion go through checked helpers or saturating instructions".
- 2.1: Dialect owns "Scalar functions and operators: signatures, null rules, ordering, error values". 3.1: a SIMD primitive slower than scalar on a tier: "That tier of that primitive is dropped; the scalar one is always there". Phase 3 gate: "every CPU tier of every primitive equal to the scalar one". Phase 5 gate: "a kernel class ships only where it is faster".

## Today

Paths under `crates/`. Costs are read from code, not measured.

1. Table. `SimdTable` (sagax-simd/src/lib.rs:42-101) holds whole-slice functions. Arithmetic and reductions take no selection and no validity (46-62, 83-94). The only selection-aware entries, `filter_{i64,f64}_selected` (75-78), are `scalar::` on every tier (x86/sse2.rs:28-29, x86/avx2.rs:28-29, x86/avx512.rs:28-29, aarch64.rs:28-29, wasm.rs:28-29). `checked_mul_i64` is scalar everywhere (avx2.rs:18 and peers); NEON delegates `mul_i64` and checked add and sub (aarch64.rs:15-18) and `filter_f64_col` and `filter_f64_param_bitmap` (aarch64.rs:253-259); SSE2 delegates `filter_i64_param` and `filter_i64_col` (sse2.rs:22, 26), the one E5 tier decision (docs/decs/phase0-derisking.md:105). Missing on every tier (audit): string and bytes compare, prefix, LIKE, IN, bool, validity, div and rem, cast, mask to indices. The only tier test runs fixed vectors, no selection, no validity (sagax-simd/tests/simd_tests.rs:5-60). Default cap is `SimdTier::Avx512` (sagax/src/engine.rs:117), not "the widest tier CI tested".
2. Compare. `try_eval_fused_filter_in_place` (sagax-vm/src/interpreter/helpers.rs:313-456) is SIMD only for Int64, Timestamp and Float64 against a parameter of the same type with all rows valid; a non-flat index selection calls the scalar `filter_*_selected` (372, 421); any null switches to a per-row closure (378-383, 426-430); Bool and String run per row (433-453). In a projection `eval_fused_col_cmp_param` (482-560) is SIMD only on a flat, all-valid chunk, allocates the index `Vec` per call (507, 522), and otherwise calls `get_scalar` and `eval_binary_non_null` per row with a fresh `ChunkArena` (546-557). The filter fast path is taken only when the part is a single `FusedColCmpParam` (interpreter/mod.rs:122-143); `FusedColCmpCol` (lowered at lower/expr.rs:172-185) has none.
3. Arithmetic. `eval_binary_vectors` (helpers.rs:563-741) uses SIMD only for Int64 or Float64 Add, Sub, Mul on a flat, all-valid chunk (574-615). After any filter, with any null, for Div, Rem and Neg (eval.rs:186-221), and for mixed Int64 and Float64, it runs `get_scalar` plus `eval_binary_non_null` per row (699-737). Timestamp arithmetic does not type-check: arithmetic needs `is_numeric` (sagax-plan/src/checker.rs:593; sagax-core/src/types.rs:101-103 is Int64 or Float64 only), so no plan reaches it.
4. Reference rules (sagax-plan/src/reference/expr.rs): a NULL operand gives NULL (57-63); Int64 Add, Sub, Mul are checked ("integer add overflow" and peers, 423-443); Div and Rem fail on a zero divisor ("division by zero", "remainder by zero") and on `i64::MIN / -1` ("integer div overflow", "integer rem overflow") (445-465); mixed operands go through `as_f64`, which is `i as f64` (591-598); compares call `dialect.compare` and `dialect.equals` (403-421), whose defaults are `total_cmp` with an exact `cmp_i64_f64` for mixed numbers (sagax-core/src/plugs/dialect.rs:89-115; types.rs:360-365, 719-747). The reference filter stops a row at its first part that is false or NULL (reference/mod.rs:153-171); `And` with a NULL left still evaluates the right (expr.rs:29-41), while lowering flattens `And` into parts (lower/mod.rs:15-23, 283). Whether a fallible right part makes the two disagree is unverified.
5. Conjunctions and forms. Later parts run on the survivors only through `filter_*_selected` (scalar) or `filter_in_place` closures; other parts evaluate the whole expression with an active bitmap and a `ChunkArena` per part (interpreter/mod.rs:145-202). Bitmap or index form is chosen from the current share before each part (`should_use_bitmap`, helpers.rs:265-269) against one knob, 0.32 (vm/src/state.rs:76), measured on AVX-512 only (phase0-derisking.md:107-121). `filter_last_selectivity` is written (interpreter/mod.rs:79-90, 254-255) and only exposed (driver/mod.rs:223-226). The bitmap form is not cheaper to keep: `set_from_bitmap` also unpacks every index (sagax-data/src/bitmap.rs:335-365), and `filter_in_place` in bitmap mode rebuilds the bitmap per bit (461-499). Reordering (interpreter/mod.rs:223-251) keeps fallible parts fixed as 2.12 says, weights cost classes 1, 4, 16 (27-33) and sorts with the stable `sort_by`. The native `MultiFilter` runs first and skips the counters (86-94).
6. Strings. `StringView` holds the length, a zero-padded 4-byte prefix and either 8 more inline bytes or a pointer (sagax-data/src/string_view.rs:117-131); `eq_bytes` and `cmp_bytes` already end at the prefix when it differs (158-189); inline equality compares all 12 bytes, which relies on every constructor zero-filling the padding (73-75). Every string compare, IN and LIKE is a per-row loop (helpers.rs:440-453, 658-677; eval.rs:222-283). IN takes its hash path only when the dialect's digest equals the standard dialect's (interpreter/prepared.rs:179); any host dialect, DefraDB's included, scans every item through `dialect.equals` per row (199-202, 235-241). The fused compare ignores `dialect.compare` entirely (helpers.rs:313-456), so a host whose order differs on these types already disagrees with the reference there.
7. Bool is one byte per row (sagax-data/src/vector.rs:14); a lent Bool column is unpacked per chunk (sagax-data/src/input.rs:303-325; phase 1 Q2 deferral).
8. Casts call `cast_value` per row (eval.rs:284-297; reference/expr.rs:550-588). Dialect functions: `eval_call_dialect_vec` (interpreter/eval_ext.rs:539-584) builds `Vec<Vec<ScalarValue>>` per chunk (550), then `eval_vector` (plugs/dialect.rs:51-85), whose default allocates an argument `Vec` per call (62) and calls `eval_scalar` per row. Arguments reach plugs through phase 1's per-run `ParamCache` (phase 1 Q3 deferral).
9. Native code calls none of these primitives: `HelperTable` (sagax-jit/src/helpers.rs:16-35) holds per-row helpers (checked div and rem, view eq and cmp, canonical f64 compare), separate functions from sagax-simd's.

## Design

One design: every primitive is one scalar element function, a selection driver, and optional SIMD bodies per tier, reached through one C-ABI table that the interpreter and generated code both call; the filter stage chooses each part's selection form from the previous chunk's counts; strings, bools, casts and dialect functions take the same vector-and-selection form.

### Selections, bits and the table

```rust
// sagax-core/src/vector.rs (new); sagax-data re-exports. StringView moves here too (it needs nothing from sagax-data).
#[repr(C)] #[derive(Clone, Copy)] pub struct BitsRef { pub ptr: *const u8, pub bit_offset: u32, pub len: u32 } // null ptr: all ones
#[derive(Clone, Copy)] pub enum Sel<'a> { All(u32), Idx(&'a [u16]), Bits(&'a [u64], u32) }
pub enum SelOut<'a> { Idx(&'a mut [u16]), Bits(&'a mut [u64]) }          // sized to the chunk; a primitive returns the count
pub enum NumIn<'a, T> { Col(&'a [T], BitsRef), Scalar(T) }               // either side; a NULL parameter never reaches a primitive
pub enum CmpOut<'a> { Filter(SelOut<'a>), Bool { vals: &'a mut [u64], valid: &'a mut [u64] } }
pub struct PrimError { pub row: u16, pub kind: PrimErrorKind }          // DivZero, RemZero, Overflow(op), Cast(..)
// sagax-simd: one #[repr(C)] table of `unsafe extern "C" fn(*const Args) -> u32` entries per tier, plus safe wrappers that
// check lengths once and call the entry. SimdTable keeps its name; its fields change.
```

- `BitsRef` is what phase 1's `ValidityBitmap::abi()` returns, and one function, `word_at(BitsRef, w)` (phase 1's `word`), reads 64 rows at any bit offset without reading past the buffer. Validity, lent Bool values and selection bits all go through it.
- `SelectionVector` (bitmap.rs:274) gains a true bits form: words plus a popcount, no index list. Indices are built only where a consumer needs them: before the sink (a host never sees bits), before packing (stages.rs:500-511) and before `NeedKeys`. `Sel::All` is today's flat selection.
- A primitive's input form picks its body: `Idx` runs the indexed body (per selected row; a gather where the tier has one), `All` and `Bits` run the block body (64 rows per step, mask = compare bits AND validity words AND selection word, skipping zero selection words). Output is a selection in either form or a Bool value with validity. The scalar tier has both bodies; a SIMD body exists only where the gate (below) records it faster than scalar on that tier, so "the scalar one is always there".
- A primitive never panics and never traps: lengths are checked in the wrapper, inactive lanes use safe operands, and the C entry returns a status that the wrapper turns into `SagaxError::Execution` with the reference's message.

### Compare and arithmetic: Int64, Float64, Timestamp

- Compare: `cmp_i64` and `cmp_f64`, each with column-column and column-parameter forms through `NumIn`, six `CmpKind`s, both outputs. Timestamp uses `cmp_i64` (same storage, and `total_cmp` orders it as `i64`, types.rs:373). Float64 uses the canonical order of `canon_f64_cmp` (types.rs:683). A row passes only where selected and both sides valid; a value output marks unselected rows NULL, as today (helpers.rs:699-703).
- Arithmetic: `arith_i64` for Add, Sub, Mul, Div, Rem and Neg, checked; `arith_f64` for the same, IEEE (no errors; Rem is Rust `%`). Output validity is selection AND both validities. Error rule: a row errs only if it is selected and both operands are valid; the primitive returns the lowest such row of the chunk with its reference message (`division by zero`, `remainder by zero`, `integer div overflow` for `MIN / -1`, `integer rem overflow` for `MIN % -1`, `integer add/sub/mul overflow`, `negate overflow`). Block bodies compute every lane with wrapping operations and a divisor forced to 1 on lanes that are inactive, zero, or `MIN / -1`, then AND the failure mask with the active mask; values under nulls and unselected rows are never reported. No listed tier has 64-bit integer SIMD division, and none but AVX-512 has a 64-bit multiply with a usable overflow test, so `Div`, `Rem` and checked `Mul` start with the scalar body on every tier and get a SIMD body only if one is measured faster.
- Timestamp arithmetic stays unbuilt: no plan type-checks (Today 3). If the checker ever allows it, `arith_i64` covers its storage.
- The interpreter's `Binary`, `Unary`, `FusedColCmpParam` and `FusedColCmpCol` call these on any selection and any validity, through phase 1's operands; the `flat_all_valid` gates and the per-row branches for these types are deleted. IS NULL and IS NOT NULL are word operations on validity.

### Conjunctions, form choice, reordering

- Every filter part runs on the survivors of the parts before it, through the primitives above (or the string, IN, LIKE and Bool ones below); a part without a primitive evaluates its expression under the current selection as today.
- Form per part, per chunk: the run keeps, per filter and part position, the share of the chunk that entered that part in the previous chunk (from the evals and drops it already counts). If that share is at or above the gate's crossover for that part's primitive on this tier, the part gets the block body and the part before it writes bits; otherwise indices. A primitive with no measured crossover always runs indexed. The first chunk of a run runs indexed. `ExecutionKnobs::bitmap_threshold` and `selection_mode` become test overrides that force a form.
- Reordering keeps today's rule (2.12 as worded): drops per evaluated row divided by the part's cost weight, fallible parts fixed and fencing their segment. The sort becomes `sort_unstable_by` with the part index as last key, which never allocates. Cost weights: open question 4.

### Bool as packed bits

`ColumnData::Bool` holds bits in the same lent-or-owned storage as validity (phase 1 `LentBits`), so a lent Arrow Bool column is bound in place at any bit offset (phase 1 Q1 adds `bits_offset`) and the phase 1 Q2 unpacking is removed. Primitives: a Bool part filters as `sel &= V & N` per word; `and3`, `or3`, `not3` implement the reference's three-valued logic on (value, validity) words; Bool equal or not equal to a parameter is `V xor not p`. Compares in value form, casts and dialect outputs write bits. `LogicLazy` (eval_ext.rs:148) evaluates its fallible right side only under the selection of rows the left side leaves undecided. Readers use `bool_at(i)` and `word(w)`; this is one form everywhere (open question 3).

### Strings and bytes over 16-byte views

- Equality, parameter or column: compare the first 8 bytes of the two views (length and prefix) as one `u64`; unequal decides false; equal with length at most 12 decides on the second 8 bytes; otherwise compare the bytes behind the pointers. Order: compare the prefixes as big-endian `u32`; unequal decides; equal with both lengths at most 4 decides on length; otherwise full byte compare. This is `cmp_bytes` (string_view.rs:177-189) as a primitive; block bodies load view heads at a 16-byte stride and leave only head-equal long rows to the per-row tail.
- The parameter's view is built once per run from the borrowed argument (phase 1 tables), so nothing is copied.
- LIKE, per `PreparedLike` shape (spec 1 keeps them as byte ranges of the pattern): Exact is equality; Prefix rejects on length, then on the first `min(4, |p|)` bytes of the head, then compares the rest; Suffix and Contains search the bytes per row; Wildcard runs a backtracking matcher over bytes that steps one UTF-8 character for `_` and on backtrack; case-insensitive runs the same matcher over the lowercase character stream, positions kept as (byte offset, index inside `to_lowercase`), so nothing is collected per row. All equal `like_match` (reference/expr.rs:470-500) on every valid UTF-8 input.
- IN: the per-run table of phase 1 (fixed-width sets; for String and Bytes an open-addressing table of item indices into the borrowed list) is probed per vector under the selection. Each slot keeps the item's 8-byte view head beside the index, so a probe compares the head before item bytes; build and probe hash with one function. A list no longer than the gate's small-list length is probed by broadcast compares OR-ed across items. A list that mixes Int64 and Float64 items keeps today's cross-type probe (prepared.rs:245-275) per row: the mixed-type question below. Three-valued result as today (prepared.rs:233-299).
- Equality, order and IN use these primitives only for types on which the dialect declares the engine's order; otherwise they call `dialect.compare` and `dialect.equals` per selected row, the reference's path. The digest test at prepared.rs:179 is replaced by that declaration (open question 2).

### Casts in vector form

Casts are engine code (`cast_value`), so they become primitives with the same selection and error rule: Int64 to Float64 (`as`), Float64 to Int64 (saturating `as`, NaN to 0, as Rust and 2.5 require; a tier whose instruction differs fixes those lanes up), Int64 and Timestamp both ways (an operand alias, no copy), String to Bytes (same views), Bytes to String (UTF-8 checked per selected valid value), String to Int64 or Float64 (`str::parse`, error message as today), numbers and Bool to String (formatted into a stack buffer, then a view into the run's arena; short results inline).

### Dialect functions in vector form

```rust
pub enum ArgVec<'a> { Col(ColRef<'a>), Param(ParamValue<'a>) }
pub enum ColRef<'a> { Null, Bool(BitsRef, BitsRef), Int64(&'a [i64], BitsRef), Float64(&'a [f64], BitsRef), Timestamp(&'a [i64], BitsRef),
                      Str(&'a [StringView], BitsRef), Bytes(&'a [StringView], BitsRef), FixedVector { dim: u32, data: &'a [f32], valid: BitsRef },
                      Other(&'a [ScalarValue]) }                         // Json and List, materialized as today
pub struct OutVec<'a> { /* typed slice or bits, validity words, and a `&mut dyn ByteArena` for new bytes */ }
pub struct ScalarScratch { /* private: pooled ScalarValue columns, output and argument slots, kept per run */ }
trait Dialect { /* ... */
    fn eval_columns(&self, id: FuncId, args: &[ArgVec<'_>], sel: Sel<'_>, out: &mut OutVec<'_>, scratch: &mut ScalarScratch) -> Result<()> {
        /* provided: fill scratch's ScalarValue columns for selected rows, call self.eval_vector, write out */ }
}
```

- The VM calls `eval_columns` once per chunk with borrowed columns and borrowed parameters. The provided body reproduces today exactly, including a host's own `eval_vector`, with the per-call `Vec`s moved into the per-run `ScalarScratch` (its owned argument copies stay inside the provided body only). A host that overrides it reads lent columns and arguments in place and writes the output with no per-row value. `VectorAdapter` gains the same signature. `strict_null` and `fallible` keep their meaning; errors follow the same lowest-selected-row rule.
- This closes phase 1 Q3 for dialect functions and casts. Json and List values passed to `compare` and `equals` still go through the per-run cache (Deferred).

### Fused shapes and the gate

- Today: `FusedColCmpParam` (SIMD only flat and all valid), `FusedColCmpCol` (no filter path), native `MultiFilter` (phase 8). After this phase a plain `Binary` over a column and a parameter calls the same compare primitive, so what fusing still saves is writing the selection directly instead of a Bool register that a second step turns into a selection. Both fused opcodes do that when they are a whole filter part.
- Decode and compare: a new `RegInst::FusedSlotCmpParam { col, op, param }`, lowered when `col` is a predicate-only field of a staged row source. On a row page its handler either runs `decode_cmp_slot` (reads the field from phase 7's `SlotTable` for the selected rows and compares without writing the column; rows in `Miss` state go to the fallback first, exactly as `convert_slot` does) or `convert_slot` followed by the compare primitive; on a column batch it is the plain compare. The opcode is the same on every target; only the handler's choice differs. `BYTECODE_VERSION` (sagax-core/src/lib.rs:25) becomes 3, so cached plans are lowered again.
- The gate: `crates/sagax-simd/src/gate.rs` holds, per tier, which SIMD bodies ship (per primitive and body), each primitive's bitmap crossover (or none), each fused shape's on or off per input form (lent batch, each row layout encoding), the small-list length for IN, and the cost weights. A fused shape is on only where its microbench beats the unfused sequence beyond the run-to-run spread at every selectivity of the sweep at the default chunk size; a split result goes to the operator. Every entry cites the bench line and a row in the decisions log with machine, commit and numbers. A tier no machine has run keeps scalar bodies, no bitmap form and no fused shape, and the default `max_simd` becomes the widest tier with a recorded run.

### Native tier (phase 8)

The context table gains a pointer to the engine's selected primitive table; generated code calls the same `extern "C"` entries the interpreter's wrappers call, so fixed-width parts run the same function in both tiers (2.12 row 1). The one-loop string filter of 2.12 row 3 calls the scalar element functions (view compare, prefix, canonical f64 compare, checked div and rem); `HelperTable`'s helpers become thin `extern "C"` shims over those same functions, so no second implementation exists. Selection form is part of the state at a tier switch; the driver converts bits to indices if the receiving code takes only indices. `helper_table_digest` covers the new table layout and the codegen epoch is bumped.

### Mixed Int64 and Float64 operands: not adopted

The plan is silent. Options, with costs read from code:
- A, promote inside a primitive: `cmp_i64_f64` lane by lane (exact: NaN, infinities, range, then integer part and fraction, types.rs:719-747) and mixed arithmetic converting the Int64 lane with `as`. Equals the reference; a new primitive family per tier and a Lean statement for the exact compare.
- B, a cast primitive then the same-type primitive: exact for arithmetic (the reference itself uses `i as f64`, expr.rs:594), one extra pass into a pooled register, no new family. Wrong for compare: casting rounds above 2^53, so `2^53 + 1` compared with `2.0^53` is Greater in the reference and Equal after the cast.
- C, today: per-row `get_scalar` and `eval_binary_non_null` (helpers.rs:699-737); no allocation for numbers, no SIMD, and the fused lowering is skipped (lower/expr.rs:113-117).
- D, for a column against a parameter only: rewrite the compare once per run into an exact Int64 compare (bound by floor or ceiling, NaN and infinities decided once), then `cmp_i64`. Covers no column-column case.

## Rejected

- A separate primitive set for the native tier: two implementations that must agree.
- Gating SIMD bodies on a constant per tier without a measurement: 3.1 drops an unmeasured tier.
- A per-row virtual call for dialect outputs: one call per chunk is the plan's form.
- Keeping indices alongside bits in the bits form: the unpack per part is the cost the form exists to avoid.
- Choosing the form from the current chunk's share: 2.12 says the chunk before, and the current share is known only after the work.
- Converting Bool to bytes on input: a copy the copy table does not list.
- A bytecode that differs per tier for fused shapes: 2.12 keeps bytecode the same on every target.

## Formal artefacts

Lean, under proofs/lean/SagaxProofs, imported from SagaxProofs.lean, no `sorry`, `admit` or `axiom`:
- `SelectionForms.lean` (step 1): `idxToBits`, `bitsToIdx`, `rowsOfIdx`, `rowsOfBits` over rows below `n`; `idx_bits_same_rows`: for a strictly increasing index list below `n`, `r ∈ idx ↔ (idxToBits n idx).get r`; `bitsToIdx_idxToBits` and `idxToBits_bitsToIdx` (round trips); `and_bits_rows`: word AND of two bit forms denotes the intersection; `all_rows` for the flat form.
- `Primitives.lean` (step 2): a primitive is modelled as its block body (dense compute, then the mask of selection, validity and compare) and the reference as the element function mapped over selected rows. `cmp_block_eq_map`: for any total compare on any element type and every selection form, the surviving rows are exactly the selected rows with both sides valid and the compare true. `arith_block_eq_map` over `Int` restricted to the `i64` range with checked Add, Sub, Mul, Div, Rem and Neg defined as the reference's (zero divisor, `MIN / -1`): the result is an error exactly when some selected row with valid operands fails, the reported row is the least such row and its kind is that row's, and otherwise every active row's value equals the checked operation; `safeDiv_total`: the forced divisor is never zero and agrees with checked division on rows that do not fail. Block masks use phase 1's `wordAt_bits`, so validity at any bit offset is covered.
- `ViewCompare.lean` (step 6), reusing `SortKeyOrder.lexCmp`: `pad4`, `viewCmp a b := if pad4 a ≠ pad4 b then lexCmp (pad4 a) (pad4 b) else if a.length ≤ 4 ∧ b.length ≤ 4 then compare a.length b.length else lexCmp a b`; `viewCmp_eq_lexCmp` for all byte lists: prefix unequal decides the order, prefix equal falls to the full compare, and the result is byte-string order. `viewEq_iff`: equal length, then the 12 padded bytes when short or the prefix and full bytes when long, iff equal lists. `prefixHead_decides`: for a pattern of at most 4 bytes the padded head decides `isPrefixOf`; for a longer one a head mismatch decides false.
- `Conjunction.lean` (step 3): parts as `Row → Except E (Option Bool)`; `refFilter` row by row in written order (stop at the first false or NULL part, an error aborts); `selFilter` part by part over the survivors. `selFilter_ok_iff`: `selFilter` errs exactly when `refFilter` errs, and otherwise keeps the same rows; `reorder_within_fences`: permuting parts inside a run of non-fallible parts, fallible parts fixed, leaves `selFilter`'s result unchanged. The error value may differ when several rows fail (part order against row order); that is today's interpreter behaviour, and tests compare errors by presence (pbt/tests/blocking_ops.rs:266).
- Proved about the model only: element types and the compare are abstract, `i64` is `Int` in range, views are byte lists. Tested against the Rust only: every SIMD body against the scalar tier; the canonical f64 order (IEEE is not modelled); the streaming LIKE matchers against `like_match`; Rust's `checked_*` against the model's operations; the zero padding of inline views.

TLA+: no new model. The form choice and the order carry state across chunks and calls, but each is a function of the run's own counts, each chunk is filtered inside one call, and the Lean theorems above show the result does not depend on either, so there is no interleaving whose outcome a model could catch. Phase 1's `PipelineDriver` model is unchanged. Record-seeded choices (Deferred) would add a shared write and are reconsidered there.

## Public API changes

1. sagax-core: new `vector` module (`BitsRef`, `Sel`, `SelOut`, `ArgVec`, `ColRef`, `OutVec`, `ScalarScratch`, `ByteArena`); `StringView` moves there and is re-exported from sagax-data under its old path; `StringView::from_arena` becomes `ChunkArena::view` (16 occurrences in 8 files).
2. `Dialect`: provided `eval_columns`; provided `engine_order(&self, ty: &DataType) -> bool`, default true for Bool, Int64, Float64, Timestamp, String and Bytes (open question 2). Nothing a host implements today stops compiling.
3. `ColumnData::Bool` holds bits; readers use `bool_at` and `word`. `ColumnBufferRef::Bool` gains `bits_offset` (phase 1 Q1).
4. `SimdTable` fields change to the C-ABI entries; safe methods replace direct field calls. `SelectionVector` gains a bits form; `indices()` returns `None` in it, and `materialize_into` serves every form.
5. `BYTECODE_VERSION` 3; `ExecutionKnobs::{bitmap_threshold, selection_mode}` become test overrides; default `max_simd` from the gate.

## What the host must change

DefraDB (row pages, its own `Dialect`, `emit_chunk`):
- Nothing to compile. It must confirm its `compare` and `equals` equal the engine's order on Bool, Int64, Float64, Timestamp, String and Bytes, or override `engine_order` for the types where they differ; today's fused filter already assumes it does. Whether its dialect overrides `compare`, `equals` or `eval_vector` is unverified (defradb.rs is not in this repo).
- Once it declares the engine order, its IN predicates take the hash path they miss today (Today 6).
- A sink that reads Bool columns uses `bool_at` instead of the byte vector.
- To call its functions once per chunk without per-row values (vector distances among them, 2.12), it overrides `eval_columns`; until then the provided body keeps today's results and cost.
- The comparison crate's sinks and the test hosts change for Bool bits only.

## Steps

Each step leaves `just gate`, `just pbt`, `just lean` and `just tla` green and lands its formal artefact with it.

1. Selections and bits: `sagax_core::vector`, `StringView` moved, `SelectionVector` bits form, indices built before sink, packing and `NeedKeys`. Lean `SelectionForms.lean`.
2. Table and scalar tier: C-ABI entries and wrappers; `cmp_i64`, `cmp_f64`, `arith_i64`, `arith_f64`, validity words, mask to indices, scalar indexed and block bodies; interpreter `Binary`, `Unary`, both fused opcodes; `HelperTable` shims over the element functions. Lean `Primitives.lean`.
3. Conjunctions: every part on survivors, per-part form from the previous chunk's share, `sort_unstable_by`, knobs as overrides. Lean `Conjunction.lean`.
4. SIMD bodies for steps 2 and 3 on SSE2, AVX2, AVX-512, NEON and `simd128`; `benches/benches/primitives.rs`; `gate.rs` filled from recorded runs; default `max_simd` from it.
5. Bool bits: storage, lent Bool in place (phase 1 Q2 `vertexia:` marker removed), Bool primitives, `LogicLazy` under the undecided selection. Lean: `boolWindow`, a corollary of `wordAt_bits` naming the shared reader.
6. Strings: view equality and order, prefix, LIKE shapes and matchers, IN probe, `engine_order` replacing the digest test. Lean `ViewCompare.lean`.
7. Casts as primitives.
8. Dialect vector form: `eval_columns`, `ArgVec`, `OutVec`, `ScalarScratch`, `VectorAdapter`; `CallDialect`; `ParamCache` removed from every path but Json and List compare (marker updated).
9. Fused shapes: whole-part selection output for both fused opcodes; `FusedSlotCmpParam` with `decode_cmp_slot`; bytecode version 3; gate entries from measurement.

## Tests

Each fails before its step and passes after.
- `crates/sagax-simd/tests/prims.rs` (property, ephyra `check_source`): for every primitive and every tier `SimdTable::for_tier` returns on the machine, random lengths 0 to 4,096 (with 1, 63, 64, 65, 1,023, 1,024, 1,025), values from edge sets (`i64::MIN`, `MAX`, 0, -1, 2^53 plus or minus 1; f64 plus and minus zero, NaN payloads, infinities, subnormals; strings of length 0, 3, 4, 5, 12, 13 sharing prefixes, bytes 0x00 and 0xFF, multi-byte UTF-8 including U+0130), a random selection given in all three forms over the same rows, random validity at bit offsets 0 to 7 on exact-length buffers (unpadded tails), parameter and column forms: the result equals the scalar element function mapped over the selected rows; errors equal in presence, row and message. A tier absent from the machine is reported as not run.
- pbt/tests/interpreter.rs and choices.rs: random plans with Div, Rem and overflow whose failing rows are unselected or NULL (no error), fallible parts among non-fallible ones, every chunk size, forced forms, orders and tiers: rows equal to `ReferenceEvaluator`, errors by presence. Plus the flattened `And` with a NULL left and a fallible right (Today 4).
- Bool: lent Bool at bit offsets 0 to 7 filtered and projected equals the reference.
- Dialect: hosts that implement only `eval_scalar`, override `eval_vector`, or override `eval_columns` all equal the reference, and the `eval_vector` override is called; a dialect with a reversed string order and `engine_order` false equals the reference.
- LIKE: both matchers equal `like_match` on random UTF-8 text and patterns with `%` and `_`.
- Allocation counts (phase 1's tests/tests/zero_alloc_scan_path.rs, extended): a warm run allocates 0 for filters with Div and Rem, three numeric parts, string equality, order, prefix, every LIKE shape including case-insensitive, IN on Int64 and String, a lent Bool part, an Int64 to Float64 cast, and a String-argument dialect function from a host overriding `eval_columns`.
- `just lean` builds the four new files.

Most at risk: tests/tests/phase2_layouts_and_vectors.rs (`StringView`, Bool), pbt/tests/primitives.rs and crates/sagax-simd/tests/simd_tests.rs (table shape), pbt/tests/choices.rs (knobs), crates/sagax-jit/tests/jit_tests.rs (helpers), every sink reading Bool, the comparison crate's agreement.rs.

## Measurements

Run before step 1 and after steps 4, 6 and 9, one thread, release, same machine; medians and allocation counts side by side; a line moved only beyond the before runs' spread. No number is predicted.
- New `benches/benches/primitives.rs`, the per-primitive microbench per tier: every primitive by tier available, body (indexed, block), density (1, 10, 32, 50, 90, 100 percent), chunk size (256, 1,024, 4,096), validity (all valid; 10 percent null at bit offset 3); fused against unfused; `decode_cmp_slot` against `convert_slot` plus compare per row layout. Its results fill `gate.rs` and the decisions log.
- benches/benches/scan_filter.rs: `col_batch_100k_3pred_i64_simd_interp` (later parts), `lent_col_batch_100k_sel_*`, `dfv_row_pages_100k_*`. benches/benches/workload_e2e.rs: `e2e_filter_project_10k` (arithmetic after a filter); `e2e_warm_workspace_1row_hot_hit` must not move. benches/benches/phase0_alloc.rs: string, IN, LIKE and dialect lines to 0. benches/benches/simd_kernels.rs: unchanged lines as the baseline. benches/datafusion: `filter`, and the scan front of the others.

## Deferred

- Seeding the first chunk's forms and part order from the record's averages (2.12 "The next run starts from the record's averages"): with phase 8, which folds run counts into the record for the compile policy; one mechanism.
- Json and List values passed to `compare` and `equals` keep the per-run cache, closed with the nested-results item (phase 2 Q5).
- `TimeBucket`, `TupleCmp`, JSON, list and `Distance` instructions keep their loops. Plan-deferred: racing primitive versions, dictionary and run-length columns.
- AVX-512 compress instructions outside the detected feature set (`avx512f`, `dq`, `vl`, lib.rs:108-110).

## Open questions for the operator

1. Mixed Int64 and Float64 (options A to D above). Recommended: B for arithmetic (exact, no new family), D for a column against a parameter, C kept for column against column until a profile shows it matters; A only if measured necessary.
2. 2.1 makes ordering the dialect's, while 2.12 makes fixed-width compare a SIMD primitive, and today's fused filter already ignores the dialect. Recommended: the provided `Dialect::engine_order`, default true for the six types, plus a test helper that checks a dialect's `compare` and `equals` against the engine order on an edge-value set (as 2.5 does for inline lowerings); DefraDB confirms before PR 3850 consumes this phase.
3. Bool as bits in every column, not only lent ones. Recommended: yes; one form, and compares produce bits natively.
4. Cost weights for reordering are constants (1, 4, 16). Recommended: keep the dialect's declared classes (2.12) and take each class's weight per tier from the microbench, recorded in the gate.
5. A fused shape that wins at some selectivities and loses at others. Recommended: choose it per chunk from the previous chunk's share, with the bitmap mechanism, only if a measurement shows the split.
