# Phase 8: native tier

Read at commit 3dba01f (branch vclq/readiness) on 2026-12-04, and defradb.rs at d9b4b1bf1 (branch vclq/sagax). Parent: [../performance-conformance.md](../performance-conformance.md). Evidence: [../performance-conformance-audit.md](../performance-conformance-audit.md), sections "2.5 Tiers, and 2.12 Compiling" and "2.12 Who does which work". Builds on [1-scan-path.md](1-scan-path.md) (`BitsRef` validity ABI, `InputCursor`, `HeldChunk`, the continuation contract), [7-row-decode.md](7-row-decode.md) (`DecodeProgram`, `SlotTable`, `RowState`, `convert_slot`), [6-primitives.md](6-primitives.md) (the C-ABI primitive table, `crates/sagax-simd/src/gate.rs`) and [4-join-and-group.md](4-join-and-group.md) (`hash_key_columns`, `hash_word`, `KeyHash` deleted). Nothing built, run or measured.

## Plan text restored

- 2.5 table: Cranelift is "Machine code for the parts of the same bytecode an interpreter does badly. It calls the same primitives (2.12)". "Both tiers are the same function over the same state, so a query can switch tier at any step boundary, in either direction." "A query starts in the interpreter at once. Compilation is a job (2.9)". "An inline lowering in the Cranelift tier is an optimization added per function, and each one is tested against the function it replaces over an edge-value set." "Guards exist only in decode stages and typed dispatch." "a kernel whose compile result lists a relocation or a trap site is discarded, and its plan stays in the interpreter."
- 2.5 compile policy: "a plan is compiled when its interpreted work exceeds the measured cost of compiling it. Both sides come from running averages, not from a constant. Work adds up across the runs of a plan, in rows and in calls (2.12)."
- 2.12 who does which work: fixed-width arithmetic and compare "The same primitive, called"; decoding a declared layout "Code generated for that layout and those fields"; a filter over variable-length values "One loop that leaves a row at its first failing part"; keys of several columns "One loop per key shape"; sort, spill, join build "The same Rust code, called". "Native code is generated only for the rows above where the two columns differ. A class of kernel ships only where it is measured faster than the interpreter (Phase 5 gate)."
- 2.12 compiling: "The plan is compiled when the time the interpreter has spent on it passes the time compiling it is expected to take. Waiting compile requests are answered hottest first." "Where time is read. In jobs, for the compile time of each kernel class. On native targets, from the CPU's cycle counter around a sampled kernel call, which is not a system call." "There is one native tier." Choices from counts: "A run keeps its counts to itself and adds them to the plan's record once, when it ends. The next run starts from the record's averages." One-row requests: "The compile policy counts calls as well as rows, so a plan that runs very often over one row earns native code."
- 2.9: "What a worker writes to shared memory, in full: per query, the record's reference count ... and its use counters; ... once per record, the native-code flag and one more push." "Jobs are pulled, not pushed." "A dropped compile request leaves the plan interpreted, and it asks again later." "A host that never calls `run_job` still runs every query in the interpreter, but nothing is cached". "Nothing of its own: no thread, runtime, timer, waker or lock."
- 2.2: code "carries a tag of what it was built for"; "Code whose tag is not this process's is never run"; "The codegen epoch is guarded like the bytecode version: CI keeps the digest of what sagax hands to Cranelift for the same plans."
- Phase 5 gates: "three-way differential on every kernel class; numbers against the interpreter; a kernel class ships only where it is faster." E4 sizes "the compile policy" from "compile time and code size per kernel class". Rejected forks kept: LLVM, WebAssembly as code target, a second faster native compiler, copy-and-patch, Pulley, tail-call dispatch, a thread or runtime owned by sagax.

## Today

Costs below are read from code, not measured. Paths under `crates/`.

- Classes: `KernelClass { LayoutDecode, MultiFilter, KeyHash }` (sagax-jit/src/compiler/mod.rs:15-22); compile entry points per class (mod.rs:160-181); relocation and trap check on every compile (mod.rs:193-204, conforms); optimizer and backtracking allocator (mod.rs:99-121, conforms). The context table is `HelperTable`, eight scalar helpers and no primitive (sagax-jit/src/helpers.rs:16-35).
- `MultiFilter`: one scalar compare per row per part, writing a byte mask (compiler/filter.rs:126-218), then a mask-to-indices loop (sagax-vm/src/interpreter/helpers.rs:134-248); tried first on any flat chunk (interpreter/mod.rs:86-94), including lent batches. Selected by `ship_multi_filter = force || !is_avx512 || !all_i64 || parts > 4` (sagax-cache/src/heuristic.rs:80-91): no selectivity, no input form, f64, bool and string parts never measured (audit).
- `FixedDecode`: reads bare words from byte 0 (compiler/decode.rs:62-66); no longer selected (heuristic.rs:93-95, DECS 2026-12-03). `TaggedDecode` (`LayoutDecode` class): all-Int64 TaggedPartList only, chosen in `infer_engine_compile_spec` (sagax/src/dissemination.rs:17-66), one call per row, unstaged path only (sagax-vm/src/driver/decode.rs:593-609, 684-700).
- `KeyHash`: compiled for any `HashJoinBuild` with mappable key types (heuristic.rs:96-106), never called (sagax-vm/src/state.rs:40-41). Spec 4 deletes it.
- Policy: at `Done` a run adds `est_ns = rows * 25 + 200` (sagax/src/engine.rs:776-779) to `interp_cost_ns` (sagax-cache/src/record.rs:219-224) and compares the total with the constant `compile_threshold_ns`, default 50,000 (engine.rs:120, 782). Measured compile ns per class are summed by the job (sagax-cache/src/cache.rs:731-744) and read by nothing but metrics. `RunStats.elapsed_cycles` is always 0 (state.rs:125). The single-document path records no run (sagax/src/single_doc.rs:53-55) and forces empty hooks (driver/single_row.rs:137, 156).
- One class per plan: a request is made only while `native_slot` is empty (engine.rs:784), so the first class compiled blocks every other; the `.sgax` record stores one class byte (sagax-cache/src/sgax_file.rs:239-250).
- Requests: worker claims `compile_requested` and pushes (cache.rs:353-384); priority `use_count + rows_processed` frozen at push (cache.rs:364-367); the job orders at most 16 popped requests (cache.rs:518-534). A rejected compile keeps the claim, so the plan stays interpreted (record.rs:173, cache.rs:747-750).
- Tier switch: at every `resume` entry the run compares the slot's entry pointer with the one it holds and swaps `NativeHooks` (engine.rs:719-743); `hooks_for_kernel` transmutes one entry per class (engine.rs:597-656).
- No CI test keeps a digest of what sagax hands to Cranelift: a search of tests, crates, pbt and benches for a codegen digest finds only the constant `CODEGEN_EPOCH = 1` (sagax-core/src/lib.rs:28) and its use in the tag (sagax-jit/src/tag.rs:38).
- 100M baseline (performance-conformance.md:84-95): filter with native code loaded 2.612 s against 2.156 s interpreted at one thread; join equal (the loaded `KeyHash` kernel is not called). Which class the filter row loaded: unverified.

## Design

One design: a native stage is generated code that runs one interpreter stage's body over one chunk, reading and writing exactly the state the interpreter stage reads and writes, and calling the same primitives; a stage is compiled only where a recorded gate entry says it is faster; a plan is compiled once, all its selected stages together, when its sampled interpreted time passes the expected compile time.

### D1. What a native stage is

- Form: `unsafe extern "C" fn(ctx: *const NativeCtx, args: *const StageArgs) -> u32`. `NativeCtx` is the context table of 2.5: today's helpers plus a pointer to the engine's selected primitive table (spec 6, "Native tier"). `StageArgs` is `#[repr(C)]` per class and holds only slices of the run's state: column data, `BitsRef` validity (byte pointer plus bit offset, spec 1), the selection, the `SlotTable`, counters. The return is a status (0 ok, a miss, or an error with part and row). Generated code keeps nothing between calls; the driver, cursor, budget, held chunk, packing and fallback stay Rust.
- Which loops: a class exists only where 2.12's two columns differ. Fixed-width compare and arithmetic (row 1) and sort, spill, join build (row 5) get no generated code: the interpreter already calls the primitive or the Rust code once per chunk, and a generated call to the same entry adds nothing.

| Class | 2.12 row | Replaces, per chunk | Compiled per | Calls through `NativeCtx` |
|---|---|---|---|---|
| `LayoutWalk` | decoding a declared layout | `walk_chunk` for one `DecodeProgram` (spec 7) | program: framing, slot keys, `cand` masks | `convert_slot` primitives for the wanted slots |
| `FilterLoop` | filter over variable-length values | a `Filter` stage with at least one String or Bytes part | parts: kind, operator, operand form | scalar element functions (view compare, prefix, LIKE matcher, canonical f64 compare, checked div and rem) |
| `KeyLoop` | keys of several columns | `hash_key_columns` (spec 4 D1) and the probe's key equality | key shape: column types in order | `hash_word`, the view hash, view equality |

- Inline lowerings (2.5): none at first; each is added per element function only with its edge-value test against that function and a gate measurement.

### D2. The gate

- Where it lives: `crates/sagax-simd/src/gate.rs`, the file spec 6 creates, gains per CPU tier `native: &[NativeEntry]`, with `NativeEntry { class, form: InputForm, on: bool, compile_ns: u64, cite: &'static str }` and `InputForm { LentBatch, RowPage(Dfv1 | Tagged | Fixed | Key) }`. One gate file for primitives, fused shapes and native classes. `compile_ns` is the E4 compile time of that class on that target, the seed of D4.
- Rule: an entry is on only where `benches/benches/native_tier.rs` shows the run with that native stage faster than the same run interpreted, beyond the run-to-run spread, at every point of its sweep (chunk sizes 1, 256, 1,024, 4,096; selectivity 1 to 100 percent; class shape sizes in Measurements), on that tier and input form. A split result goes to the operator. The entry cites the bench line and a row in the decisions log with machine, commit and numbers.
- No measurement means off. A tier no machine ran has every entry off. wasm32 and iOS have no native tier (2.13). The E5 records (docs/decs/phase0-derisking.md:123-142) do not carry over: they measured a scalar `MultiFilter` and a hand-written decoder standing in for generated code against interpreter code phases 1, 6 and 7 replace. Every class starts off.
- Selection: `select_native(program, layouts, tier, gate) -> NativePlan { entries: [(op_index, class, form)] }`, a pure function, run once in the add job and kept in the record; workers only read it. A plan whose `NativePlan` is empty never asks for a compile.
- Regressions: (a) a unit test runs `select_native` over the codegen-digest plan set on every tier and fails if it returns an entry that is off; (b) `native_tier -- --check-gate` re-measures every on entry and fails when native is not faster beyond spread, run by the bench job on each machine with a recorded tier (whether a CI bench job exists: unverified); a failure turns the entry off with a decisions row; (c) the comparison crate's "with native code loaded" rows may not be slower than the interpreter rows beyond spread; (d) any gate change changes what sagax hands Cranelift, so the codegen-digest test of 2.2, built in step 3, forces a `CODEGEN_EPOCH` bump and old code is never run.

### D3. Fate of the existing classes

| Class | Fate by the rule |
|---|---|
| `MultiFilter` | All-fixed-width form: no class (2.12 row 1, primitives in both tiers); deleted with `ship_multi_filter` and `force_jit_multi_filter`. Variable-length form: rebuilt as `FilterLoop` (D1, D6), off until measured. |
| `FixedDecode` | Deleted (`CompileSpec::FixedDecode`, `compile_fixed_decode`, decode.rs:10-91). Fixed rows are a `LayoutWalk` framing, off until measured. |
| tagged decode (`LayoutDecode`) | Deleted (one call per row, unstaged, Int64 only), with the driver path decode.rs:593-609, 684-700 and `infer_engine_compile_spec`. Tagged rows are a `LayoutWalk` framing, off until measured. |
| `KeyHash` | Deleted by spec 4 step (its open question 2); if spec 4 has not landed, here in step 1. Replaced by `KeyLoop`, off until measured, only after `hash_key_columns` exists. |

### D4. Compile policy from running averages

- Record counters, written once per run at its end (2.9's use counters; relaxed adds, a fixed number per plan): `runs`, `rows` (rows admitted), `stage_cycles` (interpreted cycles in the stages the record's `NativePlan` would replace), and one `rows_in`, `rows_out` pair per operator plus drops per filter part, used by step 7. They replace `interp_cost_ns` and the `est_ns` formula. A run that used native code for a stage adds nothing to `stage_cycles` for it.
- Time: `sagax_simd::cycles()` reads the cycle counter (x86_64 `rdtsc`, aarch64 `cntvct_el0`; no system call). The driver reads it before and after each eligible stage call, per chunk, never per row, into `RunStats.elapsed_cycles`. Its cost per chunk is measured in step 2 (open question 3).
- What a job computes: around each compile it reads both `Instant` and `cycles()`, and keeps per target a running average of nanoseconds per cycle and, per class, a running average of compile time (cache.rs:121-122 exist). Until a class has a compile of its own, its average is the gate's `compile_ns` for that class. Jobs write these; workers read them.
- Request: at run end (including the single-document path, which now records its run and takes native stages), if the `NativePlan` is not empty, the record is in the index, it has no code and no claim, and `stage_cycles` converted to nanoseconds is at least the sum of the class averages over its entries, the worker claims the flag and pushes one request: 2.9's "once per record". A one-row run adds its cycles like any run, so calls count. A full queue releases the claim and counts the drop; a later run asks again. A rejected compile keeps the claim: the plan stays interpreted.
- Hottest first: the compile job moves every queued request into its heap (bounded by `job_queue_cap`, one pop and one push each) and compiles the record with the largest `stage_cycles` read at that moment, not at push time.

### D5. One compile per plan

- One job compiles every entry of the `NativePlan` as separate functions in one code blob (no calls between them, so no relocation), each checked for relocations and traps; any failure discards the blob and the plan stays interpreted (2.5). `LoadedKernel` holds an entry table `(op_index, class, form, offset)`; the `.sgax` native reference stores that table instead of one class byte, and `SGAX_FORMAT_VERSION` is raised (how recovery treats a segment of the old version: unverified, sgax_file.rs:74-77 returns an error).
- Load from disk and recovered records: the loader recomputes `select_native` for the record and keeps the code only if the entry table equals it (a changed gate, tier cap or layout); otherwise the code is dropped and the record goes through the stale-tag recompile path (cache.rs:651, 668). The tag of 2.2 is unchanged.
- `NativeHooks` becomes a per-run table of stage entries indexed by operator and input form, filled at `start` and at a switch into a fixed array in the `Workspace` scratch, so a warm switch allocates nothing. The per-class transmutes of engine.rs:597-656 become one typed constructor per class.

### D6. Tier switch inside a run

- The switch stays at `resume` entry (engine.rs:719-743). New entries take effect at the next stage call. A `HeldChunk` (spec 1) with `next_stage` and `emit_pos`, an open `InputCursor`, a stage left after `NeedKeys`: all are driver state, so the other tier continues them and nothing is copied. Downgrade (shadow mismatch, eviction) works the same way; the run's held `LoadedKernel` keeps the mapping alive until it swaps (record.rs:139-150).
- Same state at every step boundary, per class: `LayoutWalk` fills the same `SlotTable` entries and the same `RowState` for every row, and classifies misses as the Rust walk does; the fallback call stays in the driver. `FilterLoop` reads the run's current part order per chunk (the interpreter's `filter_orders`), so reordering continues across tiers; it writes the selection in the form the driver asks for, the same drops per part and the same `filter_last_selectivity`; a part that can fail never moves (2.12). On errors it keeps scanning rows and reports the least (part position, row) pair, which is the error the part-at-a-time interpreter reports (Lean below); on any error it writes nothing to the selection or counters. `KeyLoop` writes the hash array bit for bit equal to `hash_key_columns`, so a table built by one tier is probed by the other (the C2 lesson).
- Guards: only `LayoutWalk` has misses, in a decode stage as 2.5 allows. `FilterLoop` and `KeyLoop` have none.

### D7. Jobs a host does not run

- `Engine::job_status() -> JobStatus { queued, compiles_waiting, jobs_run, dropped }`, read-only loads: the queue length, the compile heap length, a count the job increments, and today's `dropped_jobs`. A host that sees `queued > 0` while `jobs_run` does not move is not running jobs. It is also in `EngineMetricsSnapshot`. sagax adds no thread, timer or callback; `JobNotifier::nudge` (sagax-core/src/plugs/runtime.rs:194-197) stays the only call to the host.

## Rejected

- Keeping per-class compile requests: the first class blocks the rest today (engine.rs:784); one compile per plan keeps the single-compile invariant.
- Timing native against interpreted per plan at run time and demoting the loser: that is racing versions against a timer, deferred by the plan (2.12).
- A generated loop for fixed-width-only filters: 2.12 row 1 assigns them to the primitive in both tiers.
- Putting the selected tier or a gate digest into the code tag: the load-time selection check covers it without changing 2.2's tag.
- Re-running a chunk in the interpreter after a native filter error: the least-pair rule gives the same error without a second pass.
- A native tier for sort, spill or join build: 2.12 row 5 calls the Rust code.

## Formal artefacts

- `proofs/tla/CacheFindOrAdd.tla` (changed). New constants `Classes`, `Gate` (a subset), `Eligible` (per key), `CompileCost`, `MaxWork`; `InjectBug` becomes `Bug` with values `"none"`, `"double"`, `"ungated"`, `"early"`, `"noloadcheck"`. New variables `work`, `selected`, `published`, `diskCode`, ghost `workAtRequest`. Actions: `RunAdd` sets `selected[k] = Eligible[k] \cap Gate`; `RecordRun(w, k)` raises `work[k]` (the only worker write besides claim and push); `RequestCompile(w, k)` needs `work[k] >= CompileCost`, `selected[k] # {}` and no claim; `DropRequest(k)` releases the claim; `FinishCompile(k)` publishes `selected[k]`; `LoadFromDisk(k)` publishes `diskCode[k]` only when it equals `selected[k]`. Invariants: the existing four, plus `GateRespected` (`published[k] \subseteq Gate`) and `CompiledOnlyWhenEarned` (`totalCompiles[k] > 0 => workAtRequest[k] >= CompileCost`). Property `EarnedPlanGetsCode` (`work[k] >= CompileCost /\ selected[k] # {} ~> published[k] = selected[k]`) under `FairSpec`, weak fairness on the job actions and on `RequestCompile`. Configs: `CacheFindOrAdd.cfg` (green, `FairSpec`); `_red.cfg` (`double`, today's); `_red_gate.cfg` (`ungated`: publishes `Eligible[k]`); `_red_early.cfg` (`early`: ignores the cost); `_red_load.cfg` (`noloadcheck`); `_red_nojobs.cfg` (`Spec` without job fairness, the DefraDB situation: `EarnedPlanGetsCode` fails, TLC exit 13). The `tla` recipe (Justfile:51) runs every `${m}_red*.cfg` and expects 12 or 13 from each.
- `proofs/tla/PipelineDriver.tla` (changed). Adds `held` (a chunk with `nextStage` and `emitPos`) and `inResume`; `SwitchTier` is enabled at every step boundary (`~inResume`), not only while waiting for a page. `RowSequenceValid` and `DoneImpliesComplete` must hold. `PipelineDriver_red_switch.cfg`: the native tier restarts a held chunk from its first row, which must violate `RowSequenceValid`.
- `CacheDiskLifecycle.tla` and `PincDissemination.tla`: unchanged (the entry table changes record contents, not the write, unmap or dissemination protocol; peers still never install foreign native code).
- `proofs/lean/SagaxProofs/TierSwitch.lean` (new): `runSteps` over a state type with a per-step tier choice; `tierSwitch_eq`: if each stage's native function equals its interpreter function on every state, then for every choice of tiers per step the state after every step equals the all-interpreter run, outputs included. The theorem is short; its value is the obligation it names.
- `proofs/lean/SagaxProofs/FilterLoop.lean` (new): `partwise` (each part over the survivors of the previous, error from the first part with an error at its lowest row, drops per part) and `rowLoop` (per row, first failing part, error the least (position, row) pair over all rows); `rowLoop_eq_partwise`: same selection, same drops per part, same error, for any parts, order and rows.
- `proofs/lean/SagaxProofs/KeyLoop.lean` (new): `rowMajor_eq_colMajor`: folding a mix function over the columns of each row gives the same hash array as updating the array one column at a time, for any mix function.
- Obligation, stated plainly, tying the Lean functions to the machine code: for every class, on random stage inputs, the native stage's output state equals the interpreter stage's output state byte for byte (Tests). `LayoutWalk`'s algorithm is spec 7's `RowDecode.lean`; its native form is covered by the same obligation.
- Assumed, not proved: Cranelift compiles the IR sagax hands it faithfully; that IR implements the Lean function (tested, not proved); primitives equal their scalar element functions (spec 6 tests); the C ABI on each target; the cycle counter, which feeds only the policy and never a result.

## Public API changes

- `EngineBuilder::compile_threshold_ns` and `force_jit_multi_filter` are removed. Added: `compile_policy(CompilePolicy::{Averages, FirstRun})` (default `Averages`; `FirstRun` requests at the first run end, for tests and benches) and `measure_native(&[KernelClass])`, which selects those classes regardless of the gate, documented as for measurement only. Interpreter only is `CacheConfig::load_mode(LoadMode::InterpreterOnly)` (sagax-cache/src/config.rs:118), which replaces `compile_threshold_ns(u64::MAX)` in benches.
- `Engine::job_status()` and `JobStatus`; `EngineMetricsSnapshot.jobs`. `CacheMetrics.avg_compile_ns_by_class` is sized by the new class count.
- `KernelClass { LayoutWalk, FilterLoop, KeyLoop }`; `NativeTermKind`, `NativeFilterTerm`, `NativeKeyKind`, `TaggedDecodeSpec` and `CompileSpec` are replaced by `NativePlan`; `JitCompiler::compile_plan(&NativePlan, ...) -> Result<CompiledPlan>`. `NativeHooks` becomes opaque with `NativeHooks::none()`; it stays exported because `PipelineDriver::new` takes it (driver/mod.rs:131).
- `PlanRecord` counters change (sagax-cache public fields); `PreparedPlan::has_native_code` is unchanged. `.sgax` format version and `CODEGEN_EPOCH` are raised: cached code is compiled again.

## What the host must change

- DefraDB today: no production path calls `run_job`. `drain_background_jobs` (engine/query/src/sagax_bridge/mod.rs:362-368) is called from PINC export and import (mod.rs:493, 515), and `drain_all_jobs` (mod.rs:535-541) only from tests (database/db/tests/sagax_parity.rs:164, 192, 228, 327, 548). No `JobNotifier` is installed (builder, mod.rs:301-311). So no add job runs, no record enters the index, the check at engine.rs:783 never passes and no compile is ever requested: the native tier does not exist there. Each new plan pushes an add until the queue (1,024, config.rs:52) is full, and then counts drops.
- Required: install a `JobNotifier` whose `nudge` sets a flag and wakes one job task without waiting; the task hands `while engine.run_job() {}` to `Pool::spawn_blocking` (foundation/workers/src/pool/mod.rs:448), as 2.9 describes. Never call `run_job` from a worker task, except with a pool of no threads (2.9, one thread). Cost: one bounded unit per call; a compile unit is one Cranelift compile on a blocking thread (E4 time for the new classes: not measured); an empty call is three queue pops (read, not measured); making code executable briefly interrupts every core (2.9, E2).
- The PINC export and import run jobs on the calling thread (mod.rs:493, 515); if that is a worker, a compile can run there. Which thread calls them: unverified. They should use the job task.
- Remove `compile_threshold_ns` and `force_jit_multi_filter` from the bridge config (mod.rs:52-64, 307-308) and the parity tests (sagax_parity.rs:134-135, 290-296); report `job_status()` with its metrics.
- Observed, outside this spec: the bridge builds one `Engine` per collection version (mod.rs:470-480) where 2.9 and D10 say one per database. All of this lands in PR 3850, after sagax.

## Steps

Each step leaves `just gate`, `just pbt`, `just lean` and `just tla` green with its formal artefact.

1. Gate off. `gate.rs` native entries (all off), `select_native` in the add job, `NativePlan` in the record; delete `MultiFilter`, `FixedDecode`, tagged decode, `infer_engine_compile_spec`, `ship_multi_filter`, the driver's native decode and filter paths (and `KeyHash` if spec 4 has not). Builder changes. Baseline bench run. TLA: `GateRespected`, `_red_gate.cfg`, the Justfile loop.
2. Counters and policy. `cycles()`, `elapsed_cycles` around eligible stages, record counters, job calibration and class averages seeded from the gate, the request rule, the single-document path, the compile heap, `job_status()`. TLA: `work`, `CompiledOnlyWhenEarned`, `EarnedPlanGetsCode`, `_red_early.cfg`, `_red_nojobs.cfg`.
3. One compile per plan. `NativeCtx` with the primitive table, `compile_plan`, entry table in `LoadedKernel` and `.sgax`, the load-time selection check, the per-run stage table, the codegen-digest test of 2.2. TLA: `_red_load.cfg`, `PipelineDriver` held-chunk switch. Lean `TierSwitch.lean`.
4. `LayoutWalk` (after phase 7): the four framings, the obligation test, `native_tier` decode lines; gate entries only from recorded runs.
5. `FilterLoop` (after phase 6): parts as blocks entered through the per-chunk order, the least-pair error rule. Lean `FilterLoop.lean`.
6. `KeyLoop` (after phases 4 and 5): build, probe and group update. Lean `KeyLoop.lean`.
7. The next run starts from the record's averages: `start` seeds part order, selection form and packing point from the record's per-operator counts (spec 6 Deferred). Read-only at start.
8. Numbers: the comparison crate's 100M table with native rows, the gate entries and their decisions rows.

## Tests

Each fails before its step and passes after.
- `pbt/tests/native_tier.rs`, the obligation: per class, random stage inputs (chunk sizes 1 to 4,096, every selection form, validity at bit offsets 0 to 7, mangled rows with spec 7's generators, any part order, fallible parts erring on random rows, every key shape of up to 8 columns): native output state equals interpreter output state byte for byte (`SlotTable`, `RowState`, selection, drops, selectivity, hash array, error part, row and message). A tier or target without native code is reported as not run.
- Tier flips: random plans run with native entries cleared and restored before random `resume` calls, through the record's public `native_slot` (record.rs:188; how a pbt reaches the record: unverified), including while a chunk is held and after `NeedKeys`: rows equal the `ReferenceEvaluator`.
- Three-way differential (pbt/tests/parity_three_way.rs:179-194, filter only today) on every class.
- Policy: a plan whose `NativePlan` is empty is never requested; a request happens at the first run end where `stage_cycles` passes the cost (with a test cycle source); one-row runs earn a request; a full queue releases the claim and a later run asks again; the heap compiles the hottest record first.
- Gate: the `select_native` test of D2 (a); a recovered record whose entry table differs from this process's selection is compiled again and never run.
- Allocation counts: a warm run with native stages loaded, and a run that switches tier at each `resume`, allocate 0 (zero_alloc_scan_path.rs from spec 1).
- At risk: tests/tests/phase5_jit_and_tier_switch.rs, crates/sagax-jit/tests/jit_tests.rs, pbt/tests/parity_three_way.rs, benches using `compile_threshold_ns` (phase0_alloc.rs:64, plan_cache.rs:54, scan_filter.rs:88, 145, phase0_derisking.rs:358, 895), the comparison crate's `jit_loaded` (benches/datafusion/src/sagax_side/mod.rs:85-108).

## Measurements

No number is predicted. One thread, release, the same machine, medians and spread, before step 1 and after steps 4, 5, 6 and 8.
- New `benches/benches/native_tier.rs`: per class, interpreted against native stage and whole run, per available tier (via `max_simd`) and input form; `LayoutWalk` over spec 7's `row_decode` shapes; `FilterLoop` with 1 to 8 parts, string share 1 of n to all, selectivity 1, 10, 50, 90, 100 percent; `KeyLoop` with 1 to 4 key columns, Int64, String and mixed; chunk sizes 1, 256, 1,024, 4,096. Its results fill `gate.rs` and the decisions log.
- E4 again: compile time and code size per class and per plan blob, with defradb.rs's release profile. The cost of `cycles()` per chunk (a scan line with and without the reads).
- Must not move: `e2e_warm_workspace_1row_hot_hit`, `phase0_alloc` lines, every interpreter line. The comparison crate's "with native code loaded" rows are reported beside the interpreter rows.

## Deferred

- Racing versions against a timer (plan-deferred); per-plan demotion by timing is the same thing.
- Inline lowerings of element functions, each with its own test and measurement.
- Shadow mode keeps its owned capture (engine.rs:672-676); it is sampled and off the hot path; it changes with spec 2's removal of `emit_row`.
- DefraDB's job task and config changes (PR 3850).

## Open questions for the operator

1. Gate granularity: one entry per class, tier and input form, or also per shape bucket (part count, key width). Recommended: start without buckets; add one only when a measurement splits, decided by you, as spec 6 question 5.
2. Interpreted work counts only the stages a selected class replaces, not the whole run (2.12 says "the time the interpreter has spent on it"). Recommended: eligible stages only; sort or I/O time is not saved by compiling.
3. Read the counter around every eligible stage call per chunk, or sample (2.12 says "a sampled kernel call"). Recommended: every call (two reads per stage per chunk) unless step 2's measurement moves a scan line beyond spread; then sample one chunk in a fixed power of two, recorded in the gate.
4. Small chunks: a class that wins at 1,024 rows and loses at 1 row is a split. Recommended: record a minimum row count per entry, like the bitmap crossover, and run the interpreter for chunks below it; otherwise the entry stays off.
5. A plan's compile cost is the sum of its classes' averages. Recommended: yes until E4 shows compile time growing with stage size; then scale by IR instruction count, measured.
6. A relocation or trap in one function discards the whole plan blob (2.5 read strictly). Recommended: keep it; a rejected function is a codegen bug to fix, counted in `compile_rejections`.
