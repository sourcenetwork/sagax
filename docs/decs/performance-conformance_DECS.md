# Decisions: performance by conformance

Log for [../plans/performance-conformance.md](../plans/performance-conformance.md). Newest last.

| Date | Decision | By | Why |
|---|---|---|---|
| 2026-12-03 | Fix every audited deviation in the crates now, without a per-phase ask | operator | "fix them in the crates now all these performance issues must be gone" |
| 2026-12-03 | Never diverge from `docs/plans/sagax.md`; speed comes from conformance | operator | standing rule |
| 2026-12-03 | Items the master plan neither specifies nor rejects are not built until the operator decides | maintainer | follows from the rule above; listed in the plan under "Needs the operator" |
| 2026-12-03 | Correctness defects (phase 0) land before any speed work | maintainer | a faster wrong answer is worth nothing; four of them change results |
| 2026-12-03 | Phases are implemented one after another, specs written ahead by a reasoning model, code by a coding model, every diff read before it is pushed | maintainer | the phases share the driver files; working agreement sections 1 and 13 |
| 2026-12-03 | Phase 0 keeps the rest of a lent batch the way the row-page path does today (owned pending rows) and marks it with a `vertexia:` comment; phase 1 replaces both with in-place continuation | maintainer | no lost rows today without inventing a second mechanism |
| 2026-12-03 | Every phase carries its TLA+ model and Lean statements; `just tla` and `just lean` are part of each phase's gate | operator | "TLA+ and Lean must be there too" |
| 2026-12-03 | Phase 0: join build and group tables hash every key with one function (the row hash); the native key hash kernel is no longer consumed until phase 4 gives probe and build one hash primitive per column | maintainer | a table hashed two ways misses rows; marked `vertexia:` in the code |
| 2026-12-03 | Phase 0: the cache no longer selects the native fixed decode kernel | maintainer | it reads bare words and no registered layout stores them; it returned wrong values; phase 8 decides its fate by measurement |
| 2026-12-03 | Phase 1 Q1: `ColumnBufferRef` gains a validity bit offset (and a bit offset for Bool) | maintainer | 2.3 "a host built on Arrow lends its buffers as they are" |
| 2026-12-03 | Phase 1 Q2: a lent Bool column is unpacked per chunk until phase 6 reads packed bits in a primitive; marked `vertexia:` | maintainer | deferral, written down; the copy table allows none for a lent column |
| 2026-12-03 | Phase 1 Q3: arguments reach dialect plugs through a per-run cache filled on first use until phase 6 gives dialect functions vector form; marked `vertexia:` | maintainer | deferral, written down; copy table "Argument values: None" |
| 2026-12-03 | Phase 1 Q4: the work budget is one unit per row admitted from an input or read back from a buffer, checked per chunk | maintainer | 2.4 "a work budget in rows"; overshoot stays under one chunk |
| 2026-12-03 | Phase 1 Q5: hit and miss counts move to the `Workspace` | maintainer | 2.9 lists every shared write; global counters are not in it |
| 2026-12-03 | Phase 7 Q1: the decoder stops matching once every wanted field is found but still walks the frames to the end, so a malformed tail keeps today's result; stopping the walk is decided after it is measured | maintainer | no change of results without the operator |
| 2026-12-03 | Phase 7 Q2 and Q4: one fallback call per failing row for both stages' fields; rows longer than `u32::MAX` bytes go to the fallback | maintainer | views already cap lengths at `u32` |
| 2026-12-03 | Phase 7 Q3: opaque fields as one host step per page become phase 7b | maintainer | 2.3 specifies it; not built today |
| 2026-12-04 | Phase 2: `RowSink::emit_chunk` becomes the one output call and `emit_row` is removed; a host that wants rows iterates borrowed cells of the chunk | maintainer | 2.3 copy table "Output: sagax hands the sink views"; DefraDB's sink changes with PR 3850 |
| 2026-12-04 | Phase 2 Q2: spill stays a synchronous plug inside `resume`; a spill step in the effect protocol is its own item after phase 5 | maintainer | deferral, written down; section 5 |
| 2026-12-04 | Phase 2 Q3: a `Workspace` keeps the last run's pages, charged while kept, up to a builder value | maintainer | 2.12 "buffers come from the `Workspace`"; the one-row gate |
| 2026-12-04 | Phase 2 Q5: a List-typed sort key and Json, List and Tuple kept columns still build owned values; recorded in STATUS.md and closed with the nested-results item | maintainer | deferral, written down |
| 2026-12-04 | Phase 2 Q1 (row budget at output) follows the phase 1 continuation contract once the operator has decided it | maintainer | with a held chunk nothing is copied at a yield, so the two specs must agree |
| 2026-12-04 | After a stop inside a page or batch the host passes the same input again until sagax returns `NeedPage` or `Done`; nothing of the page is copied | operator | chosen over a run that keeps pointers and over a run that owns the page; the loop of 2.8 keeps the page instead of taking it |
| 2026-12-04 | `PreparedPlan` and `QueryRun` borrow the `Engine`; an owned handle serves plans a host keeps | operator | 2.9 lists every shared write per query; the engine's own count is not in it |
| 2026-12-04 | A sort key holds a prefix of each long value and equal prefixes are settled on the full kept values. The mechanism must work for values of 512 MB and more and for data types added later, and stay fast | operator | 2.12 as worded; "mind that this mechanism can work with 512mb or more bytearrays and other data types too in the future. Still our query engine must be fast." |
| 2026-12-04 | sagax offers functions that merge per-worker partial aggregates and sorted runs; the host owns the threads | operator | the plan is silent; the accumulator merge laws are already a proof obligation |
| 2026-12-04 | Phase 3: every key column contributes a marker and at most W encoded bytes; the key ends after the first cut column and ties are settled by the reference's own per-column comparison on the kept values. W is one measured constant per build, counters are added so it can later be chosen per plan | maintainer | the order is right for any W; one width must hold across entries, spilled runs and worker parts |
| 2026-12-04 | Phase 3: a value larger than a quarter of the largest page is stored out of line at its exact size, charged first, or written straight to spill when the budget is short; pinned pages stay deferred until a measurement shows the copy dominates | maintainer | the operator's note on values of 512 MB and more; the integration contract has no release call for a pin |
| 2026-12-04 | Phase 3: a dialect may declare that it orders bytes plainly, so two spilled large values are compared in page-sized windows; one budget unit is charged per largest-page of a large value copied, written or compared | maintainer | keeps memory and work bounded for large values |
| 2026-12-04 | Phase 3: a value longer than `u32::MAX` bytes becomes an error; today a release build cuts it silently | maintainer | correctness; fixed with the kept-row store |
