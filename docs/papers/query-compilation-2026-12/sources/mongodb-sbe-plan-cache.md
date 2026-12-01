https://www.mongodb.com/docs/current/reference/sbe/
https://jira.mongodb.org/browse/SERVER-74290
https://jira.mongodb.org/browse/SERVER-81501
https://jira.mongodb.org/browse/SERVER-89436
https://jira.mongodb.org/browse/SERVER-79867 (search summary only, not opened)

MongoDB slot-based execution engine (SBE): manual (9.0 "current") and Core Server tickets. Read 2026-12-01.

Load-bearing facts:
- Manual: SBE available for some queries since 5.1; "uses a 'slot-based' model to avoid materialization of intermediate results"; eligibility is per query and per operator, "version specific and actively changing"; common users are aggregations with $group or $lookup. "In most cases, the slot-based execution engine provides improved performance and lower CPU and memory costs compared to the classic query engine." No numbers in the manual.
- Manual: since 8.0 some time series queries use block processing ("blocks of data, rather than individual values").
- Manual: since 9.0 logs show planRankerMethod "cbr" (cost-based ranker) or "mp" (multi-planner).
- SERVER-74290 (backlog, unresolved): auto-parameterization "can inhibit optimizations, since parameterized plans must work for all possible parameter values", and adds runtime indirection ("reading the constants out of SBE's RuntimeEnvironment") instead of inlined constants. Proposes a per-query-shape switch. No measurements.
- SERVER-81501 (fixed in 7.3.0-rc0, Jan 2024): the SBE plan cache shape string held the parameter id but not its canonical datatype; adding it was "required to cache plans with keys which guarantee correctness across canonically-equivalent types."
- SERVER-89436 (unresolved; affects 7.0.8, 8.0.0-rc0): "arrays are not parameterized in the SBE plan cache"; b:[1] and b:[2] get different keys, so every distinct array value multi-plans; some workloads could make every key unique.
- SERVER-79867 (search summary, not opened): a $match past a parameter limit reverts auto-parameterization and the resulting plans are still cached (introduced in 7.0.0-rc0).

What I could not find: a published MongoDB benchmark with SBE vs classic numbers, or a primary description of the SBE bytecode VM. Not verified, from memory: SBE expressions compile to a stack bytecode (vm::CodeFragment) interpreted per row.

Relevance: the closest production analogue to the plan's "one plan per shape, values as parameters". Its tickets name the exact failure modes: type must be in the key; list parameters must not be values in the key; parameterization costs constant folding.
