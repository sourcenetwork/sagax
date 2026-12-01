https://docs.singlestore.com/cloud/query-data/advanced-query-topics/code-generation/

SingleStore (formerly MemSQL) documentation, "Code Generation" (fetched 2026-12-01 through a fetch summary).

Interpreter modes
- compile / llvm: first run of a new shape pays the compile cost; later runs reuse the plan.
- compile_lite: no optimizations, faster compile, slower execution. compile_lite_first: compile_lite in the foreground, full compile in the background, then switch; recommended over compile_lite "unless the doubled compilation uses too much CPU".
- interpret / mbc: never compiles.
- interpret_first: interprets while compiling in parallel; default since MemSQL 6.8.

Parameterization
- Constants are converted to parameters so queries of the same structure share a plan.
- Some function arguments are not parameterized and are baked in, each distinct value making a new plan: ROUND decimals, LPAD len, DATE_FORMAT format, EXTRACT unit, NOW fsp. NOPARAM forces a literal; the docs warn some shapes "defeat the purpose of parameterization, thereby causing large plancaches".

Plan cache
- Two layers: in-memory (expires after plan_expiration_minutes, default 720) and on-disk in @@global.plancachedir; on-disk plans survive in-memory expiry and restarts and are reloaded on next use. Optional disk expiry (enable_disk_plan_expiration, disk_plan_expiration_minutes).
- ANALYZE invalidates plans on tables with significant changes, in memory and on disk.
- Key not stated; examples show table definition and plan-affecting engine variables (e.g. enable_auto_profile) produce different plans.
- Related doc (search result, v9.1): a distributed plancache (preview) shares plans across the cluster, requires unlimited storage. Not opened.

Illustrative timings in the docs: compile mode first run 0.13 s, later 0.00 s; interpret_first first run 0.02 s.

Relevance: the closest commercial analogue to sagax: parameterized shapes, interpret first, background compile, plans persisted on disk. Its parameterization exceptions (arguments that change code shape) are the same class sagax must decide on: arguments that select behaviour, not data.
