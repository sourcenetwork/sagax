# Status: sagax, a pluggable query compilation engine

Source plan: [sagax.md](sagax.md). Coverage annex: [coverage-defradb.md](coverage-defradb.md).
Diagrams: [diagrams/](diagrams/README.md). Research:
[query-compilation-2026-12](../papers/query-compilation-2026-12/JUDGEMENT.md). Updated 2026-12-01.
Legend: done | partial | not-started.

| Phase / workstream | Status | Done | Remaining |
|---|---|---|---|
| Plan approval | not-started | Plan written and checked three times against source (defradb.rs, regolith 0.2.5, kovan, cranelift-codegen 0.137.2). One query cache shared by every worker, thread-per-core embedding, index written by jobs only, rows and columns as equal input forms, `.sgax` files, every copy listed, ephyra property tests. Extended with a performance design, a platform table for every target defradb.rs builds, and coverage of the 52 query-like computations of defradb.rs. Twelve rendered diagrams | Operator approval; open decisions D1 to D17 |
| Research: query compilation | done | 101 sources saved with a summary each, a platform matrix, a code read of defradb.rs, and a judgement with a verdict per technique | Nothing is measured: experiments E0 to E8 settle what reading could not |
| Phase 0 (de-risk, E0 to E8) | not-started | One small local check that code can run from a file (Linux x86_64, tmpfs and btrfs). It is not E2 | All nine experiments |
| Phase 1: plan, types, key, dialect, reference evaluator | not-started | | All |
| Phase 2: layouts, row pages, column batches, views, vectors | not-started | | All |
| Phase 3: bytecode, verifier, interpreter, SIMD primitives, effect driver, the shapes a document store needs, `Engine`, `Workspace`, job queue, query cache in memory | not-started | | All, in two steps |
| Phase 4: the cache on disk | not-started | | All |
| Phase 5: Cranelift tier | not-started | | All |
| Phase 6: blocking operators with spill, then the remaining joins and set operations | not-started | | All |
| Phase 7: hardening and 0.1 | not-started | | All |
| Phase 8: defradb.rs integration | not-started | The 52 computations are mapped and eight read-path prerequisites are named, in the coverage annex | Its own design package in defradb.rs |
| Property tests (`pbt/`, ephyra) | not-started | Arrangement read from pinc; eighteen areas listed per phase (plan 6.1) | Each phase adds its files |

## Deferred, with reason (never hidden)

| Item | Why deferred | Where it belongs |
|---|---|---|
| Windows support | No current host targets it. Three rules of the cache do not hold there: a mapped file cannot be deleted, mapped ranges do not join, and unwind tables must be registered. The directory lock needs its own design too | After 0.1, open decision D4 |
| A compiled tier in the browser | It needs a second code generator, and no measurement shows it beats the interpreter inside a page | Open decision D16; E8 measures it |
| A copied-code path on macOS that needs only the narrower entitlement | The path wasmtime takes works wherever the host already runs lens | After 0.1, if a host needs it |
| A second, faster native compiler | The compile is paid once per plan per machine and the interpreter runs meanwhile | Reopened only if E4 shows compile time is the limit |
| Choosing among versions of a primitive by timing them | Others gained 9% end to end from it; it needs a cheap timer on every target | After 0.1 |
| Probing with prefetch | It slows probes when the table fits in the CPU's cache | Phase 6 measures it |
| Matching many kept plans against one event at once | Each kept plan runs in turn today. The number of subscriptions per event in a real deployment would justify it | After 0.1 |
| Plan variants chosen by how many rows a value matches | Not needed while the host plans every request | With D13, if the host stops planning each request |
| Android, musl, riscv64 and big-endian targets | defradb.rs does not build them | When a host needs one; the platform matrix says what each needs |
| Shipping `.sgax` files with an application | The operator set it for later. The file format carries it from the start (plan 2.6); writing and reading a pack are not in 0.1 | After 0.1 |
| Sharing compiled queries between nodes (over pinc in defradb.rs) | The operator set it for later. What a node may use from another node's file is open decision D12 | After 0.1, with a design package in defradb.rs |
| A plan key by catalog entry, derived from content | Today any catalog change makes every cached plan a miss, and two machines do not agree on a key. Results stay correct. Shipping and sharing both need it | Before shipping or sharing; revisit after E4 |
| Running on encoded columns (dictionary, run-length) | A column host decodes them before lending; correct, one host-side pass | After 0.1 |
| Finding a record by request bytes | Open decision D13; E0 measures what parsing and planning cost first | After E0 |
| A cache store for the browser | There is no local directory on wasm32; the cache is memory only there | After 0.1 |
| A scan-friendly stored format in defradb.rs | A host-side change; it arrives as a second layout description with no sagax change | defradb.rs, after Phase 8 |
| Lens on afterburner | Afterburner's precompiled path takes WASI programs only; lens calls raw exports | An afterburner change, then a defradb.rs plan |
| defradb.rs prerequisites: one typed plan, a page per await that carries the id, the deleted flag and the version, raw stored bytes in the page, batched point reads, a streaming response, a shared catalog snapshot, an access check per page, explain counters | They belong to the host. The coverage annex lists each with its evidence | Phase 8 package |
| Two regolith additions: a page call without one allocation per key, a batched point read without copies | Not needed for correctness; E6 measures what they are worth | regolith, open decision D7 |

## Honest bottom line

Only the plan, its annex, its diagrams and the research exist. No product code is written and no
performance number is measured.

Checked by reading source: how defradb.rs runs a query today and every place it runs a query-like
computation, which targets it builds, what regolith 0.2.5 lends and copies, which kovan calls can
wait, and which library calls and trap sites Cranelift 0.137.2 emits.

Checked by reading documentation and source of each platform: what a program may do with generated
code there. None of it is run yet.

Checked by one small local run: code written to a file, synced, mapped and executed, on Linux x86_64
only.

Not verified yet. Each is gated by an experiment or a phase, and each has a fallback in plan 3.1:

- Every speed claim (E0, E4, E5, E7, E8, Phase 5).
- Whether native code pays on document scans dominated by decode, and on one-row requests (E5, E7,
  Phase 5).
- The best SIMD tier, chunk size, selection form and packing threshold on each CPU (E5).
- Cranelift output with no relocation and no trap site in practice (E1).
- Running code from the file on Linux aarch64, on macOS arm64, on a `noexec` mount and under a
  security policy; the platform rules of plan 2.13 as a whole (E2).
- Which entitlements defradb.rs's released macOS binary and an application built on it carry (E2).
- The delay a busy worker sees when code is loaded or released (E2).
- The time to lower and verify a plan on a worker (E4).
- A WebAssembly module per plan in a browser (E8).
- The layout language against the `DFV` format (Phase 2).
- A column store lending its buffers with no copy (Phase 2 and 3, the column test host).
- Bytecode being the same bytes on every target (Phase 3, compared across CI platforms).
- The inventory of 52 computations: its main claims were checked against the code; not every line
  number was checked twice, and the five items it could not confirm are named in the annex.
- Claims the research sources themselves mark as not verified; the judgement lists them.
- The CLI and browser-client paths of defradb.rs: not read.
- Results equal to today's engine, and through it to Go (Phase 8, the testo corpus).
