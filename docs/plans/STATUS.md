# Status: sagax, a pluggable query compilation engine

Source plan: [sagax.md](sagax.md). Diagrams: [diagrams/](diagrams/README.md). Updated 2026-12-01.
Legend: done | partial | not-started.

| Phase / workstream | Status | Done | Remaining |
|---|---|---|---|
| Plan approval | not-started | Plan written and checked three times against source (defradb.rs, regolith 0.2.5, kovan, cranelift-codegen 0.137.2). One query cache shared by every worker, thread-per-core embedding, index written by jobs only, rows and columns as equal input forms, `.sgax` files, every copy listed, ephyra property tests, ten rendered diagrams | Operator approval; open decisions D1 to D15 |
| Phase 0 (de-risk, E0 to E6) | not-started | One small local check that code can run from a file (Linux x86_64, tmpfs and btrfs). It is not E2 | All seven experiments |
| Phase 1: plan, types, key, dialect, reference evaluator | not-started | | All |
| Phase 2: layouts, row pages, column batches, views, vectors | not-started | | All |
| Phase 3: bytecode, verifier, interpreter, effect driver, `Engine`, `Workspace`, job queue, query cache in memory | not-started | | All |
| Phase 4: the cache on disk | not-started | | All |
| Phase 5: Cranelift tier | not-started | | All |
| Phase 6: blocking operators with spill | not-started | | All |
| Phase 7: hardening and 0.1 | not-started | | All |
| Phase 8: defradb.rs integration | not-started | | Its own design package in defradb.rs |
| Property tests (`pbt/`, ephyra) | not-started | Arrangement read from pinc; areas listed per phase (plan 6.1) | Each phase adds its files |

## Deferred, with reason (never hidden)

| Item | Why deferred | Where it belongs |
|---|---|---|
| Windows support | No current host targets it; mapped execution and the directory lock need their own design there | After 0.1, open decision D4 |
| Shipping `.sgax` files with an application | The operator set it for later. The file format carries it from the start (plan 2.6); writing and reading a pack are not in 0.1 | After 0.1 |
| Sharing compiled queries between nodes (over pinc in defradb.rs) | The operator set it for later. What a node may use from another node's file is open decision D12 | After 0.1, with a design package in defradb.rs |
| A plan key by catalog entry, derived from content | Today any catalog change makes every cached plan a miss, and two machines do not agree on a key. Results stay correct. Shipping and sharing both need it | Before shipping or sharing; revisit after E4 |
| Running on encoded columns (dictionary, run-length) | A column host decodes them before lending; correct, one host-side pass | After 0.1 |
| Finding a record by request bytes | Open decision D13; E0 measures what parsing and planning cost first | After E0 |
| A cache store for the browser | There is no local directory on wasm32; the cache is memory only there | After 0.1 |
| A scan-friendly stored format in defradb.rs | A host-side change; it arrives as a second layout description with no sagax change | defradb.rs, after Phase 8 |
| Lens on afterburner | Afterburner's precompiled path takes WASI programs only; lens calls raw exports | An afterburner change, then a defradb.rs plan |
| defradb.rs prerequisites: one typed plan, a page per await, batched point reads, explain counters | They belong to the host | Phase 8 package |
| Two regolith additions: a page call without one allocation per key, a batched point read without copies | Not needed for correctness; E6 measures what they are worth | regolith, open decision D7 |

## Honest bottom line

Only the plan and its diagrams exist. No product code is written and no performance number is
measured.

Checked by reading source: how defradb.rs runs a query today, what regolith 0.2.5 lends and copies,
which kovan calls can wait, and which library calls and trap sites Cranelift 0.137.2 emits.

Checked by one small local run: code written to a file, synced, mapped and executed, on Linux x86_64
only.

Not verified yet. Each is gated by an experiment or a phase, and each has a fallback in plan 3.1:

- Every speed claim (E0, E4, E5, Phase 5).
- Cranelift output with no relocation and no trap site in practice (E1).
- Running code from the file on Linux aarch64, on macOS arm64, on a `noexec` mount and under a
  security policy (E2).
- The delay a busy worker sees when code is loaded or released (E2).
- The time to lower and verify a plan on a worker (E4).
- The layout language against the `DFV` format (Phase 2).
- A column store lending its buffers with no copy (Phase 2 and 3, the column test host).
- Bytecode being the same bytes on every target (Phase 3, compared across CI platforms).
- The CLI and browser-client paths of defradb.rs: not read.
- Results equal to today's engine, and through it to Go (Phase 8, the testo corpus).
