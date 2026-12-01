# Judgement: how sagax gets the most speed on every platform its first host builds for

Date: 2026-12-01. Every claim names the file in `sources/` it rests on. A number is somebody
else's measurement on their system; no number here is a measurement of sagax, because sagax does
not exist yet.

## The question

Three questions, asked together:

1. Which execution design gives the most speed with provable correctness, given that compiled
   queries are kept on disk and reused?
2. What does each platform the first host builds for allow, and what is the fastest design there?
3. Which computations does the first host run per row, per document or per event, and can sagax
   run all of them?

What settles each: (1) measured results from systems that tried each technique, with the conditions
of the measurement; (2) the platform's own rules, from its vendor or its source; (3) a read of the
host's code with file and line evidence.

## Thesis

One sentence: the fastest correct design is a vectorized interpreter built on hand-written SIMD
primitives, with native code added only for the work an interpreter does badly, compiled once per
plan at full optimization because the result is kept, and decided by measured work, never by an
estimate.

What it builds on:

- A good vectorized interpreter and a compiling engine are close. Each wins some queries: the
  compiled prototype is faster by 74% on one query and the vectorized one by 32% on another, and
  interpretation overhead is under 1.5% of run time (`kersten-2018-compiled-vs-vectorized.md`,
  `boncz-2005-monetdb-x100.md`).
- Cranelift's code is close to LLVM's at a tenth of the compile time: 1.07 s to compile and 4.62 s
  to run against 11.36 s and 4.12 s (`engelke-2024-compile-time-analysis.md`).
- Operators built ahead of time and joined at run time came within 10% of generated code in a
  production warehouse (`govindaraju-2026-fastcompose.md`).
- A compile decision made from a cost estimate, with no code kept, was turned off by default in
  PostgreSQL after six years (`fennema-nio-2026-postgres-jit-default-off.md`).
- The engines that mix the two styles on purpose report the gains: staged compiled pipelines up to
  2.2x (`menon-2017-relaxed-operator-fusion.md`), adaptive vectorized engines in production
  (`behm-2022-photon.md`, `pedreira-2022-velox.md`).

Where two designs meet the same bar, the one with less code wins. That rule decided several rows
below: no second native tier, no second code generator, the standard library's sort.

## Verdicts

### A. Tiers and code generation

| Technique | What the evidence says | Correctness | Fit | Verdict |
|---|---|---|---|---|
| Vectorized interpreter on every target | Close to compiled code on analytical queries; best vector size near 1,000 rows (`kersten-2018-compiled-vs-vectorized.md`, `boncz-2005-monetdb-x100.md`) | Bytecode can be verified before it runs | The only tier on iOS and in the browser | Build on |
| Register bytecode | A register form ran up to 5x faster than a stack form in one interpreter (`wasmi-2024-v032-register-ir.md`) | Same | Already the plan | Build on |
| SIMD primitives written by hand, one set per CPU tier, chosen once | Stable in Rust for AVX2, AVX-512, NEON and wasm `simd128`; the choice must be made once per kernel or page, never per row (`rust-2026-simd-toolchain-status.md`). Cranelift lowers vectors of at most 128 bits, so wide SIMD cannot come from generated code (`bytecodealliance-2026-cranelift-codegen-0137.md`) | Each tier is tested against the scalar one | The host already has this pattern (`defradb-rs-platforms.md`) | Build on |
| Fused primitives built ahead of time for frequent shapes | Within 10% of generated code at 3 TB (`govindaraju-2026-fastcompose.md`); the first vectorized engine already had them (`boncz-2005-monetdb-x100.md`) | Each is tested against the plain primitives it replaces | The only way toward compiled speed where no code may be generated | Build on, each kept only where measured faster |
| Cranelift at full optimization as the one native tier | 1.12x slower than optimized LLVM on x86-64 and 1.27x on AArch64, at about a tenth of the compile time (`engelke-2024-compile-time-analysis.md`). Its optimizer costs 7 to 8% compile time for about 2% better code on WebAssembly workloads (`fallin-2026-aegraphs.md`) | Generated code cannot be verified, only tested against two other executors | Already built by the host | Build on |
| A faster first native tier (single-pass allocation, or direct emission) | A direct emitter compiles about 18x faster than Cranelift (`engelke-2024-compile-time-analysis.md`, `kersten-2021-tidy-tuples-flying-start.md`); a single-pass back end under Cranelift's IR compiles 2.68x faster and has no vector support (`schwarz-2025-tpde.md`) | A second generator to test | The compile is paid once per plan per machine and the interpreter runs meanwhile | Reject for now; E4 measures whether compile time is ever the limit |
| LLVM | Ten times the compile time for 12% faster code (`engelke-2024-compile-time-analysis.md`) | Same as Cranelift | Not in any build of the host | Reject (already rejected) |
| Copy-and-patch | Needs Clang when the library is built, per target (`xu-2021-copy-and-patch.md`, `bucher-2024-pep744-cpython-jit.md`); on general code its output is 2.38x slower than unoptimized LLVM (`schwarz-2025-tpde.md`) | A build-time toolchain per target | Breaks "a Rust toolchain is enough" | Reject |
| Cranelift's Pulley interpreter as the portable tier | A scalar interpreter with no published speed numbers and no threads (`bytecodealliance-2026-cranelift-codegen-0137.md`, `bytecodealliance-2026-wasmtime-stability-tiers.md`) | | It interprets one machine-like instruction at a time; sagax's interpreter works on vectors | Reject |
| Tail-call dispatch in the interpreter | Worth 1 to 5% in a scalar interpreter (`elhage-2025-cpython-tail-call.md`); guaranteed tail calls are unstable in Rust and weakest on wasm32 (`devries-2026-rust-tail-calls.md`) | | Dispatch is paid per vector, not per row | Reject |
| Compiled code with stage boundaries | Up to 2.2x from staging; a stage in the wrong place slows a query (`menon-2017-relaxed-operator-fusion.md`) | | sagax's stages are page-sized by construction | Build on |
| Compile when measured work passes measured compile cost | The adaptive rule matches the best fixed choice (`kohn-2018-adaptive-execution.md`); deciding from a planner estimate failed in production (`fennema-nio-2026-postgres-jit-default-off.md`) | | Already the plan's rule | Build on |
| Guessing a pipeline's remaining rows to decide | Works when the row count is known (`kohn-2018-adaptive-execution.md`) | | A paged source does not know its size | Partial: work is counted across runs of a plan instead |

### B. The cache and reuse

| Technique | What the evidence says | Correctness | Fit | Verdict |
|---|---|---|---|---|
| A plan keyed without argument values | A cache that kept values in its key gained 4.8% (`wu-2024-impala-codegen-cache.md`); plans without values are the norm (`singlestore-2026-code-generation.md`) | Three bugs seen elsewhere: a parameter's type missing from the key, a list keyed by its value, and constants that should have stayed constants (`mongodb-sbe-plan-cache.md`, `singlestore-2026-code-generation.md`) | Already the plan; the three bugs become rules | Build on |
| Compiled code kept across restarts | A hit rate above 99.9% still left cold queries 26.3x to 39.1x slower, and "software upgrades clear local caches" (`govindaraju-2026-fastcompose.md`) | | Already the plan | Build on, and an upgrade must not empty the cache |
| Every code generator setting in the code tag | Cranelift's own cache keys on the function, the target and every flag (`bytecodealliance-2026-cranelift-codegen-0137.md`) | A missing setting runs code built for other rules | The plan's tag lacks the settings | Build on |
| Code mapped from a file | Wasmtime does it; the file "must remain unchanged" while mapped, and a file from outside the trust boundary is code execution (`bytecodealliance-2026-wasmtime-module-deserialize.md`) | | The plan's four rules and its digest cover both | Build on |
| A few plan variants per query, chosen by how many rows a value matches | SQL Server keeps up to 3 variants per predicate (`microsoft-2026-sqlserver-psp.md`); PostgreSQL compares five custom plans to a generic one (`postgresql-2026-prepare-generic-custom.md`) | | Not needed while the host plans every request: another index is another plan. Needed if the host skips planning (D13) | Partial, tied to D13 |

### C. Execution techniques

| Technique | What the evidence says | Correctness | Fit | Verdict |
|---|---|---|---|---|
| Selection vectors by default | Best when few rows survive, from 0 to 15% (`ngom-2021-filter-representation.md`) | | The plan's default | Build on |
| Computing all rows and marking survivors in a bitmap | 3 to 11x faster above that share with SIMD, measured on AVX-512 only (`ngom-2021-filter-representation.md`); the crossover was 30% on one machine and 80% on another (`raducanu-2013-micro-adaptivity.md`) | Must be safe for rows that did not survive | Thresholds differ per CPU | Partial: added per primitive after it is measured |
| Compacting sparse chunks | 39% of chunks leaving a hash join held one row; 4.6 to 11.8% faster end to end (`qiao-2025-data-chunk-compaction.md`); 1.5x on one query (`behm-2022-photon.md`) | | The plan said rows are never compacted | Build on |
| 16-byte string views with a 4-byte prefix | 20 to 200% on string-heavy queries, after every kernel was reworked; the view alone slowed queries (`hao-2024-stringview-datafusion.md`, `pedreira-2022-velox.md`, `cedardb-2024-german-strings.md`) | A view is valid only while its page is | Already the plan's shape | Build on |
| Reordering the parts of a filter while it runs | In production (`pedreira-2022-velox.md`) | The result never depends on the order | Counts are free | Build on, from counts |
| Choosing among several versions of a primitive by timing them | 9% end to end (`raducanu-2013-micro-adaptivity.md`) | | Needs a cheap timer, which wasm32 lacks | Partial: choices a count can make are in; a timed choice is deferred |
| Sort on one byte key per row | Row sort on normalized keys matches or beats compiled engines (`kuiper-2023-rows-made-for-sorting.md`). Rust's sort panics on an order that is not total (`rust-2024-sort-driftsort-ipnsort.md`) | Bytes compared as bytes are always a total order | The host's index keys are already such bytes | Build on, with the standard library's sort |
| Spilled rows addressed by page and offset | About 3x slower at twice the data, against more than 10x without (`kuiper-2024-external-hash-aggregation.md`) | No raw pointer is ever written out | The host owns spilling | Build on |
| A join table built once, with a small filter tag per slot | 2x over open addressing (`birler-2024-unchained-hash-tables.md`) | Its pointer tags need 48-bit addresses and a CRC instruction | wasm32 has neither | Partial: the ideas in a portable form |
| Interleaved or prefetched lookups | 2 to 3.7x when data is beyond the cache (`psaropoulos-2017-interleaving-coroutines.md`); 2.7 to 5.1x slower when it is cached (`jonathan-2018-coroutines-killer-nanoseconds.md`) | | Sorting the keys first gives up to 2.6x with no extra code (`psaropoulos-2017-interleaving-coroutines.md`) | Partial: sorted key requests now; prefetching only after it is measured |
| AVX-512 | 8.4x on one kernel, 1.4x on the whole query (`kersten-2018-compiled-vs-vectorized.md`); no clock penalty on recent CPUs, a fixed one on older servers (`chipsandcheese-2024-zen5-avx512-clocks.md`) | | One more primitive tier | Partial: a tier with a cap the host can set |
| Vectors for a one-row request | "Not the optimal fit" (`pedreira-2022-velox.md`); "little benefit" (`kersten-2018-compiled-vs-vectorized.md`) | | Most application requests are small | A known weak spot: the fixed cost per query gets its own gate, and native code matters most here |
| A faster varint format | Twice as fast, by changing the stored format (`lemire-2017-stream-vbyte.md`) | | sagax reads the host's format | Reject |

### D. Decoding documents

| Technique | What the evidence says | Correctness | Fit | Verdict |
|---|---|---|---|---|
| Compiling the decode of a layout known ahead | Cheap when the layout is known (`karpathiotakis-2016-proteus-engine-customization.md`); the gain is modest when the scan waits on memory or other per-row work dominates (`freund-2016-postgres-jit-deform.md`) | Must equal the host's decoder | The plan's main bet for a document store | Build on, gated: E0 and E5 measure it before anything is built on it |
| Decoding output fields only for surviving rows | In production (`pedreira-2022-velox.md`) | | Already the plan's stage order | Build on |
| Moving frequent paths into columns when data is written | Per block of 1,024 rows (`durner-2021-json-tiles.md`) | Needs the host at write time | A host change | Deferred, in the host |

### E. Platforms

The full table, with a source for every cell, is `sources/platform-matrix.md`. What it means for the
targets the host builds (`sources/defradb-rs-platforms.md`):

| Target | Native code | Verdict |
|---|---|---|
| Linux x86_64 and aarch64 | Both load modes work. The copied mode is refused under a write-or-execute policy; the from-file mode is refused on a `noexec` mount and where SELinux denies it (`man7-2026-pr-set-mdwe.md`, `linux-2026-mm-vma-mdwe.md`, `systemd-2026-memorydenywriteexecute.md`, `man7-2026-mount-noexec.md`, `lkml-2019-smalley-selinux-wx.md`) | Both modes; the start-up test tries each exact call sequence and uses what passes |
| Linux aarch64, in addition | New code must be made visible to every core before another thread runs it; pages are 4, 16 or 64 KiB (`bytecodealliance-2026-jit-icache-coherence.md`, `man7-2026-membarrier.md`, `kernel-2026-arm64-memory-layout.md`) | A step of the load job; the page size is in the code tag |
| macOS arm64 | Unsigned code in a file does not run. Copied code runs; under the Hardened Runtime the host executable needs an entitlement (`apple-2026-porting-jit-apple-silicon.md`, `apple-2026-hardened-runtime-entitlements.md`, `apple-2026-platform-security.md`) | Copied mode only |
| macOS x86_64 | Copied code runs; from-file is not verified (`apple-2020-big-sur-universal-apps-notes.md`) | Copied mode |
| iOS and the simulators | No generated code, by platform rule and by store rule (`apple-2026-platform-security.md`, `apple-2024-dts-forum-runtime-code.md`, `apple-2026-app-review-guidelines.md`) | Interpreter only, for good |
| Browser | No native code. A new WebAssembly module can be compiled at run time and can share the main module's memory, if the page's policy allows it (`w3c-2026-wasm-js-api.md`, `mdn-2026-csp-wasm-unsafe-eval.md`). The browser does not cache such modules (`v8-2019-wasm-code-caching.md`). One engine did this outside a browser page (`haffner-2023-mutable-wasm.md`) | Interpreter now; a module per plan is unproven and gets an experiment |
| Windows | Works, but a mapped file cannot be deleted, mapped views do not merge, and unwind tables must be registered (`microsoft-2026-file-deletion-mapped.md`, `microsoft-2024-mapviewoffile3-placeholders.md`, `microsoft-2026-x64-unwind-registration.md`) | Still deferred; three rules of the cache need their own design there |

### F. Coverage of the first host

`sources/defradb-rs-inventory.md` lists 52 places where the host runs a query-like computation.
Mapped one by one in `docs/plans/coverage-defradb.md`: 46 run on sagax and 6 stay in the host
because they are writes, remote calls or callbacks. Coverage needs 14 additions to sagax. The same
read found eight costs in the host's read path that no query engine can remove.

## The simplest design that meets the bar

- One native tier, not two. Keeping the code makes a second, faster compiler unnecessary until a
  measurement says otherwise.
- One code generator. Wide SIMD comes from Rust primitives that both tiers call, not from a second
  back end.
- Choices from counts, not from timers. How many rows went in and came out is exact and free on
  every target.
- The standard library's sort over byte keys. A radix sort is added only if it measures faster.
- No new dependency. Everything above is Rust, Cranelift and kovan, which the host already builds.

## What is not proven

Nothing below is measured for sagax. Each line names what settles it.

| Open point | Settled by |
|---|---|
| What share of a query's time is decode, awaits, parsing, planning and expression evaluation in the host today | E0 |
| Whether the interpreter beats the host's engine | E5 |
| Whether native code beats the interpreter on document scans dominated by decode | E5, then the Phase 5 gate |
| The fixed cost of a one-document request, and whether native code pays at one row | E7 (new) |
| Cranelift compile time and code speed per kernel class: with and without its optimizer, with each register allocator, and built for size against built for speed | E4 |
| The best vector size, the selection thresholds and the compaction threshold on AVX2, AVX-512, NEON and `simd128` | E5 |
| Which fused primitives pay | E5, from the shapes E0 finds |
| Whether AVX-512 should be held back on any CPU the host runs on | E5 |
| Running code from a file on Linux aarch64, at 16 and 64 KiB pages, on a `noexec` mount, under a write-or-execute policy and under SELinux | E2 |
| macOS: which entitlements the host's released binary and an application built on it carry | E2 |
| A WebAssembly module per plan in a browser: speed against the interpreter, compile delay on the one thread, the size of the module | E8 (new) |
| The interpreter in the host's size-optimized browser build | E8 (new) |
| Prefetched hash probes | Phase 6 measurements |

Claims in the sources that were not checked against a primary source, and are used only as stated
there:

- The early numbers for Cranelift's optimizer (`fallin-2026-aegraphs.md`, the two items marked not
  verified).
- That Impala's cache is on by default since 4.3 (`wu-2024-impala-codegen-cache.md`).
- The clock behaviour of client Ice Lake CPUs (`chipsandcheese-2024-zen5-avx512-clocks.md`).
- macOS behaviour for a process without the Hardened Runtime: the open source and Apple's text do
  not say the same thing (`apple-2026-xnu-source.md`).
- Windows: dynamic code policy against executable file mappings; the arm64 unwind interface
  (`microsoft-2017-edge-acg-blog.md`).
- Whether Chrome still limits synchronous compilation on the main thread
  (`chromium-2023-wasm-sync-compile-limit.md`).
- FreeBSD and OpenBSD file mappings (`freebsd-2026-wx-sysctl.md`, `openbsd-2026-mmap-wx.md`). Neither
  is a target of the host.

Gaps in the search, from the search logs: Hekaton's native compilation was not searched; no primary
measurement of SIMD decoding for self-describing binary formats was found; no measurement isolates
string views from the kernel changes that came with them; the policy of Apple's arm64 page monitor is
not in the open source.

## Questions for the plan

1. A compiled tier in the browser, as a WebAssembly module per plan: plan it after an experiment,
   or leave it out.
2. The host's build settings: it builds Cranelift for size, and its browser build is for size
   throughout. Speed for the code generator and for the sagax crate costs binary bytes.
3. If the host stops planning each request (D13), a rule for plan variants is needed.

## Changes

- 2026-12-01: first version.
