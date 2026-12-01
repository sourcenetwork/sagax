# Plan: sagax, a pluggable query compilation engine

> Status: PLAN ONLY
> Source research: none, operator-directed. Evidence is a code read of defradb.rs (8fb0b5e71),
> afterburner (98a39d2), kovan (7355dc8), regolith 0.2.5 and cranelift-codegen 0.137.2, plus one small
> local check of mapped execution, all on 2026-12-01. No performance number is measured.
> No product code until this plan is approved.

Diagrams: [diagrams/](diagrams/README.md). Status table: [STATUS.md](STATUS.md).

## 0. TL;DR

- sagax is a library, in its own repository, that takes a typed query plan from a host database and
  runs it as whole pipelines. A vectorized interpreter runs on every target. Native targets add a
  Cranelift tier. It parses no query language and does no I/O.
- One query cache, shared by every worker. A plan's native code is compiled in one place, and every
  worker runs that same code. No worker keeps a cache of its own, so a query never meets a second compile because
  it landed on another core.
- It embeds in a thread-per-core host with no thread, runtime, lock or blocking call of its own.
  Workers call three functions that touch memory only and never wait. Everything that can block or
  wait is a job the host runs where it chooses.
- The query cache is a local directory of `.sgax` files under a byte cap set through the builder
  (512 MiB in the first integration). It survives a crash at any point, and old files are evicted.
  The same file format can later be shipped with an application or shared between nodes.
- Row stores and column stores are both served: rows are decoded by a declared layout that sagax
  compiles, columns are lent as they are.
- Honesty: no speed number exists yet, so "fastest" is a gate, not a promise. Phase 0 measures before
  anything is built. What can be guaranteed is correctness and safe failure: three executors must
  agree on every plan, and every assumption in this plan has a fallback that is already proven (3.1).
- Scale: a pipeline holds one page of input. Operators that must keep rows (sort, group, join build)
  are charged to the host's memory ledger and spill through the host. Nothing scales with table size.

### 0.1 How it works, in plain words

1. A query arrives on a worker. The host turns it into a sagax plan. Values such as the `10` in
   `age = 10` are not part of the plan; they travel beside it.
2. sagax looks the plan up in one table in memory. Every worker uses the same table.
3. What the worker does next depends on what it finds:
   - the plan with native code: it runs that code;
   - the plan without native code: it interprets the plan's bytecode;
   - no plan: it makes the bytecode, runs it, and the plan is added to the table.
4. A plan that is used enough is compiled to native code in the background. The code is written
   into a `.sgax` file and then run straight from that file, with no copy where the platform allows
   it (D1).
5. After a restart the `.sgax` files are read back, so nothing is compiled a second time.

A `.sgax` file is a box of fixed size that holds many compiled queries, not one. For each query it
holds the plan, the bytecode and the native code. The cache directory is a row of these boxes, and
when the byte cap is reached the oldest box is deleted. The rest of this plan calls one such file a
segment.

![What a .sgax file is: many compiled queries in one file of fixed size](diagrams/10-sgax-file.png)

Source: [diagrams/10-sgax-file.mermaid](diagrams/10-sgax-file.mermaid).

Copies: no byte is copied per row, per page or per query unless its form must change. Every copy
that remains is listed in 2.3 with how often it happens and why.

### 0.2 Decisions

Decided by the operator:

| Decision | Choice |
|---|---|
| Code generation | Interpreter on every target, Cranelift on native targets |
| Boundary | sagax owns whole pipelines |
| Input contract | Row stores and column stores, of equal rank: declared layouts and a staged pipeline for rows (option 3), lent column batches for columns |
| First host | defradb.rs |
| Repository | `github.com/sourcenetwork/sagax`, default branch `master`, used as a library |
| Concurrency substrate | kovan |
| Threading | Thread-per-core, easily embedded |
| Compiled-query storage | Exactly one query cache, shared by every worker; no per-worker cache. An engine never has a second store. A process that holds several databases is D10 |
| Plan reuse | Queries that differ only in argument values share one plan, one record and one compiled code |
| Cache | On disk, crash resistant, byte cap configured through the builder, files evicted |
| File extension | Every file that holds compiled queries is a `.sgax` file |
| Shipping and sharing | Later: compiled queries shipped with an application, and shared between nodes over the network (pinc in defradb.rs). The file format allows both from the start |
| Copies | Zero-copy wherever a copy is not a required transformation |
| Property tests | ephyra, in a `pbt/` workspace as pinc has |
| Docs | Committed and pushed to the repository regularly; diagrams as Mermaid with rendered PNG and SVG |

Open, each with the choice this plan assumes until the operator says otherwise:

| # | Question | Assumed |
|---|---|---|
| D1 | How compiled code is loaded: run straight from the cache file where the platform is proven, copied into executable memory elsewhere; or always copied | Run from the file where proven, copied elsewhere (2.6) |
| D2 | License of sagax | Apache-2.0, as kovan |
| D3 | Cache integrity: checksum always, keyed MAC when the host supplies a key, or MAC mandatory | Checksum always, MAC optional |
| D4 | Windows | Deferred, named in STATUS.md |
| D5 | Where Phase 0 measurements run: this shared host or CI | CI, plus one quiet local run if allowed |
| D6 | Crate layout: one crate with a `jit` feature, or a workspace | One crate, modules by seam |
| D7 | regolith read path: an adapter on today's API first, or two additions to regolith planned in from the start (a page call without one allocation per key, a batched point read without copies) | Adapter first; E6 decides the additions |
| D8 | Cache contents when the host encrypts its data at rest: plan bytes in clear, plan bytes encrypted with a host key, or memory only | Plan bytes encrypted when a key is supplied; code stays in clear (2.6) |
| D9 | Who adds a record to the shared index: a job only, so a worker never waits but a new plan can be lowered to bytecode more than once until its job has run; or the worker itself, so the record is shared at once but the worker can spin while kovan's map is resized | A job only (2.6, 2.7) |
| D10 | A process that holds several databases (the FFI node registry and the in-process tests of defradb.rs do): one engine per database, or one engine for the process shared by all of them | One per database: each has exactly one query cache, shared by all its workers, in its own directory (2.10) |
| D11 | How a `.sgax` cache file is laid out: one file per segment holding records and code, or code in the `.sgax` file and records in a second file beside it | One file per segment (2.6) |
| D12 | What a node uses from a file another node made: plan bytes only, lowered and compiled locally; or also bytecode after verification; or also native code under a shared key | Plan bytes from anyone; bytecode and native code only from the host's own files (2.6) |
| D13 | A request the host has seen before: the host parses it and builds its plan again to look the record up, or the cache also finds a record by the request bytes the host hands it, so the host skips its own parsing and planning | The host builds the plan each time. E0 measures what parsing and planning cost in defradb.rs, and that decides |
| D14 | Plan bytes and bytecode at start: read once from the `.sgax` file into memory, or mapped and used in place with no copy | Read once, in a job. Bytes the verifier checked can then never change, a disk error stays an error value, and no worker waits on a page the kernel dropped (2.3) |
| D15 | The plan as the host builds it: a tree that is encoded into its key bytes on every query, or the builder writes the key bytes directly, so a hit copies and allocates nothing | The builder writes the key bytes directly (2.2) |

## 1. Problem and context

What the code read of defradb.rs found (paths under `crates/`):

- Every request is parsed and planned again; there is no plan reuse
  (`engine/query/src/runner/query/mod.rs:79`).
- Rows are `Vec<Option<serde_json::Value>>` and filters are untyped JSON maps interpreted per row
  (`engine/query/src/doc.rs:14`, `engine/query/src/mapper/filter/filter_impl.rs:240`).
- Execution is one row per boxed async `next()` per node (`engine/query/src/planner/traits.rs:26`).
- A stored document is one value in the `DFV\x01` format: a list of parts, each with an id, a kind
  tag, a priority, a name and length-prefixed bytes (`building-blocks/crdt/src/stored.rs:15`). Every
  field is decoded into an owned value whether the query needs it or not.
- A full scan awaits three point reads per row: DocID mapping, deletion marker, version
  (`database/db/src/collection/stream.rs:103-128`).
- Index keys are typed and order-preserving and are already compared as raw bytes
  (`engine/storage/src/index/range_iterator.rs:377`).
- regolith 0.2.5 lends a value by reference (`DbSlice`, one reference count) on a forward scan of
  table files, and copies it once for a memtable entry, a reverse scan or a merge result
  (`src/iter.rs:287`). Keys are stored prefix-compressed and are always rebuilt (`src/slice.rs`).
  A page is a list of key and value pairs, bounded by bytes (`src/transaction/cursor.rs:400`); there
  is no contiguous page buffer.
- defradb.rs's adapter over it passes one entry per awaited call
  (`engine/storage/src/backends/regolith/iterator.rs`), and no code calls a batched point read.

Constraints that make this non-trivial:

- Two shipped targets cannot run generated native code: `wasm32-unknown-unknown` and iOS. One plan
  must run everywhere with identical results.
- Hosts are thread-per-core. sagax may not block a thread, await, spawn a thread or own a runtime.
- A query can arrive on any worker. Compiled code must be found by all of them, so it lives in one
  shared place.
- A document store has sparse, partly dynamic rows. Decoding, not arithmetic, is the per-row cost a
  compiler has to remove.
- sagax must stay database-neutral: no host name, format or rule is hardcoded in it.

Where afterburner stands: it is a sandbox on wasmtime and QuickJS with no code generator of its own.
Each call gets a fresh store, fuel and epoch checks, and one copy per column in and out
(`afterburner-wasi/src/wasm_engine.rs`, `thrust_columnar`). That suits untrusted UDFs, not a kernel
called once per page. It is listed under rejected forks; moving lens onto it is a separate item.

## 2. Approach

### 2.1 Shape

The host lowers its own query to a sagax plan, hands sagax pages, and fulfils the requests a running
pipeline returns. Seven plug points, each a trait or a declared value:

| Plug | What the host provides | Why it is a plug |
|---|---|---|
| Frontend | A sagax plan built through the plan builder | sagax parses no query language |
| Catalog | Types, fields, indexes, row estimates, a version | Plans are typed against it; its version is in the plan key |
| Layout | For a row store, a declared description of how stored bytes decode. For a column store, the column types. Key builders for scan bounds | sagax compiles the row decode; the description is the single source |
| Dialect | Scalar functions and operators: signatures, null rules, ordering, error values | Semantics are the host's; sagax supplies none of its own |
| Steps | Fulfilment of pipeline requests: row pages or column batches, keyed lookups, host steps, spill | sagax never does I/O |
| Jobs | A place to run blocking work, and a nudge when work is waiting | sagax owns no thread |
| Ledger | Memory grants | Every byte sagax holds is charged to the host first |

![The shape of sagax: what the host plugs in, the one query cache, the two tiers](diagrams/01-shape.png)

Source: [diagrams/01-shape.mermaid](diagrams/01-shape.mermaid).

### 2.2 Plan and key

- The plan is a typed tree of relational operators over typed expressions.
- The plan builder writes that tree as one byte string, in one pass, into a buffer from the worker's
  scratch memory. Those bytes are the plan and its canonical encoding at once: no tree is built
  beside them and nothing is encoded afterwards (D15). A node's children are written in order
  inside it, so a tree has exactly one byte string.
- Argument values are never part of a plan. The plan builder turns every literal into a typed
  parameter slot, and the values travel separately, into `start`. `WHERE age = 10` and
  `WHERE age = 8` are therefore the same plan, the same record and the same compiled code. The
  builder has no way to put a value into a plan, so a host cannot lose reuse by forgetting to mark
  a literal.
- A list (`IN (...)`) is one parameter of list type, so its length does not change the plan. A limit
  and an offset are parameters too.
- What does make a different plan: a different shape (collections, fields, operators, sort order) or
  a different argument type (an integer against a float).
- The plan is chosen without looking at the values: a value that matches very many rows runs the
  same plan as one that matches few. That is the price of reuse. Which index a plan uses is the
  host planner's choice when it lowers the query.
- A type checker rejects an ill-typed plan before anything runs. It runs when a plan is first seen;
  a hit means these same bytes passed it before, under the same catalog.
- Two plans have the same bytes only when they are the same plan (proved in Lean, Phase 1).
- A lookup hashes the bytes in place with rapidhash and confirms a hit by comparing the bytes
  themselves, so a hash collision can never select the wrong code. On a hit nothing is copied or
  allocated. On a miss the bytes are copied once, into the new record.
- The plan key is the canonical bytes plus everything that changes the bytecode: catalog version,
  layout digest, dialect digest and bytecode version. The bytecode version is the sagax release's,
  because any release may change the lowering. The key names no machine, so it means the same on
  every target. The index and every record are keyed by it.
- Native code carries a tag of what it was built for: helper table signature digest, sagax codegen
  epoch, target triple, CPU feature set and page size. Code whose tag is not this process's is never
  run; its record keeps its bytecode and is compiled again.
- The catalog version is one value for the whole catalog. Any catalog change (a new collection, a
  schema change, an index added or dropped) therefore makes every cached plan a miss: each is lowered
  and compiled again, and the old records leave with their segments. Results stay correct. Keying a
  plan by only the catalog entries it names is deferred (STATUS.md).

### 2.3 Data: rows, columns, vectors

A scan takes its input in one of two forms, of equal rank. Inside sagax both become the same
vectors, so every operator, both tiers and every test are shared.

Rows (a row or document store):

- A layout description declares records, length prefixes, tags, varints, fixed-width numbers and
  self-describing scalars. The interpreter interprets it and the Cranelift tier compiles it, so the
  two tiers cannot disagree about a format.
- A pipeline reads a page: an array of key and value slices the host fills. The bytes stay where the
  host holds them (for regolith, in its cached blocks) and are valid until the host releases the
  page. The layout is applied to each value and each key, not to one framed buffer.
- Variable-length values are views: a pointer and a length into those bytes, with a short inline
  prefix for fast comparison. They are never copied while the page is alive.
- Fixed-width values are decoded into typed vectors with a validity bitmap. A selection vector marks
  surviving rows; rows are not compacted.
- Stages run in this order: decode the fields the predicates need, evaluate predicates, then decode
  the output fields for surviving rows only.
- A row the layout cannot handle (an unknown tag, a legacy encoding, a dynamic value) goes to the
  host's fallback decoder for that row and is patched into the vectors. It is slower, never rejected.
- A field the host must transform first (decrypt, migrate through a lens) is declared opaque. The
  pipeline asks for it as one host step per page.
- A row host with no layout description can decode into column batches itself. It gives up the
  compiled decode and nothing else.

Columns (a column store, or a columnar file or index of a row store):

- The host lends a column batch: for a run of rows, one buffer per column. Fixed-width values are in
  machine form with a validity bitmap; variable-length values are offsets and bytes.
- The buffer layouts are those of the Arrow columnar format, so a host built on Arrow lends its
  buffers as they are. sagax does not depend on Arrow's crates.
- sagax reads a lent buffer in place. For a variable-length column it builds one view per value over
  the lent bytes; no value byte is copied.
- The request for a batch names the columns the pipeline reads, so the host touches no other column.
- An encoded column (dictionary, run-length) is decoded by the host before it is lent. Running on
  the encoded form is deferred (STATUS.md).

Both forms:

- Scan bounds are built by the host's key builders from the parameters, once per scan, and travel in
  the request, so the host can skip what lies outside them.
- One plan can scan rows in one place and columns in another.

Every copy, how often, and why. The rule: no byte is copied per row, per page or per query unless
its form must change. What is not in this table is not copied.

| What | Copy | How often | Why |
|---|---|---|---|
| The plan as a lookup key | None: the builder writes the key bytes, hashed and compared in place (2.2) | | |
| Argument values | None: borrowed from the host for the length of the run | | |
| A string or bytes value in a row | None: a view into the host's bytes | | |
| A column the host lends | None for values and validity; one view built per variable-length value | | A view lets a comparison start without following an offset |
| Varint or self-describing number into a vector | Transform | Per value read | The stored form is not the machine form |
| A key the host stores compressed | One copy into the page's key buffer, by the host | Per row | regolith rebuilds every key; it cannot lend one (D7) |
| A value the host had to build | One copy, by the host's storage engine | Per such value | regolith: memtable entries, reverse scans, merge results (D7) |
| Rows kept across pages (sort, group, join build) | Copy of kept columns, or a pinned page | Per kept row | A pinned regolith value keeps its whole block alive, so pinning is charged by block |
| Output | sagax hands the sink views. The sink writes each value once into its buffer, or keeps the page and sends the bytes by reference | Per output value | The sink is the host's wire, row or column format |
| A new plan's key bytes | One copy into its record | Once per plan | The scratch buffer is reused by the next query |
| Compiled code and its record | One write into the `.sgax` file | Once per compiled plan, in a job | Keeping bytes across a restart means writing them |
| Native code, run from the `.sgax` file | None: the file's pages are mapped | | |
| Native code, copied mode | One copy into executable memory | Once per plan per process start, in a job | Only where running from the file is not proven (D1) |
| Plan bytes and bytecode at start | One read from the `.sgax` file into memory | Once per plan per process start, in a job | Bytes the verifier checked must never change after the check, and a mapped page the kernel dropped would make a worker wait for the disk (D14) |
| Eviction | Code and records still in use are written into the newest file | Once per eviction, in a job | It frees the oldest file |

### 2.4 Pipelines and the effect protocol

- A plan is cut into pipelines at the operators that must see all their input.
- Each pipeline is a resumable state machine. `resume` runs synchronously over one page of rows or
  one column batch and returns one step: need a page, need these keys, run this host step, yield,
  or done.
- Output has no step of its own. Rows are written into the host's sink as they are produced. The sink
  bounds itself in bytes and can answer that it is full; the pipeline then stops at that row and
  returns yield, and the host flushes its sink before it calls again.
- The host fulfils the step on its own runtime and calls `resume` again. A deadline or cancellation
  is the host not calling again; dropping the state is always safe because no sagax code is running.
- A kernel call is bounded by one page and by a work budget in rows that the host passes to `resume`.
  sagax reads no clock; the host's slice rule sets the budget. Long internal work (a merge, a final
  aggregation pass) returns yield when the budget is spent.
- Errors are values: a kernel returns an error step and the dialect turns it into the host's error.
  Helper functions are `extern "C"`, do not panic, and a panic backstop converts one into an error.

![The resume loop: one call, one step back, the host does the work](diagrams/07-resume-loop.png)

Source: [diagrams/07-resume-loop.mermaid](diagrams/07-resume-loop.mermaid).

### 2.5 Tiers

| Tier | Where | Role |
|---|---|---|
| Reference evaluator | Tests only | Row at a time, no optimization. The executable specification |
| Interpreter | Every target | Register bytecode over vectors, checked once by a verifier, then run without per-instruction checks |
| Cranelift | Native targets | The same bytecode lowered to machine code |

- The state of a pipeline is defined by the bytecode, not by the tier. Both tiers are the same
  function over the same state, so a query can switch tier at any step boundary, in either direction.
- Bytecode is the same bytes on every target. It names state by slot, never by byte offset, and
  holds nothing sized by a pointer or a page; each target turns slots into offsets, the same way for
  both tiers. That is what lets a `.sgax` file made on one machine be read on another (2.6).
- A query starts in the interpreter at once. Compilation is a job (2.9); the query switches when the
  code is ready, or a later query finds it in the cache.
- A scalar function is one Rust function in the dialect. Both tiers call it. An inline lowering in
  the Cranelift tier is an optimization added per function, and each one is tested against the
  function it replaces over an edge-value set.
- Guards exist only in decode stages and typed dispatch. A failed guard sends the row to the generic
  path.
- Generated code contains no absolute address and needs no relocation: helpers and constants are
  reached through a context table passed as an argument. It can be placed at any address.
- Generated code contains no instruction that can trap. Integer division, remainder and float to
  integer conversion go through checked helpers or saturating instructions, because a hardware trap
  would end the host process.
- Both rules are checked on every compile, not assumed: a kernel whose compile result lists a
  relocation or a trap site is discarded, and its plan stays in the interpreter.
- Compile policy: a plan is compiled when its interpreted work exceeds the measured cost of
  compiling it. Both sides come from running averages, not from a constant.

What the Cranelift source says about the two rules (0.137.2, read on 2026-12-01):

- The only library calls the x86_64 backend emits are for rounding without SSE4.1, fused
  multiply-add without FMA, a byte shuffle without SSSE3, stack probes and struct arguments
  (`isa/x64/lower.isle:2973,4422,4796`, `isa/x64/abi.rs:622,830`). The aarch64 backend emits one, for
  struct arguments (`isa/aarch64/abi.rs:1141`).
- sagax passes no struct argument, leaves stack probes off (the default) and emits those operations
  only when the CPU has the feature; otherwise it calls a helper through the context table.
- `TargetIsa` is `Send + Sync` (`isa/mod.rs:284`), so one target description serves every job.

### 2.6 The query cache: one store

An engine has exactly one query cache. It is the only place a compiled query lives, and every worker
uses it. A host builds one engine per database, so a process that holds one database has exactly one
cache (D10 covers a process that holds several).

```rust
let engine = sagax::Engine::builder()
    .catalog(catalog)
    .dialect(dialect)
    .layouts(layouts)
    .ledger(ledger)
    .jobs(jobs)
    .cache(
        sagax::CacheConfig::dir(path)
            .max_bytes(512 << 20)   // on disk
            .max_memory(64 << 20),  // in memory; an example value, E4 sizes it
    )
    .build()?;
```

Both bounds are required; neither has a default. Other cache settings: `integrity_key`, `load_mode`
(from the file or copied; the default follows the platform and a startup probe), `lock_memory`,
`warm_on_open`. `CacheConfig::memory()` gives the same cache with no directory: nothing is persisted
and only `max_memory` applies. A disk cap too small for four segments is a build error that names the
minimum.

What is in it:

- One index, in memory: from the plan key to one record. Every worker looks plans up in this same
  index. Only jobs add to it or remove from it (2.7 says why).
- One record per plan: its key bytes, its bytecode, its counters, and a slot for native code that is
  empty until the code is compiled, written and loaded.
- One directory of `.sgax` segment files that hold the records and the native code.

![The one query cache: one index in memory, one directory on disk](diagrams/04-query-cache.png)

Source: [diagrams/04-query-cache.mermaid](diagrams/04-query-cache.mermaid).

How a query finds its code:

- `prepare` looks the plan up. A hit returns the shared record.
- On a miss the worker lowers the plan to bytecode, verifies it, and runs its query with that record
  at once. It also queues the record, and a job adds it to the index. If the plan is in the index by
  then, the first record stays and the later one is dropped when its query ends. The index never
  holds two records for one plan.
- Until that job has run, the same plan arriving again is lowered again. Nothing is compiled twice,
  because only a record that is in the index asks for native code.
- A record in the index asks for native code through a flag that only the first asker sets, so a plan
  has at most one request in flight, whichever workers run it. The job that answers loads the
  record's code from disk when it is there and passes its digest, and compiles it otherwise.
- A request the full job queue drops clears the flag and is made again later. A kernel the relocation
  and trap check rejects, and a batch a failed write drops, leave the flag set: that record does not
  ask again, so neither a bad kernel nor a failing disk is answered with compile after compile.
- When the code is loaded, the record's slot is set. Every worker sees it at its next step.
- Lowering runs on the worker and takes time in proportion to the plan, never to the data, as the
  host's own planning does. E4 measures it. If it is not small against a worker's slice, `prepare`
  takes a budget and yields the way `resume` does.

![A query from arrival to rows, and the work that goes to jobs](diagrams/02-query-flow.png)

Source: [diagrams/02-query-flow.mermaid](diagrams/02-query-flow.mermaid).

Files:

- The directory holds segments. A segment is one file, `<number>.sgax`. Every file that holds
  compiled queries has that extension, in the cache and when shipped.
- A cache segment has a fixed size and is fully allocated when it is created. Machine code fills
  whole pages from the front. Records are appended from the back, each ending with its length, so
  the scan at start walks them from the back. A page holds code or records, never both, and the
  segment is full when the two would meet, so no split between them is fixed in advance. Only code
  pages are ever mapped; records are read with ordinary reads.
- A header names the format version. A record holds: magic, segment id and its own offset, the plan
  key, the canonical plan bytes, the bytecode, metadata (parameter slots, guard table), and, for its
  native code, the tag, the range and a digest of the code. A digest covers the record.
- The cache directory holds compiled plans only. A plan that is still interpreted lives in memory.
- Segments exist because Linux limits mappings per process (`vm.max_map_count`, 65530 by kernel
  default; several engines in one process share that limit) and because one file per query wastes
  most of a page each.
- One process owns a directory, enforced by a lock file. A second process gets an error telling it to
  use its own directory.

Write path, all of it inside a job. One write job runs at a time, kept by an atomic flag: a second
`run_job` call takes other work instead.

1. Take a batch of compiled kernels from the bounded queue.
2. Write their code into the next whole pages of the segment. A page is written once, completely,
   and never again.
3. Append their records to the same file.
4. Wait until the kernel reports both ranges written to the device. If that fails, the segment is
   retired, the batch is dropped and counted, and the plans stay in the interpreter.
5. Load the code (below).
6. Set each record's native slot.

Loading, two modes:

- From the file: the new pages are mapped read and execute, from a read-only descriptor, into address
  space reserved for the segment, right after the previous batch. Adjacent mappings merge, so a
  segment stays one mapping. Nothing is copied.
- Copied: the code is copied into executable memory the way wasmtime does it for the lens runtime
  that defradb.rs already ships.
- The copied mode is the proven baseline on every native target. Running from the file is enabled per
  platform only after experiment E2 proves it there, and only when the startup probe passes in the
  configured directory (a `noexec` mount, a signing rule or a security policy fails it). If executable
  memory is refused as well, the native tier is off. The resolved mode is logged once.

Why each rule of the from-file mode exists:

| Rule | What it prevents |
|---|---|
| The segment file is fully allocated at creation | A mapped page with no disk block behind it; a full disk is reported when the segment is created, not while code runs |
| A page is written once, then mapped | A page changing under a core that may already have fetched instructions from it |
| Writeback is waited for before the code is used | The kernel dropping a code page and reading back bytes that never reached the device |
| The mapping comes from a read-only descriptor | The mapping being switched to writable. The local check showed a mapping from a read-write descriptor can be |

Reading back at start:

- `build` takes the directory lock and runs the load-mode probe. It is the one call that touches
  files outside a job, so the host calls it at start, off its workers.
- A job then waits once for each segment's pending writeback and reads its records, one segment per
  unit of work. The scan stops at the first record whose digest fails; everything after it is
  discarded.
- The index is filled from the records that pass, newest first, until the memory bound is reached.
  A record whose plan key names another catalog, layout, dialect or bytecode version is skipped. A
  record whose code was built for another target, CPU or build keeps its bytecode and loses its
  code. Bytecode is read from the record and passes the verifier before it is used. If two records
  carry the same key (a plan trimmed from memory and compiled again later), the newer one is used.
  Code is not trusted yet.
- A query that arrives before that job has finished misses, and runs in the interpreter.
- A record's code is checked against its digest once per process, by a job, before its first
  execution. The query that needed it runs in the interpreter meanwhile. `warm_on_open` checks every
  record at start instead.

Crash resistance:

- After a crash a record is absent, complete, or fails a digest. A record that fails is never
  executed.
- A record names its own segment and offset inside its digest, so stale bytes left by the file system
  at another position cannot pass.
- sagax deletes only files that carry its naming and magic. Anything else in the directory is counted
  and reported once.

Bounds and eviction:

- Disk: the cap counts the allocated bytes of every segment file, including segments already evicted
  but still mapped by a running kernel. The directory never exceeds the cap; usable capacity is the
  cap minus one segment.
- When a new segment is needed and there is no room, the oldest segment is evicted. Records used
  since the last pass are written into the new segment as a fresh batch, up to half a segment so
  eviction always frees space. The rest are dropped and compiled again on demand.
- Order of an eviction: the slot of a record carried over is switched to its new code once that is
  loaded; the slot of a dropped record is cleared; then the old file is unlinked.
- A slot's value holds a reference on its segment's mapping, and a kernel call holds a guard for its
  whole length (2.7). So a mapping is released only when no slot points into it and no kernel call is
  inside it. The bytes return to the cap when the mapping is released.
- Memory: `max_memory` bounds the in-memory part (keys, plan bytes, bytecode), charged to the ledger.
  The job that adds a record first removes the coldest records until the new one fits. A removed
  record's native slot is cleared, so no record outside the index points into a segment; its code
  stays on disk until its segment is evicted. A plan whose record cannot be added still runs in the
  interpreter; it is not cached this time.
- Loaded code: run from the file, it is file-backed and bounded by the disk cap. Copied, it is memory
  charged to the ledger, also bounded by the disk cap, because only code that is in a segment is
  loaded. With no directory it is copied and counts against `max_memory`.

![The cache work that runs in jobs: at start, add a plan, write a batch, evict](diagrams/05-cache-jobs.png)

Source: [diagrams/05-cache-jobs.mermaid](diagrams/05-cache-jobs.mermaid).

![The life of one record, from a new plan to native code](diagrams/06-record-lifecycle.png)

Source: [diagrams/06-record-lifecycle.mermaid](diagrams/06-record-lifecycle.mermaid).

Trust:

- Native code read from disk cannot be verified beyond its digest. The directory therefore needs the
  same protection as the database files: owner-only permissions and the lock.
- With an `integrity_key` the digests are keyed, so a file this installation did not write is refused.
- Bytecode is verified structurally before use, so the interpreter tier is memory safe whatever the
  disk holds. That stored bytecode is the bytecode of its plan rests on the record's digest, as it
  does for native code.
- What the directory reveals: plan shapes (collection and field identifiers, operators) and native
  code. Literal values are never in it, because they are parameters. A host that encrypts its data at
  rest supplies a key and the stored plan bytes are encrypted with it; code cannot be, because it is
  executed. A host that cannot accept that runs the cache in memory only (D8).
- The directory is the host's choice and sits beside the database directory, never inside it.

Shipping and sharing `.sgax` files (later, not part of 0.1):

- The same format carries compiled queries out of the cache: a pack an application ships with its
  installer, or the hot plans one node offers another. Such a file holds records, is sized to its
  contents, and usually has no native code.
- What travels well: plan bytes and bytecode, which are the same on every target (2.5). An
  application that knows its queries when it is built can ship them, so a fresh install lowers
  nothing. A node that joins a cluster can be told the hot plans and compile them before it takes
  traffic.
- sagax moves no bytes. It writes such a file and reads one, both as jobs; the host carries it (over
  pinc in defradb.rs).
- What a receiver uses depends on who made the file (D12):

| Made by | Plan bytes | Bytecode | Native code |
|---|---|---|---|
| Another node | Type-checked against the local catalog, then lowered and compiled locally | Not used | Never |
| The host itself (shipped with the application, or carrying its keyed digest) | Used | Used after the verifier passes | Used only when its tag is exactly this process's |

- Why another node's bytecode is not run: after the verifier it is memory safe, but nothing shows
  that it does what its plan says. Why another node's native code is never run: it is arbitrary
  machine code inside the host's process. A digest shows that a file is intact, not who wrote it.
- Both uses need a plan key that two machines agree on. Two things are missing for that and are
  deferred with them (STATUS.md): the catalog version must come from the content of the entries a
  plan names, and a plan must name collections and fields by identifiers that mean the same on both
  machines (in defradb.rs: content-derived schema ids, not the short ids each node allocates).
- The format is fixed now so that neither use needs a format change later.

### 2.7 kovan underneath

Each line names the kovan call it relies on, read in kovan 0.2.6:

| Need | kovan piece |
|---|---|
| The index from plan key to record | `kovan-map` `HopscotchMap` with the rapidhash fast hasher; `get` on workers, `insert_if_absent` and `remove` in jobs only |
| A record's native code slot | `kovan::AtomOption`: `load`, `store_some`, `store_none` |
| Current catalog, layouts, dialect | `kovan::Atom`, swapped as whole snapshots |
| Records to add, compile requests, write batches, mappings to release | `kovan-queue` `ArrayQueue`; `push` hands the value back when the queue is full |

- `HopscotchMap::get` returns a clone of the value, so the index holds reference-counted records and
  a lookup costs one counter increment.
- A kernel call loads the native slot under a guard and drops the guard when it returns. A guard is
  never held across a step, so reclamation waits for at most one page of work.
- kovan runs the destructor of a retired value on whichever thread reclaims it, which can be a
  worker. A destructor in sagax therefore makes no system call: it pushes the mapping onto the
  release queue, and a job unmaps it.
- Only jobs write the index. A writer in kovan's map waits in a spin loop while the table is being
  resized (`wait_for_resize`, `kovan-map/src/hopscotch.rs:197`, called from every insert and remove)
  and takes a guard on its home bucket. The table grows above three quarters full, and a remove asks
  to halve it below a quarter, so sizing the map up front cannot rule a resize out. A worker may not
  spin, so a worker only calls `get`, which never waits. kovan is not changed for this.
- A lookup that misses a record another thread is adding is safe: the plan is lowered once more, and
  the first record in the index stays.
- There is no lock on any query path. The only lock is the directory lock file taken at build.
- sagax requires kovan 0.2.5 or later, so a host on regolith 0.2.5 resolves one shared copy.

### 2.8 Using it

```rust
// once per database
let engine = sagax::Engine::builder() /* 2.6 */ .build()?;

// once per worker, kept in the worker's state
let workspace = engine.workspace();

// per query, on the worker that received it
let prepared = engine.prepare(&plan)?;
let mut run = prepared.start(&workspace, &params, &mut sink)?;
loop {
    match run.resume(input.take(), budget)? {
        Step::NeedPage(request) => input = Some(host.read_page(request).await?),
        Step::NeedKeys(request) => input = Some(host.multi_get(request).await?),
        Step::Host(step) => input = Some(host.run(step).await?),
        Step::Yield => host.yield_now().await,
        Step::Done => break,
    }
}

// wherever the host lets work block
while engine.run_job() {}
```

- The snippet shows the shape; exact signatures are settled in Phase 1.
- The host builds `plan` with a builder it takes from its `Workspace`, so the plan's bytes sit in
  that worker's scratch memory (2.2). `params` is borrowed, never copied.
- `prepare` returns a handle to a record. A record carries a flag, set and cleared by jobs, that says
  it is in the index. `start` on a handle whose record is not in the index (a miss whose add job has
  not run, a later duplicate, a record a trim removed) looks the plan up once more, takes the shared
  record if there is one and queues its own again if not. A handle a host keeps for a prepared
  statement or a subscription therefore ends on the shared record and its native code.
- sagax follows semantic versioning on the plug traits. An upgrade changes the bytecode version and
  the codegen epoch, so a new build never runs bytecode or code an older build made.

### 2.9 Thread-per-core embedding

The rule: a worker thread only ever runs `prepare`, `start` and `resume`, and those touch memory
only and never wait. Everything else is a job the host runs where it chooses.

| Object | How many | Holds |
|---|---|---|
| `Engine` | One per database, so one per process unless the process holds several databases (D10). `Send + Sync` | The one query cache, and the catalog, layout and dialect snapshots |
| `Workspace` | One per worker, made on it, not `Send` | Reusable scratch memory for running queries. No plan and no compiled code |
| Run | One per query, not `Send` | The pipeline state and buffers taken from its worker's `Workspace` |
| Job | A bounded unit queued inside the engine | Add a record (trimming the coldest first), compile a kernel, check a record, write a batch, one eviction step, release a mapping, read one segment back at start |

- Nothing of its own: no thread, runtime, timer, waker or lock. sagax never calls the host back for
  I/O. The host calls `resume`, so host futures need not be `Send` and no completion is ever
  delivered to a worker.
- No blocking call and no wait on a worker. Every file call, every mapping call and every write to
  the index is inside a job.
- Jobs are pulled, not pushed. sagax queues a job and calls the host's nudge, which must not wait.
  The host calls `engine.run_job()` from a thread that may block; each call runs one bounded unit.
  Nothing waits for a job: its result lands in the cache and workers see it at their next step.
- A full job queue drops the request and counts it. A dropped compile request leaves the plan
  interpreted, and it asks again later. A dropped add leaves the plan uncached, and it is lowered
  again next time.
- What a worker writes to shared memory, in full: per query, the record's reference count (up at
  `prepare`, down when the handle is dropped) and its use counters; per query of a plan that is not
  in the index yet, one push onto the job queue; once per record, the native-code flag and one more
  push. It never writes the index. Per page and per row it writes nothing shared.
- A worker runs many queries at once. Each run takes its buffers from the worker's `Workspace` and
  gives them back when it ends. Memory comes from the host's ledger in blocks, so the ledger is
  touched per grant, not per allocation.
- One thread only (a browser, a single-core device): the host calls `run_job` between tasks, so
  nothing needs a second thread. Each call is one bounded unit, and with no directory and no native
  tier a unit only updates the index in memory. A host that never calls `run_job` still runs every
  query in the interpreter, but nothing is cached: every query is lowered again.
- Placement is the host's. sagax pins nothing and knows no core.
- Every plug trait states `Send + Sync` explicitly. A host with work stealing makes one `Workspace`
  per task instead of one per worker.
- Shutdown: each `Workspace` is dropped on its worker, then the `Engine` off the workers. Work still
  queued is dropped; it is a cache.

What the kernel still does to a worker:

- Mapping or unmapping a segment, and making copied code executable, briefly interrupts every core of
  the process. It happens per segment or per batch, never per query. E2 measures it on a busy worker.
- Code run from the file is file-backed. Under memory pressure the kernel can drop a page, and the
  next execution reads it back on the worker. The host's own program text has the same exposure.
  `lock_memory` removes it, at the cost of resident memory charged to the ledger.

In defradb.rs: the node builds one `Engine`. The nudge wakes a small task that hands
`engine.run_job()` to `Pool::spawn_blocking` (`foundation/workers/src/pool/mod.rs:448`), which already
runs on the worker when a pool has no threads. Each worker keeps one `Workspace` in its state. The
query task runs the `resume` loop and fulfils steps with regolith reads on the worker's own queue. No
worker hook is needed, because sagax owes a worker nothing between tasks.

![Thread-per-core: every worker looks plans up in the one query cache, and jobs do the rest](diagrams/03-thread-per-core.png)

Source: [diagrams/03-thread-per-core.mermaid](diagrams/03-thread-per-core.mermaid).

### 2.10 Integration contract

What sagax needs from a host, and where defradb.rs stands on each today:

| sagax needs | defradb.rs today |
|---|---|
| A Rust toolchain at or above sagax's minimum | 1.100.0 pinned in `rust-toolchain.toml`; sagax's minimum stays at or below the host's |
| One kovan in the dependency graph | 0.2.5 locked, and regolith is on the same |
| rapidhash | 4.5.1 in the workspace |
| The Cranelift the host already builds | 0.137.2 through wasmtime 50; sagax's `jit` feature follows the host's wasmtime, and is off on wasm32 and iOS |
| No runtime in a data-path crate | sagax has no runtime dependency |
| No banned lock or map type | sagax uses kovan, atomics and rapidhash only |
| Errors as `thiserror` enums | One enum |
| A license the host accepts | Apache-2.0 (D2) |
| A place to run blocking jobs | `Pool::spawn_blocking` |
| A whole page per await from storage | Missing: one entry per await. Phase 8 |
| Batched point reads | Missing: three awaited reads per document. Phase 8 |
| One typed plan for execution and explain | Missing: three planning paths. Phase 8 |
| Results equal to today's engine | The testo corpus is the judge (below) |

Where it goes in, read in defradb.rs on 2026-12-01:

- Every surface runs a query through one trait, `QueryExecutor` (`prepare_request`, then
  `execute_prepared`): HTTP (`surfaces/http/src/query_context.rs`), FFI and embedded
  (`entry-points/defra-node/src/lib.rs`), the Postgres wire surface
  (`database/pg-compat/src/handler/mod.rs`). sagax goes in below it, in the query runner, so no
  surface has an integration of its own. The CLI and the browser client were not read.
- Who is asking never enters a plan or its key. Identity, signing configuration and the DAC bypass
  stay in the request's context, in defradb.rs's query task, and access checks are host steps that
  defradb.rs runs with that context. Two identities share one compiled plan and each sees only its
  own rows.
- A response is one JSON value today (`QueryResponse.data`, `engine/query/src/executor.rs`), so the
  first sink builds that value. Streaming a response to the socket is a defradb.rs change of its
  own, in the Phase 8 package.
- Postgres prepared statements (parse, bind, execute) map onto a kept handle and its parameters.
- An application built on defradb.rs was read on 2026-12-01. Its request builder binds every value
  as a GraphQL variable, at about 550 call sites by a text count, so the text of a call site never
  changes and each is one plan under 2.2. It builds for macOS arm64, Linux x86_64, iOS and wasm32;
  the last two are interpreter only, where bytecode shipped in a `.sgax` file is all there is to
  reuse. Whether defradb.rs still parses that text on every call is D13.
- A process can hold several nodes (the FFI node registry, `entry-points/ffi/src/state/registry.rs`,
  and the in-process tests). Each node is its own database and builds its own engine, with its own
  directory (D10).

How it goes in without breaking anything:

- Adoption is per query shape. A shape the lowering does not cover runs on the existing engine, so
  every query is served on day one.
- A switch selects the engine. CI runs the whole testo corpus under both and compares.
- sagax becomes the default for a shape only when every scenario of that shape agrees. Removing the
  old path is a later, separate change.
- A wasmtime bump in defradb.rs is paired with a check that sagax builds on that Cranelift, so the
  binary never carries two.

### 2.11 Repository rules

- One crate, `sagax`, with modules `plan`, `layout`, `vector`, `vm`, `jit`, `cache`. The Cranelift
  dependency sits behind the `jit` feature. Tests live in `tests/`, never inline.
- `pbt/` is a workspace of its own for the ephyra property tests (6.1).
- Errors are one `thiserror` enum; no panic on any path reachable from the public API.
- Maps are rapidhash; shared state is kovan; no `std::sync` lock.
- No source file over 1000 lines. Bounds in `where` clauses.
- Every temporal protocol has a TLA+ model with red configurations; every data structure and
  encoding has a Lean proof. Proof files read line by line in plain words.
- Diagrams are `.mermaid` files with a rendered PNG and SVG beside each, made by
  `docs/plans/diagrams/render.sh`.

## 3. Features: correctness, honesty, scale

| Feature | Math correct? | Honest? | Scales to target? | Action |
|---|---|---|---|---|
| Canonical plan key | ok, by Lean proof of injectivity | ok | ok | Phase 1 |
| Declared layout decode | caveat: must match the host's decoder | ok | ok, per page | Fuzz against the host decoder, fall back per row |
| Column batches | ok, nothing is decoded | caveat: encoded columns are decoded by the host first | ok, per batch | A column test host beside the row one, same suite |
| Portable `.sgax` files | caveat: bytecode must be the same bytes on every target | ok: shipping and sharing are later, only the format is fixed now | ok | Bytecode digest of a fixed plan set compared across CI platforms |
| Interpreter | ok, against the reference evaluator | ok | ok | Phase 3 |
| Cranelift tier | caveat: native code cannot be verified, only tested | caveat: speedup not measured | ok | Three-way differential, guards, shadow mode, the relocation and trap check |
| Tier switch mid-query | ok, by shared state layout and a TLA+ model | ok | ok | Phase 5 |
| One query cache | ok, by one index, written by jobs only, and an insert that keeps the first record | caveat: a few shared counter writes per query; a new plan can be lowered more than once until its add job has run | not-yet: measured at 1, 4, 16 and 64 workers | Phase 3 gate |
| Crash resistance of the cache | ok, by the recovery rule and fault injection | caveat: recent entries can be lost in a crash | ok | Phase 4 |
| Byte cap | ok, allocated bytes counted | caveat: usable capacity is the cap minus one segment | ok | Phase 4 |
| Running code from the file | caveat: checked locally on Linux x86_64 only | caveat: per platform, off until E2 proves it | ok | E2, copied baseline |
| Zero-copy | caveat: per row, a number is decoded and the host's storage engine copies the key and some values; every other copy is once per plan, in a job (2.3) | ok, every copy is listed | ok | Count copies and allocations per row and per query in benches; a count above the table of 2.3 is a defect |
| Thread-per-core embedding | ok, by construction: workers touch memory only and never write the index | caveat: loading code interrupts every core; a dropped code page is read back on a worker | ok | Thread-recording test layer, E2 |
| Blocking operators | not-yet | ok | ok, by ledger and spill | Phase 6 |
| No-JIT targets | ok, interpreter only | ok: no persisted code there | ok | Stated in STATUS.md |
| Trust in the cache directory | caveat: digest, optional key, permissions | ok, stated | ok | Document for integrators |

### 3.1 Assumptions, and what happens if one is wrong

No single assumption can stop the plan. Each has a fallback that works today.

| Assumption | Evidence on 2026-12-01 | If it is wrong |
|---|---|---|
| Cranelift can emit a kernel with no relocation and no trap site | Source read (2.5) | That kernel is discarded by the per-compile check; its plan stays interpreted |
| Code can run from the cache file | A local check passed on Linux x86_64, on tmpfs and btrfs: 16 pages written, synced, mapped and run; one merged mapping; still runs after unlink | Copied mode on that platform |
| Copied code can run | wasmtime does it inside defradb.rs's lens runtime on the same native targets | Interpreter only, as on iOS and in the browser today |
| regolith's read API is enough | Source read (section 1) | Nothing to fall back from; D7 only adds speed |
| kovan's API is enough, unchanged | Source read (2.7): a lookup never waits; a writer can, so only jobs write | Nothing to fall back from |
| The host can run blocking jobs | `Pool::spawn_blocking` exists | Interpreter only |
| The layout language can express `DFV` and its values | Format read; not built | Per-row fallback decoder, then the host decodes into column batches |
| A column store can lend its buffers as they are | The Arrow layout is public and stable; not built | The host copies a batch into sagax's vectors once |
| The interpreter beats today's engine | None. E5 measures it | The plan stops before Phase 3 and is revised |
| Native code beats the interpreter for a kernel class | None. Phase 5 measures it | That class ships interpreted |
| The dialect reproduces the host's results exactly | None until Phase 8 | The shape stays on the existing engine until the testo corpus agrees |

## 4. Phases

De-risk first. No phase depends on a later one. Heavy checks (TLC, fuzzing, soaks, Miri, long
property-test budgets) run in CI, not on the operator's machine. Each phase adds its property tests
to `pbt/` (6.1).

- Phase 0 (de-risk). Each experiment records a result; a failed one changes this plan before Phase 1.
  - E0: profile defradb.rs `query_e2e`, `filter` and `document_read`. Shows how per-row time splits
    between decode, awaits and expression evaluation. Decides which pipelines matter first. Also the
    share of a small query's time that goes to parsing and planning, which decides D13.
  - E1: Cranelift emits a kernel that calls helpers through a context table, and its compile result
    lists no relocation and no trap site, on x86_64 and aarch64.
  - E2: run code from the file as 2.6 describes, on Linux x86_64 (a small local check has passed),
    Linux aarch64 and macOS arm64, and on a `noexec` mount, with records written to other pages of
    the same file while its code pages are mapped. Records which platforms get that mode.
    Also: the delay a busy pinned thread sees when another thread loads or releases code, and, on
    aarch64, a stress run of many threads executing pages as they appear.
  - E3: torn, zeroed, reordered and bit-flipped pages against a prototype recovery scan. Kill
    criterion: any failing record is accepted.
  - E4: time to lower and verify a plan, and compile time and code size per kernel class, built with
    defradb.rs's release profile (it builds Cranelift for size). Sizes segments, the memory bound and
    the compile policy, and says whether `prepare` needs a budget (2.6).
  - E5: a prototype vectorized filter against the current defradb.rs filter. Shows what the
    interpreter alone is worth.
  - E6: fill a page from regolith 0.2.5 three ways: `TxnCursor::next_page`, a cursor driven directly
    with one key buffer per page, and point reads as a `get_slice` loop against `multi_get`. Counts
    allocations and copies per row. Decides D7.
- Phase 1: plan, types, type checker, canonical encoding, dialect interface, reference evaluator.
  Gates: Lean proof of the canonical encoding; property tests of the checker and the encoding.
- Phase 2: layout descriptions, the reference decoder, row pages, column batches, views and vectors.
  Gates: Lean round-trip proof per layout primitive; property tests against a test host decoder,
  with mangled bytes; the same data read as rows and as columns gives the same vectors.
- Phase 3: bytecode, verifier, interpreter, effect driver; streaming operators (scan, index scan,
  filter, project, limit, bounded top-k, ungrouped aggregate, keyed lookup join). Also `Engine`,
  `Workspace`, the job queue and the query cache in memory.
  Gates: TLA+ model of the driver and of find-or-add in the cache; differential against the
  reference evaluator on two test hosts, a row store and a column store, with equal answers;
  allocation counts; a test host with pinned workers where any file call, mapping call or index
  write from a worker thread fails; throughput per worker at 1, 4, 16 and 64 workers.
- Phase 4: the cache on disk: `.sgax` segments, records, the write path, recovery, eviction, both bounds,
  builder configuration, probe, both load modes.
  Gates: TLA+ model of write, load, evict, release and recover; fault-injection suite; property tests
  that the directory never exceeds the cap and that a failing record is never loaded.
- Phase 5: Cranelift tier: lowering, guards, the relocation and trap check, compile jobs, tier
  switch, CPU feature keying.
  Gates: three-way differential on every kernel class; numbers against the interpreter; a kernel
  class ships only where it is faster.
- Phase 6: blocking operators in both tiers (sort, group by, hash join) with host spill.
  Gates: TLA+ model of the spill protocol; Lean proofs of accumulator merge laws; memory never above
  the ledger's grant.
- Phase 7: hardening and 0.1: shadow mode, metrics, documentation, property-test coverage work,
  API review.
- Phase 8: defradb.rs integration. Its own design package in defradb.rs, starting in `reqs/`.
  It needs, on the defradb.rs side: one typed plan shared by execution and explain, a storage call
  that returns a whole page per await, batched point reads in place of three awaited reads per
  document, one `Workspace` per worker, jobs on the blocking pool, the engine switch and the
  both-engines CI run of 2.10, and an answer for the Go-shaped explain counters.

![The phases: what each one ships and the gate it must pass](diagrams/09-phases.png)

Source: [diagrams/09-phases.mermaid](diagrams/09-phases.mermaid).

## 5. Scale and streaming

- Input: one page of rows or one column batch per kernel call. The page size is the host's
  (defradb.rs today: 256 KiB or 1024 entries; one entry can overshoot, and regolith allows a value
  up to 64 MiB).
- Working memory per query: vectors sized to one page, plus a per-query arena, both drawn from the
  worker's `Workspace`. Every allocation is charged to the host's ledger before it exists and
  released through the same seam.
- Operators that keep rows hold at most their granted budget, then spill through the effect protocol.
  Top-k is bounded by k.
- Cache: disk bytes bounded by the cap; memory bounded by `max_memory`; copied code bounded by the
  disk cap; one mapping per segment plus its reserved range.
- Jobs: one bounded queue; a full queue drops the request, and the plan stays interpreted or
  uncached until it asks again.
- Largest input a pipeline can meet: any. Nothing is sized by the table.
- Largest number of distinct plans: any. The cache holds what its two bounds allow and the rest run
  uncached.

## 6. Verification

- Three executors, one answer: the reference evaluator, the interpreter and the Cranelift tier run
  the same generated plans over generated data, including nulls, missing fields, extreme numbers and
  malformed rows. Any difference fails the build.
- Two input forms, one answer: the same generated data is served by a row test host and by a column
  test host. Every plan runs on both, and the answers must be equal.
- Cache: a file layer under test injects torn, zeroed, reordered and flipped writes and kills the
  writer at every step. Recovery must never load a record that fails its digest.
- Shadow mode in production: both tiers on sampled pages; a mismatch disables that kernel and is
  reported.
- Thread-per-core: the test file, mapping and index layers record the calling thread. A file call, a
  mapping call or an index write from a thread that owns a `Workspace` fails the test. Throughput per
  worker is measured at 1, 4, 16 and 64 workers; a drop per worker as workers are added is a defect
  to explain, not a result to accept.
- One cache: many threads prepare the same plan at once. The index must end with exactly one record
  for it, every prepare after the add job has run must return that record, and exactly one compile
  must be requested.
- Plan reuse: the same query shape prepared with different argument values, from any worker, must
  find the same record, run the same code and request no second compile.
- Platforms in CI: Linux x86_64 and aarch64, macOS arm64, `wasm32-unknown-unknown` (interpreter
  only), and an iOS build check. The bytecode of a fixed set of plans must have the same digest on
  every one of them.
- Who is asking (Phase 8, in defradb.rs): two identities running the same query shape must share one
  record, and each must see only the rows it may read.
- Performance: every change that can move a number ships before-and-after results from a script in
  the repository. A claim without a number is written as "not measured yet".
- The gate (format, lint with warnings as errors, docs, tests) is green before any push of code is
  asked for.

![Verification: what is tested and what must hold](diagrams/08-verification.png)

Source: [diagrams/08-verification.mermaid](diagrams/08-verification.mermaid).

### 6.1 Property tests on ephyra

The same arrangement pinc has (`pinc/pbt`), read on 2026-12-01:

- `pbt/` is a workspace of its own, crate `sagax-pbt`, `publish = false`. ephyra (MIT) and what it
  depends on never enter the library's dependency graph or lockfile.
- sagax comes in by path with the features an application turns on. The code tested is the code that
  ships.
- `pbt/src/lib.rs` holds shared generators, including `mangle`: one edit of a valid encoding (a
  flipped bit, a replaced byte, a cut, a doubled run, an inserted byte, a length pushed to an
  extreme), for everything that parses bytes.
- `pbt/tests/` has one file per area. Each file opens by saying where the expected behaviour comes
  from. A bug a property finds gets a `repro_*.rs` file that stays.
- The release profile keeps debug assertions and overflow checks on.
- A `coverage` feature turns on ephyra's in-process coverage, which is how generators are improved
  toward code they do not reach yet.
- `just pbt` runs `cargo test --release --no-fail-fast` in `pbt/`. CI runs it as its own job on every
  pull request. A failure prints an `EPHYRA_REPLAY` line that replays exactly that case.

Areas, by the phase that adds them:

| File | Property | Phase |
|---|---|---|
| `plan_key.rs` | Encode then decode gives the plan back; two different plans never share bytes; the same query shape built with different argument values, list lengths, limits and offsets always gives the same bytes; the checker accepts every generated well-typed plan and rejects each single-edit ill-typed one | 1 |
| `layout.rs` | The layout decoder equals the reference decoder on valid rows; on mangled rows it never reads outside the row and sends the row to the fallback | 2 |
| `bytecode.rs` | Every lowered plan passes the verifier; mangled bytecode is rejected or runs within its buffers | 3 |
| `interpreter.rs` | The interpreter equals the reference evaluator on generated plans and data | 3 |
| `driver.rs` | Output does not depend on where pages are cut, on the budget, on yields, or on a tier switch at any step; a run dropped at any step leaks nothing | 3, 5 |
| `cache_find.rs` | Any interleaving of prepares of the same plan from many threads, and of the jobs that add them, leaves one record in the index and one compile request; no interleaving has a worker thread write the index | 3 |
| `inputs.rs` | The same plan over the same data gives the same result fed as row pages and as column batches, wherever pages and batches are cut | 3 |
| `sgax_file.rs` | A written `.sgax` file reads back to the same records; a mangled one never yields a record that fails its digest, or bytecode that fails the verifier | 4 |
| `cache_model.rs` | A random sequence of add, find, evict, close and reopen matches an in-memory model; the directory never exceeds the cap; memory never exceeds its bound | 4 |
| `cache_crash.rs` | A crash at any write step, with torn, zeroed, reordered or flipped pages, never yields a loaded record that fails its digest | 4 |
| `native.rs` | The Cranelift tier equals the interpreter and the reference evaluator; every inline lowering equals the function it replaces on edge values | 5 |
| `spill.rs` | Sort, group and join equal the reference under any memory grant and any spill point; accumulator merges are associative and commutative where declared | 6 |

## 7. Status

See [STATUS.md](STATUS.md).

## Rejected forks and change log

- Rejected: LLVM. Not in any build of ours; a system dependency on every CI image and cross target;
  Cranelift is already built and license-approved through the lens runtime.
- Rejected: WebAssembly as the code target, on wasmtime or on afterburner. Every page is copied into
  the module's memory, SIMD is capped at 128 bits, and afterburner adds a fresh sandbox per call and
  its BUSL-1.1 license.
- Rejected: expression kernels only. The operator chose whole pipelines.
- Rejected: host decodes into columns as the only contract. It leaves a row store's decoding
  uncompiled. Column batches stay as one of the two input forms.
- Rejected by the operator: a Substrait adapter. Substrait as the plan format itself was ruled out by
  the check of 2026-12-01: it defines no canonical bytes, and it is not stable yet.
- Rejected: one file per compiled query. It hits the per-process mapping limit and wastes most of a
  page per query.
- Rejected: a thread or runtime owned by sagax for compiling and cache writes. A thread-per-core host
  owns every thread and its placement; background work is handed to it as jobs.
- Rejected by the operator: a plan cache per worker. The same query on another worker must find the
  code that is already compiled, so there is one query cache per process.
- 2026-12-01: plan written from the operator's direction and the code read.
- 2026-12-01: checked against regolith 0.2.5. A page is now an array of key and value slices, not one
  byte range; the host-side key copy and value copies are listed in 2.3; E6, D7 and D8 added.
- 2026-12-01: the operator required thread-per-core embedding. Section 2.9 added. "Background thread"
  replaced by host-run jobs throughout.
- 2026-12-01: the operator required one query cache per process. The per-worker front cache is
  removed; the per-worker object is now `Workspace` and holds scratch memory only. Jobs are pulled by
  the host with `run_job` instead of pushed into a host trait.
- 2026-12-01: second check, against kovan and Cranelift source and one local run. Added: the
  relocation and trap check on every compile; the four rules of the from-file load mode; the copied
  mode as the baseline; destructors that make no system call; `max_memory`; the integration contract
  (2.10); the assumptions table (3.1); ephyra property tests (6.1); eight diagrams. Removed: the
  in-kernel file copy on eviction (records are rewritten as a normal batch) and the mapped data file
  (records are read with ordinary reads).
- 2026-12-01: third check, against the source of kovan's map. A writer there can spin while the table
  is resized, so workers now only look plans up and every write to the index is a job (D9). Made
  explicit in the same pass: both cache bounds are required in the builder; `build` takes the
  directory lock, and start-up fills the index newest first, up to the memory bound; a full sink
  makes the pipeline yield, so the step list of 2.4 matches the `Step` type of 2.8; a handle the host
  keeps moves to the shared record; a trimmed record's native slot is cleared, and a slot keeps its
  mapping alive; copied code is charged to the ledger; a failed write does not lead to repeated
  compiles; a catalog change makes every cached plan a miss. Diagrams redrawn for readability, nine
  now, and shown in this plan as images.
- 2026-12-01: the operator required that queries differing only in argument values share one plan.
  It was the design already (2.2); it is now a decision, spelled out there, and tested (6, 6.1).
- 2026-12-01: the operator required row stores and column stores to be served alike, the `.sgax`
  extension, and compiled queries that can later be shipped and shared between nodes. Column batches
  are now an input form of equal rank (2.3). A segment is one `.sgax` file holding records and code
  (D11); a record carries its bytecode; the key is split into a plan key that means the same
  everywhere and a tag on native code (2.2). What a node uses from another node's file is D12.
  defradb.rs's surfaces were read: one integration point, identity kept out of plans, one engine
  per database (D10, 2.10). An application on defradb.rs was read: its requests have fixed shapes
  with every value a variable, which raised D13. The index footer of a sealed segment is gone; one
  scan from the back reads every segment.
- 2026-12-01: the operator stressed zero-copy everywhere and asked for a plain overview. Added: the
  overview (0.1) with a diagram of a `.sgax` file; the table of every copy with how often it happens
  (2.3). The plan builder now writes the key bytes directly, so a hit copies and allocates nothing
  (D15). Plan bytes and bytecode are still read once at start, for the reasons in D14.
