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
- One query cache per process. A plan's native code is compiled in one place, and every worker runs
  that same code. No worker keeps a cache of its own, so a query never meets a second compile because
  it landed on another core.
- It embeds in a thread-per-core host with no thread, runtime, lock or blocking call of its own.
  Workers call three functions that touch memory only and never wait. Everything that can block or
  wait is a job the host runs where it chooses.
- The query cache is a local directory under a byte cap set through the builder (512 MiB in the first
  integration). It survives a crash at any point, and old files are evicted.
- Honesty: no speed number exists yet, so "fastest" is a gate, not a promise. Phase 0 measures before
  anything is built. What can be guaranteed is correctness and safe failure: three executors must
  agree on every plan, and every assumption in this plan has a fallback that is already proven (3.1).
- Scale: a pipeline holds one page of input. Operators that must keep rows (sort, group, join build)
  are charged to the host's memory ledger and spill through the host. Nothing scales with table size.

### 0.1 Decisions

Decided by the operator:

| Decision | Choice |
|---|---|
| Code generation | Interpreter on every target, Cranelift on native targets |
| Boundary | sagax owns whole pipelines |
| Input contract | Declared layouts, staged pipeline, columnar fallback (option 3) |
| Repository | `github.com/sourcenetwork/sagax`, default branch `master`, used as a library |
| Concurrency substrate | kovan |
| Threading | Thread-per-core, easily embedded |
| Compiled-query storage | Exactly one query cache per process, shared by every worker; no per-worker cache |
| Plan reuse | Queries that differ only in argument values share one plan, one record and one compiled code |
| Cache | On disk, crash resistant, byte cap configured through the builder, files evicted |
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
| Catalog | Types, fields, indexes, row estimates, a version | Plans are typed against it; its version is in the cache key |
| Layout | A declared description of how stored bytes decode, and key builders for scan bounds | sagax compiles the decode; the description is the single source |
| Dialect | Scalar functions and operators: signatures, null rules, ordering, error values | Semantics are the host's; sagax supplies none of its own |
| Steps | Fulfilment of pipeline requests: pages, keyed lookups, host steps, spill | sagax never does I/O |
| Jobs | A place to run blocking work, and a nudge when work is waiting | sagax owns no thread |
| Ledger | Memory grants | Every byte sagax holds is charged to the host first |

![The shape of sagax: what the host plugs in, the one query cache, the two tiers](diagrams/01-shape.png)

Source: [diagrams/01-shape.mermaid](diagrams/01-shape.mermaid).

### 2.2 Plan and key

- The plan is a typed tree of relational operators over typed expressions.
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
- A type checker rejects an ill-typed plan before anything runs.
- The canonical encoding is a deterministic byte string. Two plans have the same bytes only when they
  are the same plan (proved in Lean, Phase 1).
- A lookup hashes the canonical bytes with rapidhash and confirms a hit by comparing the bytes
  themselves, so a hash collision can never select the wrong code.
- The full cache key adds everything that changes generated code: catalog version, layout digest,
  dialect digest, helper table signature digest, sagax codegen epoch, target triple, CPU feature set
  and page size.
- The catalog version is one value for the whole catalog. Any catalog change (a new collection, a
  schema change, an index added or dropped) therefore makes every cached plan a miss: each is lowered
  and compiled again, and the old records leave with their segments. Results stay correct. Keying a
  plan by only the catalog entries it names is deferred (STATUS.md).

### 2.3 Data: layouts, views, vectors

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
- Scan bounds are built by the host's key builders from the parameters, once per scan.
- A host with no layout description fills vectors itself. That is the columnar fallback.

Where a copy remains, and why:

| Step | Copy | Reason |
|---|---|---|
| Varint or self-describing number into a vector | Transform | The stored form is not the machine form |
| A key the host stores compressed | One copy into the page's key buffer, by the host | regolith rebuilds every key; it cannot lend one |
| A value the host had to build | One copy, by the host's storage engine | regolith: memtable entries, reverse scans, merge results |
| Rows kept across pages (sort, group, join build) | Copy of kept columns, or a pinned page | A pinned regolith value keeps its whole block alive, so pinning is charged by block |
| Output | Written once into the host's sink | The sink is the host's wire or row format |
| Loading compiled code | None when it runs from the cache file, one otherwise | See 2.6 |

### 2.4 Pipelines and the effect protocol

- A plan is cut into pipelines at the operators that must see all their input.
- Each pipeline is a resumable state machine. `resume` runs synchronously over one page and returns
  one step: need a page, need these keys, run this host step, yield, or done.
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

- The state layout of a pipeline is defined by the bytecode, not by the tier. Both tiers are the same
  function over the same state, so a query can switch tier at any step boundary, in either direction.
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

### 2.6 The query cache: one store per process

A process has exactly one query cache. It is the only place a compiled query lives.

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

- One index, in memory: from the cache key to one record. Every worker looks plans up in this same
  index. Only jobs add to it or remove from it (2.7 says why).
- One record per plan: its key bytes, its bytecode, its counters, and a slot for native code that is
  empty until the code is compiled, written and loaded.
- One directory: segment files that hold the native code and the records.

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

- The directory holds segments. A segment is two files. The code file has a fixed size, is fully
  allocated when it is created, and holds only machine code. The data file is an append-only list of
  records and is read with ordinary reads; it is never mapped.
- A record holds: magic, format version, segment id and its own offset, tier, cache key, the
  canonical plan bytes, metadata (parameter slots, guard table), the code range, a digest of the
  record and a digest of its code.
- Segments exist because Linux limits mappings per process (`vm.max_map_count`, 65530 by kernel
  default) and because one file per query wastes most of a page each.
- One process owns a directory, enforced by a lock file. A second process gets an error telling it to
  use its own directory.

Write path, all of it inside a job. One write job runs at a time, kept by an atomic flag: a second
`run_job` call takes other work instead.

1. Take a batch of compiled kernels from the bounded queue.
2. Write their code into the next whole pages of the code file. A page is written once, completely,
   and never again.
3. Append their records to the data file.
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
| The code file is fully allocated at creation | A mapped page with no disk block behind it; a full disk is reported when the segment is created, not while code runs |
| A page is written once, then mapped | A page changing under a core that may already have fetched instructions from it |
| Writeback is waited for before the code is used | The kernel dropping a code page and reading back bytes that never reached the device |
| The mapping comes from a read-only descriptor | The mapping being switched to writable. The local check showed a mapping from a read-write descriptor can be |

Reading back at start:

- `build` takes the directory lock and runs the load-mode probe. It is the one call that touches
  files outside a job, so the host calls it at start, off its workers.
- A job then waits once for each segment's pending writeback and reads the data files, one segment
  per unit of work. A sealed segment has an index footer; an unsealed one is scanned record by record
  and the scan stops at the first record whose digest fails. Everything after it is discarded.
- The index is filled from the records that pass, newest first, until the memory bound is reached.
  A record whose key names another build, target, catalog, layout or dialect than the current one is
  skipped. Bytecode is lowered again from the stored plan bytes, in the job. If two records carry the
  same key (a plan trimmed from memory and compiled again later), the newer one is used. Code is not
  trusted yet.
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
  loaded; the slot of a dropped record is cleared; then the old files are unlinked.
- A slot's value holds a reference on its segment's mapping, and a kernel call holds a guard for its
  whole length (2.7). So a mapping is released only when no slot points into it and no kernel call is
  inside it. The bytes return to the cap when the mapping is released.
- Memory: `max_memory` bounds the in-memory part (keys, plan bytes, bytecode), charged to the ledger.
  The job that adds a record first removes the coldest records until the new one fits. A removed
  record's native slot is cleared, so no record outside the index points into a code file; its code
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
  disk holds.
- What the directory reveals: plan shapes (collection and field identifiers, operators) and native
  code. Literal values are never in it, because they are parameters. A host that encrypts its data at
  rest supplies a key and the stored plan bytes are encrypted with it; code cannot be, because it is
  executed. A host that cannot accept that runs the cache in memory only (D8).
- The directory is the host's choice and sits beside the database directory, never inside it.

### 2.7 kovan underneath

Each line names the kovan call it relies on, read in kovan 0.2.6:

| Need | kovan piece |
|---|---|
| The index from cache key to record | `kovan-map` `HopscotchMap` with the rapidhash fast hasher; `get` on workers, `insert_if_absent` and `remove` in jobs only |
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
// once per process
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
- `prepare` returns a handle to a record. A record carries a flag, set and cleared by jobs, that says
  it is in the index. `start` on a handle whose record is not in the index (a miss whose add job has
  not run, a later duplicate, a record a trim removed) looks the plan up once more, takes the shared
  record if there is one and queues its own again if not. A handle a host keeps for a prepared
  statement or a subscription therefore ends on the shared record and its native code.
- sagax follows semantic versioning on the plug traits. An upgrade changes the codegen epoch, so old
  cached code is never executed by a new build.

### 2.9 Thread-per-core embedding

The rule: a worker thread only ever runs `prepare`, `start` and `resume`, and those touch memory
only and never wait. Everything else is a job the host runs where it chooses.

| Object | How many | Holds |
|---|---|---|
| `Engine` | One per process, `Send + Sync` | The one query cache, and the catalog, layout and dialect snapshots |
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
| Interpreter | ok, against the reference evaluator | ok | ok | Phase 3 |
| Cranelift tier | caveat: native code cannot be verified, only tested | caveat: speedup not measured | ok | Three-way differential, guards, shadow mode, the relocation and trap check |
| Tier switch mid-query | ok, by shared state layout and a TLA+ model | ok | ok | Phase 5 |
| One query cache | ok, by one index, written by jobs only, and an insert that keeps the first record | caveat: a few shared counter writes per query; a new plan can be lowered more than once until its add job has run | not-yet: measured at 1, 4, 16 and 64 workers | Phase 3 gate |
| Crash resistance of the cache | ok, by the recovery rule and fault injection | caveat: recent entries can be lost in a crash | ok | Phase 4 |
| Byte cap | ok, allocated bytes counted | caveat: usable capacity is the cap minus one segment | ok | Phase 4 |
| Running code from the file | caveat: checked locally on Linux x86_64 only | caveat: per platform, off until E2 proves it | ok | E2, copied baseline |
| Zero-copy | caveat: sagax makes three required copies; the host's storage engine adds a key copy and, for some values, one more (2.3) | ok, stated | ok | Count allocations per row in benches |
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
| The layout language can express `DFV` and its values | Format read; not built | Per-row fallback decoder, then the columnar fallback |
| The interpreter beats today's engine | None. E5 measures it | The plan stops before Phase 3 and is revised |
| Native code beats the interpreter for a kernel class | None. Phase 5 measures it | That class ships interpreted |
| The dialect reproduces the host's results exactly | None until Phase 8 | The shape stays on the existing engine until the testo corpus agrees |

## 4. Phases

De-risk first. No phase depends on a later one. Heavy checks (TLC, fuzzing, soaks, Miri, long
property-test budgets) run in CI, not on the operator's machine. Each phase adds its property tests
to `pbt/` (6.1).

- Phase 0 (de-risk). Each experiment records a result; a failed one changes this plan before Phase 1.
  - E0: profile defradb.rs `query_e2e`, `filter` and `document_read`. Shows how per-row time splits
    between decode, awaits and expression evaluation. Decides which pipelines matter first.
  - E1: Cranelift emits a kernel that calls helpers through a context table, and its compile result
    lists no relocation and no trap site, on x86_64 and aarch64.
  - E2: run code from the file as 2.6 describes, on Linux x86_64 (a small local check has passed),
    Linux aarch64 and macOS arm64, and on a `noexec` mount. Records which platforms get that mode.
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
- Phase 2: layout descriptions, the reference decoder, pages, views and vectors.
  Gates: Lean round-trip proof per layout primitive; property tests against a test host decoder,
  with mangled bytes.
- Phase 3: bytecode, verifier, interpreter, effect driver; streaming operators (scan, index scan,
  filter, project, limit, bounded top-k, ungrouped aggregate, keyed lookup join). Also `Engine`,
  `Workspace`, the job queue and the query cache in memory.
  Gates: TLA+ model of the driver and of find-or-add in the cache; differential against the
  reference evaluator; allocation counts; a test host with pinned workers where any file call,
  mapping call or index write from a worker thread fails; throughput per worker at 1, 4, 16 and 64
  workers.
- Phase 4: the cache on disk: segments, records, the write path, recovery, eviction, both bounds,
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

- Input: one page per kernel call. The page size is the host's (defradb.rs today: 256 KiB or 1024
  entries; one entry can overshoot, and regolith allows a value up to 64 MiB).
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
  only), and an iOS build check.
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
- Rejected: host decodes into columns as the only contract. It leaves decoding uncompiled. It stays
  as the fallback for a host with no layout description.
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
