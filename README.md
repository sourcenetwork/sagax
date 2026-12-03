<p align="center">
  <img src="https://raw.githubusercontent.com/sourcenetwork/sagax/master/art/sagax-banner.png" alt="SAGAX: Adaptive Query Compilation Engine" width="100%">
</p>
<div align="center">
  <strong>SAGAX: Adaptive Query Compilation Engine</strong>
<hr>

[![Crates.io](https://img.shields.io/crates/v/sagax.svg)](https://crates.io/crates/sagax)
[![Documentation](https://docs.rs/sagax/badge.svg)](https://docs.rs/sagax)

[![CI](https://github.com/sourcenetwork/sagax/actions/workflows/ci.yml/badge.svg)](https://github.com/sourcenetwork/sagax/actions/workflows/ci.yml)
[![TLA+](https://github.com/sourcenetwork/sagax/actions/workflows/tla.yml/badge.svg)](https://github.com/sourcenetwork/sagax/actions/workflows/tla.yml)
[![Lean](https://github.com/sourcenetwork/sagax/actions/workflows/lean.yml/badge.svg)](https://github.com/sourcenetwork/sagax/actions/workflows/lean.yml)
[![PBT](https://github.com/sourcenetwork/sagax/actions/workflows/pbt.yml/badge.svg)](https://github.com/sourcenetwork/sagax/actions/workflows/pbt.yml)
[![Integration](https://github.com/sourcenetwork/sagax/actions/workflows/integration.yml/badge.svg)](https://github.com/sourcenetwork/sagax/actions/workflows/integration.yml)

</div>

SAGAX compiles query plans once, runs them vector-at-a-time on your own threads, and swaps in Cranelift machine code once a plan gets hot.

- **Library, not a runtime.** You own storage, layouts, transactions, and threads; Sagax brings no async runtime and spawns no threads.
- **Lock-free worker execution.** Each thread keeps its own `Workspace` of reusable scratch buffers and steps `QueryRun::resume` over encoded pages or columnar batches. Concurrent workers coalesce cold misses onto one shared plan record and compile each plan at most once; `Engine::run_job` does all compilation, cache writes, and `.sgax` segment updates in the background.
- **Fused plans and SIMD.** Stacked filters flatten into one stage, identity projections are dropped, and fixed-width predicates run over AVX2, AVX-512, NEON, or `wasm32` `simd128` vectors.
- **Position-independent compiled binaries.** Cranelift emits position-independent (`is_pic=true`), baseline-ISA code with zero relocations and zero traps, calling host helpers through a passed table pointer. Because no address gets baked in, the exact same machine code executes wherever it is mapped across restarts or on peer nodes, carried in `.sgax` segments or `PlanArtifact` packets over a network transport.

## Usage

Run a filtered query against a worker's `Workspace`:

```rust
use std::sync::Arc;
use sagax::{
    BinaryOp, CacheConfig, CollectionId, CollectionSchema, DataType, Expr, FieldEncoding,
    FieldId, FieldSchema, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec,
    MemoryCatalog, MemoryRowSink, ParamValue, PlanNode, SagaxEngine, StandardDialect,
};

let mut catalog = MemoryCatalog::new(1);
catalog.insert_collection(CollectionSchema {
    id: CollectionId(1),
    name: "users".to_owned(),
    fields: vec![FieldSchema {
        id: FieldId(0),
        name: "age".to_owned(),
        data_type: DataType::Int64,
        nullable: true,
    }],
});
let mut layouts = LayoutRegistry::new();
layouts.register(LayoutSpec {
    id: LayoutId::CollectionValue(CollectionId(1)),
    encoding: LayoutEncoding::FixedTuple,
    fields: vec![LayoutField {
        field_id: FieldId(0),
        wire_tag: 1,
        data_type: DataType::Int64,
        encoding: FieldEncoding::VarIntSigned,
    }],
});

let engine = SagaxEngine::builder()
    .catalog(Arc::new(catalog))
    .dialect(Arc::new(StandardDialect::new()))
    .layouts(Arc::new(layouts))
    .cache(CacheConfig::memory().max_memory(1 << 20).build()?)
    .build()?;

let mut ws = engine.workspace();
let plan = PlanNode::Filter {
    input: Box::new(PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0)],
        reverse: false,
        include_meta: false,
    }),
    predicates: vec![Expr::Binary {
        op: BinaryOp::Gt,
        left: Box::new(Expr::Column(0)),
        right: Box::new(Expr::Param(0)),
    }],
};
ws.plan_builder(&[DataType::Int64])?.finish_node(&plan)?;
let plan_bytes = ws.plan_bytes().to_vec();

let mut prepared = engine.prepare(&mut ws, &plan_bytes)?;
while engine.run_job() {}

let mut sink = MemoryRowSink::new();
let mut run = prepared.start_in_workspace(&mut ws, &[ParamValue::Int64(40)])?;
let _step = run.resume(None, 1024, &mut sink)?; // answer Step::NeedPage with RowPage or ColumnBatch
run.recycle_into(&mut ws);
```

For single-document event checks (such as subscriptions or replication filters), call `PreparedPlan::eval_single_doc(&mut ws, &params, &entry)` instead of driving a pipeline.

## Without JIT

Turn off the default `jit` flag with `default-features = false` on embedded targets, `wasm32-unknown-unknown`, or `wasm32-wasip1`: Cranelift and executable mmaps drop out, while the fused interpreter and SIMD kernels stay intact.

## Crates

| Crate | Role | Path |
|---|---|---|
| `sagax` | Facade: `SagaxEngine` / `Engine`, `Workspace`, `PreparedPlan`, `QueryRun`, artifact export/import | [crates/sagax](crates/sagax) |
| `sagax-core` | Core types, catalog/dialect/spill traits, memory ledger | [crates/sagax-core](crates/sagax-core) |
| `sagax-plan` | Canonical binary plan encoding, type checker, reference evaluator | [crates/sagax-plan](crates/sagax-plan) |
| `sagax-data` | Columnar vectors, `DFV\x01` and fixed/tagged decoders, order-preserving sort keys | [crates/sagax-data](crates/sagax-data) |
| `sagax-simd` | Runtime-dispatched x86_64, aarch64, and wasm `simd128` filter/bitmap kernels | [crates/sagax-simd](crates/sagax-simd) |
| `sagax-vm` | Fused lowering, bytecode verifier, resumable pipeline and spill operators | [crates/sagax-vm](crates/sagax-vm) |
| `sagax-jit` | Position-independent baseline Cranelift compiler and executable segment loader | [crates/sagax-jit](crates/sagax-jit) |
| `sagax-cache` | Lock-free `HopscotchMap` plan index, `kovan` epoch reclamation, `.sgax` crash-safe store | [crates/sagax-cache](crates/sagax-cache) |

## Proofs and crash recovery

- **TLA+ (`proofs/tla`)**: six models checked with TLC (valid runs and adversarial fault configs) covering cache insertion, segment unmap safety, driver stepping, spill bounds, single-flight compilation, and worker isolation.
- **Lean 4 (`proofs/lean`)**: eight modules proving DFV1 roundtrips, plan fusion, accumulator laws, sort-key order, torn-write prefix durability, and single-compile bounds with zero `sorry`.
- **Power-loss testing**: a real `LD_PRELOAD` C interposer (`tests/preload/power_cut.c`) kills processes via `_exit(137)` inside `write`, `pwrite`, `fsync`, and `fdatasync` on `.sgax` files across four consecutive crash/restart cycles.

## Build and test

```sh
just gate       # format, clippy -D warnings, docs, workspace tests, wasm32 check
just test       # workspace unit, integration, proptest, and LD_PRELOAD crash tests
just test-unit  # workspace tests without the sagax-tests crate
just test-top   # sagax-tests only (integration, LD_PRELOAD crash tests)
just wasm       # check wasm32-unknown-unknown with JIT turned off
just package    # cargo package every crate
just lean       # build Lean 4 proofs; fails on any sorry, admit, or axiom
just tla        # TLC: 6 models, green configs pass and *_red.cfg configs must violate
just pbt        # extended property-based fuzz suite
```

## References

The full 101-source architecture survey is collected in [docs/papers/query-compilation-2026-12/README.md](docs/papers/query-compilation-2026-12/README.md), with technique verdicts summarized in [JUDGEMENT.md](docs/papers/query-compilation-2026-12/JUDGEMENT.md). Key papers that shaped the engine design:

1. Boncz, Zukowski, and Nes, "[MonetDB/X100: Hyper-Pipelining Query Execution](https://www.cidrdb.org/cidr2005/papers/P19.pdf)," in *Proc. CIDR*, 2005.
2. Karpathiotakis, Alagiannis, and Ailamaki, "[Fast Queries Over Heterogeneous Data Through Engine Customization](https://www.vldb.org/pvldb/vol9/p972-karpathiotakis.pdf)," *Proc. VLDB Endow.*, vol. 9, no. 12, 2016.
3. Menon, Mowry, and Pavlo, "[Relaxed Operator Fusion for In-Memory Databases: Making Compilation, Vectorization, and Prefetching Work Together At Last](https://www.vldb.org/pvldb/vol11/p1-menon.pdf)," *Proc. VLDB Endow.*, vol. 11, no. 1, 2017.
4. Kersten, Leis, Kemper, Neumann, Pavlo, and Boncz, "[Everything You Always Wanted to Know About Compiled and Vectorized Queries But Were Afraid to Ask](https://www.vldb.org/pvldb/vol11/p2209-kersten.pdf)," *Proc. VLDB Endow.*, vol. 11, no. 13, 2018.
5. Kohn, Leis, and Neumann, "[Adaptive Execution of Compiled Queries](https://db.in.tum.de/~leis/papers/adaptiveexecution.pdf)," in *Proc. IEEE ICDE*, pp. 197-208, 2018.
6. Ngom, Menon, Butrovich, Ma, Lim, Mowry, and Pavlo, "[Filter Representation in Vectorized Query Execution](https://www.pdl.cmu.edu/PDL-FTP/Database/ngom-damon2021.pdf)," in *Proc. DaMoN*, 2021.
7. Behm et al., "[Photon: A Fast Query Engine for Lakehouse Systems](https://people.eecs.berkeley.edu/~matei/papers/2022/sigmod_photon.pdf)," in *Proc. ACM SIGMOD*, 2022.
8. Pedreira et al., "[Velox: Meta's Unified Execution Engine](https://www.vldb.org/pvldb/vol15/p3372-pedreira.pdf)," *Proc. VLDB Endow.*, vol. 15, no. 12, 2022.
9. Kuiper and Muehleisen, "[These Rows Are Made for Sorting and That's Just What We'll Do](https://ir.cwi.nl/pub/33316/33316.pdf)," in *Proc. IEEE ICDE*, 2023.
10. Engelke and Schwarz, "[Compile-Time Analysis of Compiler Frameworks for Query Compilation](https://home.cit.tum.de/~engelke/pubs/2403-cgo.pdf)," in *Proc. IEEE/ACM CGO*, pp. 233-244, 2024, doi: 10.1109/CGO57630.2024.10444856.
11. Kuiper, Boncz, and Muehleisen, "[Robust External Hash Aggregation in the Solid State Age](https://ir.cwi.nl/pub/34106/34106.pdf)," in *Proc. IEEE ICDE*, 2024.
12. Birler, Schmidt, Fent, and Neumann, "[Simple, Efficient, and Robust Hash Tables for Join Processing](https://db.in.tum.de/~birler/papers/hashtable.pdf)," in *Proc. DaMoN*, 2024.
13. Qiao and Zhang, "[Data Chunk Compaction in Vectorized Execution](https://yimingqiao.github.io/files/data-chunk-compaction-sigmod25.pdf)," in *Proc. ACM SIGMOD*, 2025, doi: 10.1145/3709676.
14. Govindaraju, Shen, Chinta, Fernando, Pfeil, Polychroniou, and Chainani, "[FastCompose: Eliminating Compilation Cold Starts in Query Execution with Composition](https://www.vldb.org/pvldb/vol19/p3996-govindaraju.pdf)," *Proc. VLDB Endow.*, vol. 19, no. 12, pp. 3996-4008, 2026.

## License

[Apache-2.0](LICENSE)
