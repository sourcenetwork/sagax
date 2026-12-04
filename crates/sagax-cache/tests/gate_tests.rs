//! The selection carrier: which stages of a plan get native code under which gate, that a plan
//! with none never asks for a compile, and that a record counts its selected plan in its memory.

use std::sync::Arc;

use sagax_cache::{
    CacheConfig, Gate, NativeEntry, PlanRecord, QueryCache, RecordPins, measured_entries,
    select_native,
};
use sagax_core::{
    BYTECODE_VERSION, CappedLedger, CollectionId, CollectionSchema, DataType, Dialect, FieldId,
    FieldSchema, MemoryCatalog, NoopNotifier, SimdTier, StandardDialect,
};
use sagax_data::native::{FramingKind, InputForm, KernelClass};
use sagax_data::{
    FieldEncoding, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec,
    TaggedPartHeader,
};
use sagax_jit::LoadMode;
use sagax_plan::{BinaryOp, Expr, PlanKey, PlanNode, PlanSpec, encode_plan};
use sagax_vm::{BytecodeProgram, PlanLowerer};

const TIERS: [SimdTier; 6] = [
    SimdTier::Scalar,
    SimdTier::Sse2,
    SimdTier::Avx2,
    SimdTier::Avx512,
    SimdTier::Neon,
    SimdTier::Simd128,
];

fn dialect() -> Arc<dyn Dialect> {
    Arc::new(StandardDialect::new())
}

/// A catalog of one collection with a column of each type in `types`, and the plan of `terms`
/// predicates `col 0 <op> $0` over it, lowered.
fn lowered(types: &[DataType], op: BinaryOp, terms: usize) -> (PlanSpec, Arc<BytecodeProgram>) {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "t".to_owned(),
        fields: types
            .iter()
            .enumerate()
            .map(|(i, t)| FieldSchema {
                id: FieldId(i as u32),
                name: format!("f{i}"),
                data_type: t.clone(),
                nullable: false,
            })
            .collect(),
    });
    let plan = PlanSpec {
        param_types: vec![types[0].clone()],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: (0..types.len() as u32).map(FieldId).collect(),
                reverse: false,
                include_meta: false,
            }),
            predicates: (0..terms)
                .map(|_| Expr::Binary {
                    op,
                    left: Box::new(Expr::Column(0)),
                    right: Box::new(Expr::Param(0)),
                })
                .collect(),
        },
    };
    let prog = PlanLowerer::lower(&plan, &cat, &*dialect()).unwrap();
    (plan, Arc::new(prog))
}

fn classes(
    program: &BytecodeProgram,
    layouts: &LayoutRegistry,
    tier: SimdTier,
    force: bool,
) -> Vec<KernelClass> {
    let gate = Gate::for_tier(tier, force);
    select_native(program, layouts, tier, &gate)
        .entries
        .iter()
        .map(|s| s.class)
        .collect()
}

#[test]
fn the_old_ship_rule_selects_the_class_that_is_compiled_today() {
    let layouts = LayoutRegistry::new();
    let ints = [DataType::Int64, DataType::Int64];
    // One Int64 part is faster interpreted on AVX-512 and ships on every other tier.
    let (_, one) = lowered(&ints, BinaryOp::Gt, 1);
    assert!(classes(&one, &layouts, SimdTier::Avx512, false).is_empty());
    assert_eq!(
        classes(&one, &layouts, SimdTier::Avx2, false),
        [KernelClass::MultiFilter]
    );
    assert_eq!(
        classes(&one, &layouts, SimdTier::Avx512, true),
        [KernelClass::MultiFilter]
    );
    // More than four parts ship on AVX-512 too, four do not.
    let (_, four) = lowered(&ints, BinaryOp::Gt, 4);
    assert!(classes(&four, &layouts, SimdTier::Avx512, false).is_empty());
    let (_, five) = lowered(&ints, BinaryOp::Gt, 5);
    assert_eq!(
        classes(&five, &layouts, SimdTier::Avx512, false),
        [KernelClass::MultiFilter]
    );
    // A part over any other column type ships on AVX-512.
    for ty in [DataType::Float64, DataType::Bool, DataType::String] {
        let op = if ty == DataType::Bool {
            BinaryOp::Eq
        } else {
            BinaryOp::Gt
        };
        let (_, prog) = lowered(&[ty.clone(), DataType::Int64], op, 1);
        assert_eq!(
            classes(&prog, &layouts, SimdTier::Avx512, false),
            [KernelClass::MultiFilter],
            "{ty:?}"
        );
    }
}

#[test]
fn a_tagged_all_int64_scan_selects_the_tagged_decode() {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(7),
        name: "t".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(1),
            name: "a".to_owned(),
            data_type: DataType::Int64,
            nullable: true,
        }],
    });
    let mut layouts = LayoutRegistry::new();
    layouts.register(LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(7)),
        encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: vec![],
            has_priority: false,
            has_name: false,
        }),
        fields: vec![LayoutField {
            field_id: FieldId(1),
            wire_tag: 9,
            data_type: DataType::Int64,
            encoding: FieldEncoding::FixedI64Le,
        }],
    });
    let plan = PlanSpec {
        param_types: vec![],
        root: PlanNode::Scan {
            collection: CollectionId(7),
            projection: vec![FieldId(1)],
            reverse: false,
            include_meta: false,
        },
    };
    let program = PlanLowerer::lower(&plan, &cat, &*dialect()).unwrap();
    for tier in TIERS {
        let gate = Gate::for_tier(tier, false);
        let selected = select_native(&program, &layouts, tier, &gate);
        assert_eq!(selected.entries.len(), 1, "{tier:?}");
        let stage = selected.entries[0];
        assert_eq!(stage.class, KernelClass::LayoutDecode);
        assert_eq!(stage.form, InputForm::RowPage(FramingKind::Tagged));
        assert_eq!(stage.min_rows, 1);
    }
    // Without the layout the plan decodes through the host: nothing to compile.
    assert!(classes(&program, &LayoutRegistry::new(), SimdTier::Avx2, false).is_empty());
}

#[test]
fn measure_native_selects_a_walk_stage_with_the_gate_empty() {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(CollectionSchema {
        id: CollectionId(7),
        name: "t".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(1),
            name: "a".to_owned(),
            data_type: DataType::Int64,
            nullable: true,
        }],
    });
    let mut layouts = LayoutRegistry::new();
    layouts.register(LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(7)),
        encoding: LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: vec![],
            has_priority: false,
            has_name: false,
        }),
        fields: vec![LayoutField {
            field_id: FieldId(1),
            wire_tag: 9,
            data_type: DataType::Int64,
            encoding: FieldEncoding::FixedI64Le,
        }],
    });
    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(7),
                projection: vec![FieldId(1)],
                reverse: false,
                include_meta: false,
            }),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Gt,
                left: Box::new(Expr::Column(0)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    };
    let program = PlanLowerer::lower(&plan, &cat, &*dialect()).unwrap();
    let empty = select_native(
        &program,
        &layouts,
        SimdTier::Avx2,
        &Gate::for_tier(SimdTier::Avx2, false),
    );
    assert!(
        empty
            .entries
            .iter()
            .all(|s| s.class != KernelClass::LayoutWalk)
    );

    let table = measured_entries(&[KernelClass::LayoutWalk]);
    let gate = Gate {
        entries: table,
        force_multi_filter: false,
    };
    let plan = select_native(&program, &layouts, SimdTier::Avx2, &gate);
    let walk: Vec<_> = plan
        .entries
        .iter()
        .filter(|s| s.class == KernelClass::LayoutWalk)
        .collect();
    assert_eq!(walk.len(), 1, "{plan:?}");
    assert_eq!(walk[0].form, InputForm::RowPage(FramingKind::Tagged));
    assert_eq!(walk[0].min_rows, 1);
}

#[test]
fn no_table_turns_a_generated_class_on_and_a_test_gate_turns_exactly_its_entries_on() {
    let layouts = LayoutRegistry::new();
    let (_, strings) = lowered(&[DataType::String, DataType::Int64], BinaryOp::Eq, 2);
    let generated = [
        KernelClass::LayoutWalk,
        KernelClass::FilterLoop,
        KernelClass::KeyLoop,
    ];
    for tier in TIERS {
        let got = classes(&strings, &layouts, tier, false);
        assert!(
            got.iter().all(|c| !generated.contains(c)),
            "{tier:?} selected a class that no entry turned on: {got:?}"
        );
    }

    let entry = |on| NativeEntry {
        class: KernelClass::FilterLoop,
        form: InputForm::LentBatch,
        on,
        min_rows: 256,
        cite: "test gate",
    };
    for (on, expect_filter_loop) in [(true, true), (false, false)] {
        let table = [entry(on)];
        let gate = Gate {
            entries: &table,
            force_multi_filter: false,
        };
        let plan = select_native(&strings, &layouts, SimdTier::Avx512, &gate);
        let filter_loop: Vec<_> = plan
            .entries
            .iter()
            .filter(|s| s.class == KernelClass::FilterLoop)
            .collect();
        assert_eq!(filter_loop.len(), usize::from(expect_filter_loop));
        for s in filter_loop {
            assert_eq!(s.min_rows, 256, "the chunk floor comes from the entry");
            assert_eq!(s.form, InputForm::LentBatch);
        }
    }

    // An entry for another input form does not turn the class on for this one.
    let table = [NativeEntry {
        form: InputForm::RowPage(FramingKind::Dfv1),
        ..entry(true)
    }];
    let gate = Gate {
        entries: &table,
        force_multi_filter: false,
    };
    let plan = select_native(&strings, &layouts, SimdTier::Avx512, &gate);
    assert!(
        plan.entries
            .iter()
            .all(|s| s.class != KernelClass::FilterLoop)
    );

    // A fixed-width plan has no variable-length part for the filter loop.
    let (_, ints) = lowered(&[DataType::Int64, DataType::Int64], BinaryOp::Gt, 2);
    let table = [entry(true)];
    let gate = Gate {
        entries: &table,
        force_multi_filter: false,
    };
    let plan = select_native(&ints, &layouts, SimdTier::Avx512, &gate);
    assert!(plan.entries.is_empty());
}

fn record(plan: &PlanSpec, program: &Arc<BytecodeProgram>) -> Arc<PlanRecord> {
    let dialect = dialect();
    let layouts = Arc::new(LayoutRegistry::new());
    let mut plan_bytes = Vec::new();
    encode_plan(plan, &mut plan_bytes).unwrap();
    let mut key_bytes = Vec::new();
    PlanKey::write_into(
        &mut key_bytes,
        1,
        layouts.digest(),
        dialect.digest(),
        &plan_bytes,
    );
    let mut bc = Vec::new();
    program.encode(&mut bc).unwrap();
    debug_assert_eq!(program.version, BYTECODE_VERSION);
    Arc::new(PlanRecord::new(
        PlanKey::from_bytes(&key_bytes),
        plan_bytes.into_boxed_slice(),
        Arc::clone(program),
        bc.len(),
        RecordPins { dialect, layouts },
    ))
}

fn cache(tier: SimdTier) -> QueryCache {
    QueryCache::open(
        CacheConfig::memory()
            .max_memory(1024 * 1024)
            .load_mode(LoadMode::Copied)
            .build()
            .unwrap(),
        Arc::new(CappedLedger::new(1024 * 1024)),
        Arc::new(NoopNotifier),
        None,
    )
    .unwrap()
    .with_native_tier(tier, false)
}

fn drain(cache: &QueryCache) {
    let (dialect, layouts) = (dialect(), Arc::new(LayoutRegistry::new()));
    while cache.run_job(None, 1, &dialect, &layouts) {}
}

#[test]
fn a_plan_with_an_empty_native_plan_never_pushes_a_request() {
    let (plan, program) = lowered(&[DataType::Int64, DataType::Int64], BinaryOp::Gt, 1);
    let cache = cache(SimdTier::Avx512);
    let rec = record(&plan, &program);
    assert!(
        rec.native_plan().is_none(),
        "not selected before the cache has seen it"
    );
    assert!(cache.submit_add(Arc::clone(&rec)));
    drain(&cache);
    assert!(rec.native_plan().is_some_and(|p| p.entries.is_empty()));
    assert!(!cache.request_compile(Arc::clone(&rec)));
    assert!(
        !rec.compile_requested
            .load(std::sync::atomic::Ordering::Acquire)
    );
    assert!(
        !cache.run_job(None, 1, &dialect(), &Arc::new(LayoutRegistry::new())),
        "no request was queued"
    );
    assert_eq!(cache.metrics().dropped_jobs, 0);

    // The same plan on a tier where it ships does ask.
    let cache = self::cache(SimdTier::Avx2);
    let rec = record(&plan, &program);
    assert!(cache.submit_add(Arc::clone(&rec)));
    drain(&cache);
    assert!(rec.has_native_plan());
    assert!(cache.request_compile(rec));
}

#[test]
fn a_record_counts_its_native_plan_in_its_memory() {
    let (plan, program) = lowered(&[DataType::Int64, DataType::Int64], BinaryOp::Gt, 5);
    let cache = cache(SimdTier::Avx512);
    let rec = record(&plan, &program);
    let unselected = rec.memory_bytes();
    assert!(cache.submit_add(Arc::clone(&rec)));
    drain(&cache);
    let selected = rec.native_plan().expect("selected by the add job");
    assert!(selected.heap_bytes() > 0);
    assert_eq!(rec.memory_bytes(), unselected + selected.heap_bytes());
    assert_eq!(
        cache.metrics().memory_bytes,
        rec.memory_bytes() as u64,
        "the cache reserved the bytes the record reports"
    );
}
