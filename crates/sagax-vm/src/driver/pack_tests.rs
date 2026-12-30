//! The pack: a call never returns while it holds a view into the host's input, and only a run that
//! wrote one pays to reset it when the run is dropped.

use std::sync::Arc;

use sagax_core::{
    CappedLedger, CollectionId, CollectionSchema, DataType, FieldId, FieldSchema, Ledger,
    MemoryCatalog, MemorySpillStore, NullOrder, ParamValue, ScalarValue, SortDir, SpillStore,
    StandardDialect,
};
use sagax_data::{
    FieldEncoding, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry,
    LayoutSpec, RowEntry, RowPage,
};
use sagax_plan::{BinaryOp, Expr, PlanNode, PlanSpec, SortKeySpec, TypeChecker};
use sagax_simd::SimdTable;

use super::pools::Slot;
use super::scratch::DriverScratch;
use super::{MemoryRowSink, PipelineDriver, ResumeInput, Step};
use crate::PlanLowerer;
use crate::state::{ExecutionKnobs, NativeHooks};

const COLLECTION: CollectionId = CollectionId(7);
const PAGE: usize = 250;

/// Two columns, an Int64 key and a String, over `n` documents whose keys are a permutation of
/// `0..n`.
struct Fixture {
    docs: Vec<Vec<u8>>,
    layout: LayoutSpec,
    cat: MemoryCatalog,
}

fn fixture(n: usize) -> Fixture {
    let field = |fid: u32, data_type| LayoutField {
        field_id: FieldId(fid),
        wire_tag: fid,
        data_type,
        encoding: FieldEncoding::DefraCborScalar,
    };
    let layout = LayoutSpec {
        id: LayoutId::CollectionValue(COLLECTION),
        encoding: LayoutEncoding::DefraDfv1(vec!["a".to_owned(), "b".to_owned()]),
        fields: vec![field(1, DataType::Int64), field(2, DataType::String)],
    };
    let docs = (0..n)
        .map(|i| {
            let k = (i * 7919 % n) as i64;
            let row = vec![
                ScalarValue::Int64(k),
                ScalarValue::String(format!("long-string-value-{k:06}")),
            ];
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, &row, &mut raw).unwrap();
            raw
        })
        .collect();
    let mut cat = MemoryCatalog::new(1);
    let schema_field = |id: u32, name: &str, data_type| FieldSchema {
        id: FieldId(id),
        name: name.to_owned(),
        data_type,
        nullable: false,
    };
    cat.insert_collection(CollectionSchema {
        id: COLLECTION,
        name: "strings".to_owned(),
        fields: vec![
            schema_field(1, "a", DataType::Int64),
            schema_field(2, "b", DataType::String),
        ],
    });
    Fixture { docs, layout, cat }
}

fn scan() -> PlanNode {
    PlanNode::Scan {
        collection: COLLECTION,
        projection: vec![FieldId(1), FieldId(2)],
        reverse: false,
        include_meta: false,
    }
}

/// `Sort(Project(Filter(Scan; a < $0)))`: a filter that keeps few rows packs its survivors.
fn filtered_sort() -> PlanNode {
    PlanNode::Sort {
        input: Box::new(PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(scan()),
                predicates: vec![Expr::Binary {
                    op: BinaryOp::Lt,
                    left: Box::new(Expr::Column(0)),
                    right: Box::new(Expr::Param(0)),
                }],
            }),
            exprs: vec![Expr::Column(1), Expr::Column(0)],
        }),
        keys: vec![SortKeySpec {
            expr: Expr::Column(0),
            dir: SortDir::Asc,
            nulls: NullOrder::NullsLast,
        }],
        prefix_sorted_len: 0,
    }
}

/// What a run left: its scratch back in the workspace, the rows it emitted, and whether it had
/// written a pack when it stopped.
struct Run {
    scratch: Box<DriverScratch<'static>>,
    rows: usize,
    packed: bool,
}

/// Run `root` over the fixture with a work budget of `budget` rows per call, calling `on_yield` at
/// every yield, to its end or, with `stop_at`, until the run asks for the page at that cursor, and
/// give back the scratch of the run with the rows emitted. With `sentinel`, the pack chunk of the
/// first pipeline claims seven rows before the run starts.
fn run_until(
    fx: &Fixture,
    root: PlanNode,
    limit: i64,
    (chunk_cap, budget): (usize, usize),
    (sentinel, stop_at): (bool, Option<u64>),
    mut on_yield: impl FnMut(&PipelineDriver<'_>),
) -> Run {
    let plan = PlanSpec {
        param_types: vec![DataType::Int64],
        root,
    };
    let dialect = Arc::new(StandardDialect::new());
    TypeChecker::check(&plan, &fx.cat, &*dialect).unwrap();
    let prog = Arc::new(PlanLowerer::lower(&plan, &fx.cat, &*dialect).unwrap());
    let mut reg = LayoutRegistry::new();
    reg.register(fx.layout.clone());
    let ledger: Arc<dyn Ledger> = Arc::new(CappedLedger::new(8 * 1024 * 1024));
    let spill: Arc<dyn SpillStore> = Arc::new(MemorySpillStore::new());
    let params = [ParamValue::Int64(limit)];
    let mut driver = PipelineDriver::new(
        prog,
        &params,
        dialect,
        Arc::new(reg),
        None,
        ledger,
        spill,
        SimdTable::scalar(),
        ExecutionKnobs {
            chunk_cap,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        1 << 20,
    )
    .unwrap();
    if sentinel {
        driver.core.scratch.pools.chunk(0, Slot::Pack).row_count = 7;
    }
    let entries: Vec<RowEntry<'_>> = fx
        .docs
        .iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: &[],
            value: raw,
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect();
    let n = entries.len();
    let mut sink = MemoryRowSink::default();
    let mut page: Option<RowPage<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    loop {
        let input = answer.take().or_else(|| page.map(ResumeInput::Page));
        match driver.resume(input, budget, &mut sink).unwrap() {
            Step::NeedPage(req) => {
                if Some(req.cursor) == stop_at {
                    break;
                }
                let at = (req.cursor as usize * PAGE).min(n);
                let end = (at + PAGE).min(n);
                page = (at < end).then(|| RowPage {
                    page_id: req.cursor + 1,
                    entries: &entries[at..end],
                });
                if page.is_none() {
                    answer = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
            }
            Step::Yield => on_yield(&driver),
            Step::Done => break,
            other => panic!("unexpected step: {other:?}"),
        }
    }
    let packed = driver.core.scratch.pack_used;
    Run {
        scratch: driver.into_scratch(),
        rows: sink.rows.len(),
        packed,
    }
}

#[test]
fn a_yield_leaves_no_view_into_the_input_in_the_pack() {
    let fx = fixture(2000);
    let mut yields = 0;
    let Run { rows, .. } = run_until(
        &fx,
        filtered_sort(),
        100,
        (16, 1),
        (false, None),
        |driver| {
            yields += 1;
            assert!(!driver.core.scratch.pack_input_views);
        },
    );
    assert!(yields > 0);
    assert_eq!(rows, 100);
}

/// `Sort(Project([a], Filter(Scan; a < $0)))`: the survivors are fixed values, so the pack holds
/// no view of the input and carries across pages.
fn packing_sort() -> PlanNode {
    let PlanNode::Sort {
        input,
        keys,
        prefix_sorted_len,
    } = filtered_sort()
    else {
        unreachable!("the plan is a sort");
    };
    let PlanNode::Project { input, .. } = *input else {
        unreachable!("the sort is over a project");
    };
    PlanNode::Sort {
        input: Box::new(PlanNode::Project {
            input,
            exprs: vec![Expr::Column(0)],
        }),
        keys,
        prefix_sorted_len,
    }
}

/// A run dropped before its end resets the packs of the pipelines only if it wrote one: the run
/// that never packs leaves the chunk it never wrote as it was, and the run that holds rows in its
/// pack hands the scratch back with the pack empty.
#[test]
fn only_a_run_that_packed_resets_its_pack_when_it_is_dropped() {
    let fx = fixture(600);
    // No filter, so every chunk is dense and goes straight to the sort.
    let plain = PlanNode::Sort {
        input: Box::new(scan()),
        keys: vec![SortKeySpec {
            expr: Expr::Column(0),
            dir: SortDir::Asc,
            nulls: NullOrder::NullsLast,
        }],
        prefix_sorted_len: 0,
    };
    let mut run = run_until(&fx, plain, 0, (64, 256), (true, Some(1)), |_| {});
    assert!(!run.packed);
    let scratch = &mut run.scratch;
    assert_eq!(
        scratch.pools.chunk(0, Slot::Pack).row_count,
        7,
        "a run that wrote no pack reset none"
    );

    // Survivors of the first page are 12 rows in chunks of 64, all packed and still there when
    // the run asks for the second page.
    let mut run = run_until(&fx, packing_sort(), 12, (64, 256), (true, Some(1)), |_| {});
    assert!(run.packed, "the run wrote a pack");
    let scratch = &mut run.scratch;
    assert!(!scratch.pack_used, "the end of the run clears the mark");
    assert_eq!(
        scratch.pools.chunk(0, Slot::Pack).row_count,
        0,
        "a run that packed has its pack reset"
    );
}
