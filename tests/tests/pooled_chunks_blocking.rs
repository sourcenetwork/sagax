//! Pooled chunks through compaction, packing and blocking sinks. Every plan runs over several
//! row pages (and a lent batch of many chunks) and must return exactly what the reference
//! evaluator returns: values, order and NULLs.
mod common;

use std::sync::Arc;

use sagax::ExecutionKnobs;
use sagax::{
    AggSpec, AggregateKind, BinaryOp, CacheConfig, CollectionId, CollectionSchema,
    DEFAULT_CHUNK_CAP, DataType, Engine, Expr, FieldEncoding, FieldId, FieldSchema, JoinKind,
    LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry, LayoutSpec,
    MemoryCatalog, MemoryRowSink, NullOrder, ParamValue, PlanNode, PlanSpec, ReferenceEvaluator,
    ResumeInput, RowEntry, RowPage, RunStats, ScalarValue, SortDir, SortKeySpec, StandardDialect,
    Step, UnnestMode,
};
use sagax_data::ColumnBufferRef;

type Rows = Vec<Vec<ScalarValue>>;

const STRINGS: CollectionId = CollectionId(20);
const LISTS: CollectionId = CollectionId(21);
const RIGHT: CollectionId = CollectionId(22);
const PAIRS: CollectionId = CollectionId(23);
const RIGHT2: CollectionId = CollectionId(24);
const STR_LISTS: CollectionId = CollectionId(25);
const FIELDS: [FieldId; 2] = [FieldId(1), FieldId(2)];
const PAGE: usize = 250;

fn schema(id: CollectionId, name: &str, second: DataType) -> CollectionSchema {
    let field = |fid: u32, n: &str, data_type| FieldSchema {
        id: FieldId(fid),
        name: n.to_owned(),
        data_type,
        nullable: false,
    };
    CollectionSchema {
        id,
        name: name.to_owned(),
        fields: vec![field(1, "a", DataType::Int64), field(2, "b", second)],
    }
}

fn layout(id: CollectionId, second: DataType) -> LayoutSpec {
    let field = |fid: u32, data_type| LayoutField {
        field_id: FieldId(fid),
        wire_tag: fid,
        data_type,
        encoding: FieldEncoding::DefraCborScalar,
    };
    LayoutSpec {
        id: LayoutId::CollectionValue(id),
        encoding: LayoutEncoding::DefraDfv1(vec!["a".to_owned(), "b".to_owned()]),
        fields: vec![field(1, DataType::Int64), field(2, second)],
    }
}

fn engine() -> Engine {
    engine_with(ExecutionKnobs::default())
}

fn engine_with(knobs: ExecutionKnobs) -> Engine {
    engine_with_spill(knobs, None)
}

fn engine_with_spill(knobs: ExecutionKnobs, soft_spill_budget: Option<usize>) -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(schema(STRINGS, "strings", DataType::String));
    catalog.insert_collection(schema(
        LISTS,
        "lists",
        DataType::List(Box::new(DataType::Int64)),
    ));
    catalog.insert_collection(schema(RIGHT, "right", DataType::Int64));
    catalog.insert_collection(schema(PAIRS, "pairs", DataType::Int64));
    catalog.insert_collection(schema(RIGHT2, "right2", DataType::Int64));
    catalog.insert_collection(schema(
        STR_LISTS,
        "str_lists",
        DataType::List(Box::new(DataType::String)),
    ));
    let mut layouts = LayoutRegistry::new();
    layouts.register(layout(STRINGS, DataType::String));
    layouts.register(layout(PAIRS, DataType::Int64));
    let mut builder = Engine::builder()
        .catalog(Arc::new(catalog) as Arc<dyn sagax::Catalog>)
        .dialect(Arc::new(StandardDialect::new()) as Arc<dyn sagax::Dialect>)
        .layouts(Arc::new(layouts))
        .cache(
            CacheConfig::memory()
                .max_memory(4 * 1024 * 1024)
                .load_mode(sagax::LoadMode::InterpreterOnly)
                .build()
                .unwrap(),
        )
        .knobs(knobs);
    if let Some(budget) = soft_spill_budget {
        builder = builder.soft_spill_budget(budget);
    }
    builder.build().unwrap()
}

fn int(v: i64) -> ScalarValue {
    ScalarValue::Int64(v)
}

fn scan(collection: CollectionId) -> PlanNode {
    PlanNode::Scan {
        collection,
        projection: FIELDS.to_vec(),
        reverse: false,
        include_meta: false,
    }
}

fn col(c: u16) -> Expr {
    Expr::Column(c)
}

fn bin(op: BinaryOp, l: Expr, r: Expr) -> Expr {
    Expr::Binary {
        op,
        left: Box::new(l),
        right: Box::new(r),
    }
}

/// `Filter(input; col(c) < Param(0))`.
fn below(input: PlanNode, c: u16) -> PlanNode {
    PlanNode::Filter {
        input: Box::new(input),
        predicates: vec![bin(BinaryOp::Lt, col(c), Expr::Param(0))],
    }
}

fn hash_join(left: PlanNode, right: PlanNode, lk: u16, rk: u16, kind: JoinKind) -> PlanNode {
    PlanNode::HashJoin {
        left: Box::new(left),
        right: Box::new(right),
        left_keys: vec![col(lk)],
        right_keys: vec![col(rk)],
        on_filter: None,
        kind,
    }
}

fn sort(input: PlanNode, keys: &[u16]) -> PlanNode {
    PlanNode::Sort {
        input: Box::new(input),
        keys: keys
            .iter()
            .map(|&c| SortKeySpec {
                expr: col(c),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            })
            .collect(),
        prefix_sorted_len: 0,
    }
}

fn top_k(input: PlanNode, keys: &[u16]) -> PlanNode {
    PlanNode::TopK {
        input: Box::new(input),
        keys: keys
            .iter()
            .map(|&c| SortKeySpec {
                expr: col(c),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            })
            .collect(),
        limit_param: 1,
        offset_param: 2,
    }
}

fn spec(root: PlanNode) -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64; 3],
        root,
    }
}

/// How one collection reaches the engine.
enum Feed<'a> {
    /// Encoded row pages of `PAGE` documents.
    Pages(Vec<Vec<u8>>),
    /// Decoded rows in pages of `PAGE`.
    Decoded(&'a Rows),
}

fn encode(collection: CollectionId, second: DataType, rows: &Rows) -> Vec<Vec<u8>> {
    let layout = layout(collection, second);
    rows.iter()
        .map(|r| {
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&layout, r, &mut raw).unwrap();
            raw
        })
        .collect()
}

fn run(spec: &PlanSpec, params: &[ParamValue<'_>], feeds: &[(CollectionId, Feed<'_>)]) -> Rows {
    run_with(spec, params, feeds, 256, false)
}

/// `run` with a work budget of `budget` rows per call and, when `poison` is set, a host that
/// overwrites the bytes of its page as soon as the run asks for the next one: a view the run
/// still held into the released page would read garbage.
fn run_with(
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    feeds: &[(CollectionId, Feed<'_>)],
    budget: usize,
    poison: bool,
) -> Rows {
    run_on(&engine(), spec, params, feeds, budget, poison)
}

fn run_on(
    eng: &Engine,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    feeds: &[(CollectionId, Feed<'_>)],
    budget: usize,
    poison: bool,
) -> Rows {
    run_on_with_stats(eng, spec, params, feeds, budget, poison).0
}

fn run_on_with_stats(
    eng: &Engine,
    spec: &PlanSpec,
    params: &[ParamValue<'_>],
    feeds: &[(CollectionId, Feed<'_>)],
    budget: usize,
    poison: bool,
) -> (Rows, RunStats) {
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(spec);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, params).unwrap();
    let mut sink = MemoryRowSink::default();
    let mut step = run.resume(None, budget, &mut sink).unwrap();
    // The page the host holds: passed again on every call until the next request.
    let mut held: Vec<Vec<u8>> = Vec::new();
    let mut entries: Vec<RowEntry<'_>> = Vec::new();
    let mut page_id: Option<u64> = None;
    loop {
        step = match step {
            Step::NeedPage(req) => {
                let cid = req.collection.expect("collection scan");
                let feed = &feeds.iter().find(|(c, _)| *c == cid).expect("feed").1;
                let at = req.cursor as usize * PAGE;
                page_id = None;
                entries = Vec::new();
                if poison {
                    held.iter_mut().for_each(|raw| raw.fill(0xA5));
                }
                match feed {
                    Feed::Pages(docs) => {
                        let end = (at + PAGE).min(docs.len());
                        held = docs[at.min(end)..end].to_vec();
                        entries = held
                            .iter()
                            .enumerate()
                            .map(|(i, raw)| RowEntry {
                                key: &[],
                                value: raw.as_slice(),
                                doc_id: None,
                                deleted: false,
                                version: (at + i) as u64 + 1,
                            })
                            .collect();
                        page_id = Some(req.cursor + 1);
                        let page = RowPage {
                            page_id: req.cursor + 1,
                            entries: &entries,
                        };
                        run.resume(Some(ResumeInput::Page(page)), budget, &mut sink)
                    }
                    Feed::Decoded(rows) => {
                        let end = (at + PAGE).min(rows.len());
                        let input = ResumeInput::DecodedRows {
                            rows: rows[at.min(end)..end].to_vec(),
                            eof: end == rows.len(),
                        };
                        run.resume(Some(input), budget, &mut sink)
                    }
                }
                .unwrap()
            }
            Step::Yield => run
                .resume(
                    page_id.map(|page_id| {
                        ResumeInput::Page(RowPage {
                            page_id,
                            entries: &entries,
                        })
                    }),
                    budget,
                    &mut sink,
                )
                .unwrap(),
            Step::Done => return (sink.rows, run.stats().clone()),
            other => panic!("unexpected step: {other:?}"),
        };
    }
}

fn reference(spec: &PlanSpec, params: &[ParamValue<'_>], data: &[(CollectionId, &Rows)]) -> Rows {
    let mut host = common::FixtureHost::default();
    for (cid, rows) in data {
        host.col_schemas.insert(*cid, FIELDS.to_vec());
        host.collections.insert(*cid, (*rows).clone());
    }
    ReferenceEvaluator::new(&StandardDialect::new(), &host)
        .eval(spec, params, None)
        .expect("reference eval")
}

fn params(below: i64) -> [ParamValue<'static>; 3] {
    [
        ParamValue::Int64(below),
        ParamValue::Int64(15),
        ParamValue::Int64(3),
    ]
}

/// Keys that are a permutation of `0..n`, so a low threshold keeps rows from every page.
fn spread(i: usize, n: usize) -> i64 {
    ((i * 7919) % n) as i64
}

fn string_rows(n: usize) -> Rows {
    (0..n)
        .map(|i| {
            let k = spread(i, n);
            vec![
                int(k),
                ScalarValue::String(format!("long-string-value-{k:06}")),
            ]
        })
        .collect()
}

#[test]
fn filter_project_sort_over_long_strings() {
    let data = string_rows(2000);
    let docs = encode(STRINGS, DataType::String, &data);
    let filtered = below(scan(STRINGS), 0);
    let projected = PlanNode::Project {
        input: Box::new(filtered),
        exprs: vec![col(1), col(0)],
    };
    for root in [sort(projected.clone(), &[0]), top_k(projected, &[0])] {
        let spec = spec(root);
        let p = params(100);
        let expected = reference(&spec, &p, &[(STRINGS, &data)]);
        assert_eq!(
            expected.len(),
            if matches!(spec.root, PlanNode::Sort { .. }) {
                100
            } else {
                15
            }
        );
        assert_eq!(
            run(&spec, &p, &[(STRINGS, Feed::Pages(docs.clone()))]),
            expected
        );
    }
}

fn list_rows(n: usize) -> Rows {
    (0..n)
        .map(|i| {
            let k = spread(i, n);
            let items = (0..4).map(|j| int(k * 4 + j)).collect();
            vec![int(k), ScalarValue::List(items)]
        })
        .collect()
}

#[test]
fn unnest_then_sparse_filter_then_blocking_sink() {
    let data = list_rows(2000);
    let unnested = PlanNode::Unnest {
        input: Box::new(scan(LISTS)),
        col_idx: 1,
        mode: UnnestMode::List,
    };
    let sparse = below(unnested, 1);
    for root in [sort(sparse.clone(), &[1]), top_k(sparse, &[1])] {
        let spec = spec(root);
        let p = params(200);
        let expected = reference(&spec, &p, &[(LISTS, &data)]);
        assert!(!expected.is_empty());
        assert_eq!(run(&spec, &p, &[(LISTS, Feed::Decoded(&data))]), expected);
    }
}

#[test]
fn hash_join_probe_then_sparse_filter_then_blocking_sink() {
    let left: Rows = (0..2000)
        .map(|i| vec![int(spread(i, 2000)), int(i as i64)])
        .collect();
    let right: Rows = (0..50).map(|j| vec![int(j * 40), int(j)]).collect();
    let join = PlanNode::HashJoin {
        left: Box::new(scan(PAIRS)),
        right: Box::new(scan(RIGHT)),
        left_keys: vec![col(0)],
        right_keys: vec![col(0)],
        on_filter: None,
        kind: JoinKind::Inner,
    };
    // The probe's dense output is filtered to 5 of 50 matches, so the sink sees sparse chunks.
    let sparse = below(join, 3);
    for root in [sort(sparse.clone(), &[0]), top_k(sparse, &[0])] {
        let spec = spec(root);
        let p = params(5);
        let expected = reference(&spec, &p, &[(PAIRS, &left), (RIGHT, &right)]);
        // The top-k skips 3 of the 5 survivors.
        assert_eq!(
            expected.len(),
            if matches!(spec.root, PlanNode::Sort { .. }) {
                5
            } else {
                2
            }
        );
        let feeds = [
            (PAIRS, Feed::Decoded(&left)),
            (RIGHT, Feed::Decoded(&right)),
        ];
        assert_eq!(run(&spec, &p, &feeds), expected);
    }
}

fn pair_rows(n: usize) -> Rows {
    (0..n as i64)
        .map(|i| vec![int(i - 7), int(i % 13 + 1)])
        .collect()
}

/// A Project forwarding column 0 that other expressions of the same Project also read.
fn forwarding_project() -> PlanSpec {
    spec(PlanNode::Project {
        input: Box::new(scan(PAIRS)),
        exprs: vec![
            col(0),
            bin(BinaryOp::Add, col(0), col(1)),
            col(1),
            bin(BinaryOp::Mul, col(1), col(0)),
        ],
    })
}

#[test]
fn forwarding_project_over_many_row_pages() {
    let data = pair_rows(40 * PAGE);
    let docs = encode(PAIRS, DataType::Int64, &data);
    let spec = forwarding_project();
    let p = params(0);
    let expected = reference(&spec, &p, &[(PAIRS, &data)]);
    assert_eq!(run(&spec, &p, &[(PAIRS, Feed::Pages(docs))]), expected);
}

#[test]
fn forwarding_project_over_a_lent_batch_of_many_chunks() {
    let n = 40 * PAGE;
    let data = pair_rows(n);
    let spec = forwarding_project();
    let p = params(0);
    let expected = reference(&spec, &p, &[(PAIRS, &data)]);
    let a: Vec<i64> = (0..n as i64).map(|i| i - 7).collect();
    let b: Vec<i64> = (0..n as i64).map(|i| i % 13 + 1).collect();
    let cols = [
        (
            FIELDS[0],
            ColumnBufferRef::Int64 {
                values: &a,
                validity: &[],
            },
        ),
        (
            FIELDS[1],
            ColumnBufferRef::Int64 {
                values: &b,
                validity: &[],
            },
        ),
    ];
    let eng = engine();
    let mut ws = eng.workspace();
    let got = common::drive_col_batch_simple(&eng, &mut ws, &spec, &cols, n, &p);
    assert_eq!(got, expected);
}

/// A pack that holds long views into a row page is handed on before the run asks for the next
/// page, so a host that overwrites the released page changes nothing, at any work budget (a
/// budget of 7 yields inside every page, and the held page is passed again each time).
#[test]
fn a_pack_of_long_views_is_handed_on_before_the_page_is_released() {
    let data = string_rows(2000);
    let docs = encode(STRINGS, DataType::String, &data);
    let projected = PlanNode::Project {
        input: Box::new(below(scan(STRINGS), 0)),
        exprs: vec![col(1), col(0)],
    };
    for root in [sort(projected.clone(), &[0]), top_k(projected, &[0])] {
        let spec = spec(root);
        let p = params(100);
        let expected = reference(&spec, &p, &[(STRINGS, &data)]);
        for budget in [256, 7, 1] {
            let feeds = [(STRINGS, Feed::Pages(docs.clone()))];
            assert_eq!(run_with(&spec, &p, &feeds, budget, true), expected);
        }
    }
}

/// Long values computed into a chunk arena (decoded rows are interned there) die with the next
/// chunk, so the pack holding them goes on at once; the result is the reference's.
#[test]
fn a_pack_of_arena_backed_long_views_is_handed_on_with_its_chunk() {
    let data = string_rows(2000);
    let projected = PlanNode::Project {
        input: Box::new(below(scan(STRINGS), 0)),
        exprs: vec![col(1), col(0)],
    };
    for root in [sort(projected.clone(), &[0]), top_k(projected, &[0])] {
        let spec = spec(root);
        let p = params(100);
        let expected = reference(&spec, &p, &[(STRINGS, &data)]);
        let feeds = [(STRINGS, Feed::Decoded(&data))];
        assert_eq!(run_with(&spec, &p, &feeds, 256, true), expected);
    }
}

/// Run `spec` over one lent batch, calling again with the same batch after every yield, at a
/// work budget of `budget` rows per call.
fn run_batch(
    eng: &Engine,
    spec: &PlanSpec,
    cols: &[(FieldId, ColumnBufferRef<'_>)],
    len: usize,
    p: &[ParamValue<'_>],
    budget: usize,
) -> Rows {
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(spec);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, p).unwrap();
    let mut sink = MemoryRowSink::default();
    let mut sent = false;
    let mut current: Option<sagax_data::ColumnBatch<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    loop {
        let input = answer.take().or_else(|| current.map(ResumeInput::Batch));
        match run.resume(input, budget, &mut sink).unwrap() {
            Step::NeedPage(_) if !sent && len > 0 => {
                sent = true;
                current = Some(sagax_data::ColumnBatch { columns: cols, len });
            }
            Step::NeedPage(_) => {
                current = None;
                answer = Some(ResumeInput::DecodedRows {
                    rows: Vec::new(),
                    eof: true,
                });
            }
            Step::Yield => {}
            Step::Done => {
                run.recycle_into(&mut ws);
                return sink.rows;
            }
            other => panic!("unexpected step: {other:?}"),
        }
    }
}

/// A run that yields in the middle of an input while the pack holds long views into it hands
/// the pack on before each call returns: the result is the reference's at every chunk cap and
/// work budget, over row pages and over a lent batch.
#[test]
fn a_pack_is_handed_on_before_a_yield_in_the_middle_of_an_input() {
    let n = 2000;
    let data = string_rows(n);
    let docs = encode(STRINGS, DataType::String, &data);
    let ints: Vec<i64> = data
        .iter()
        .map(|r| match r[0] {
            ScalarValue::Int64(v) => v,
            _ => unreachable!(),
        })
        .collect();
    let mut offsets = vec![0i32];
    let mut bytes = Vec::new();
    for r in &data {
        if let ScalarValue::String(s) = &r[1] {
            bytes.extend_from_slice(s.as_bytes());
        }
        offsets.push(bytes.len() as i32);
    }
    let cols = [
        (
            FIELDS[0],
            ColumnBufferRef::Int64 {
                values: &ints,
                validity: &[],
            },
        ),
        (
            FIELDS[1],
            ColumnBufferRef::Utf8 {
                offsets: &offsets,
                data: &bytes,
                validity: &[],
            },
        ),
    ];
    let projected = PlanNode::Project {
        input: Box::new(below(scan(STRINGS), 0)),
        exprs: vec![col(1), col(0)],
    };
    for root in [sort(projected.clone(), &[0]), top_k(projected, &[0])] {
        let spec = spec(root);
        let p = params(100);
        let expected = reference(&spec, &p, &[(STRINGS, &data)]);
        for chunk_cap in [1, 2, 3, 7, 64] {
            let eng = engine_with(ExecutionKnobs {
                chunk_cap,
                ..ExecutionKnobs::default()
            });
            for budget in [1, 2, 5, 17, 256] {
                let feeds = [(STRINGS, Feed::Pages(docs.clone()))];
                assert_eq!(run_on(&eng, &spec, &p, &feeds, budget, true), expected);
                assert_eq!(run_batch(&eng, &spec, &cols, n, &p, budget), expected);
            }
        }
    }
}

/// A filter that keeps one row in five fills a pack across chunks and pages so that, without the
/// pre-pack cap check, the pack steps over `chunk_cap` (e.g., 6+2=8 at cap 7 with threshold 0.35,
/// 8+2=10 at cap 9, 50+12=62 at cap 60, and 1,000+50=1,050 at cap 1,024). Every chunk handed to
/// the blocking sink must stay at or below the effective chunk cap (clamped to `1..=1,024`),
/// including when a caller requests a `chunk_cap` above 1,024.
#[test]
fn a_pack_never_hands_a_blocking_sink_more_rows_than_the_cap() {
    let data: Rows = (0..7_500).map(|i| vec![int(i % 5), int(i)]).collect();
    let docs = encode(PAIRS, DataType::Int64, &data);
    let agg = |kind, column: Option<u16>| AggSpec {
        kind,
        expr: column.map(col),
        filter: None,
    };
    let filtered = below(scan(PAIRS), 0);
    let grouped = |group_by| PlanNode::Aggregate {
        input: Box::new(filtered.clone()),
        group_by,
        aggs: vec![
            agg(AggregateKind::Count, None),
            agg(AggregateKind::Sum, Some(1)),
        ],
        keep_group_members: false,
    };
    let cases = [
        // At cap 7, 2-row chunks have density 2/7 = 0.286; threshold 0.35 packs them so 6 + 2
        // would step over 7 without the pre-pack guard.
        (7usize, 0.35f64),
        // At cap 9 and default threshold 0.25, 2/9 = 0.222 packs so 8 + 2 would step over 9.
        (9, 0.25),
        // At cap 60 and PAGE = 250, chunks are 60*4 + 10 (12*4 + 2 = 50 survivors); next 12
        // would step over 60 to 62.
        (60, 0.25),
        // At default cap 1,024, 50 survivors/page * 20 pages = 1,000; next 50 would step to 1,050.
        (DEFAULT_CHUNK_CAP, 0.25),
        // A cap above DEFAULT_CHUNK_CAP is clamped to 1,024 so group/join tables never reject it.
        (2048, 0.25),
    ];
    for root in [
        grouped(vec![]),
        grouped(vec![col(0)]),
        sort(filtered.clone(), &[1]),
    ] {
        let spec = spec(root);
        let p = params(1);
        let expected = reference(&spec, &p, &[(PAIRS, &data)]);
        for (chunk_cap, compact_threshold) in cases {
            let knobs = ExecutionKnobs {
                chunk_cap,
                compact_threshold,
                ..ExecutionKnobs::default()
            };
            let eng = engine_with(knobs);
            let feeds = [(PAIRS, Feed::Pages(docs.clone()))];
            let (got, stats) = run_on_with_stats(&eng, &spec, &p, &feeds, 256, true);
            assert_eq!(got, expected, "chunk cap {chunk_cap}");
            let eff_cap = knobs.effective_chunk_cap() as u64;
            assert!(
                stats.max_blocking_chunk_rows > 0 && stats.max_blocking_chunk_rows <= eff_cap,
                "chunk cap {chunk_cap} (effective {eff_cap}): blocking sink got {} rows",
                stats.max_blocking_chunk_rows
            );
        }
    }
}

/// Unmatched build rows drained by `finish_joins` (Right and Full outer joins) flow through a
/// downstream sparse filter into the cross-chunk pack. Every packed row must be flushed before
/// the blocking sink (`Sort` or `Count`) finalizes, and long string views into build pages must
/// be consumed before the join table is released.
#[test]
fn right_and_full_join_end_rows_survive_sparse_filter_before_blocking_sink() {
    let left: Rows = vec![vec![int(-1), int(-1)]];
    let count_agg = |input| PlanNode::Aggregate {
        input: Box::new(input),
        group_by: vec![],
        aggs: vec![AggSpec {
            kind: AggregateKind::Count,
            expr: None,
            filter: None,
        }],
        keep_group_members: false,
    };

    for (build_rows, expected_survivors) in [(100usize, 24usize), (2_000, 480), (5_120, 1_230)] {
        let right: Rows = (0..build_rows as i64)
            .map(|i| vec![int(i), int(i % 25)])
            .collect();
        for kind in [JoinKind::Right, JoinKind::Full] {
            let join = hash_join(scan(PAIRS), scan(RIGHT), 0, 0, kind);
            // Keeps 6 of every 25 build rows (density 0.24 < compact_threshold 0.25).
            let sparse = below(join, 3);
            let p = params(6);
            let feeds = [
                (PAIRS, Feed::Decoded(&left)),
                (RIGHT, Feed::Decoded(&right)),
            ];

            let sort_spec = spec(sort(sparse.clone(), &[2]));
            let expected_sort = reference(&sort_spec, &p, &[(PAIRS, &left), (RIGHT, &right)]);
            assert_eq!(expected_sort.len(), expected_survivors);
            // Large budget (1 << 20) forces multi-batch drain within a single resume call.
            for budget in [1 << 20, 256, 64] {
                let got = run_with(&sort_spec, &p, &feeds, budget, true);
                assert_eq!(
                    got, expected_sort,
                    "{kind:?} Sort build={build_rows} budget={budget}"
                );
            }

            let count_spec = spec(count_agg(sparse));
            let expected_count = reference(&count_spec, &p, &[(PAIRS, &left), (RIGHT, &right)]);
            assert_eq!(expected_count, vec![vec![int(expected_survivors as i64)]]);
            for chunk_cap in [DEFAULT_CHUNK_CAP, 60] {
                let knobs = ExecutionKnobs {
                    chunk_cap,
                    ..ExecutionKnobs::default()
                };
                let eng = engine_with(knobs);
                let (got, stats) = run_on_with_stats(&eng, &count_spec, &p, &feeds, 1 << 20, true);
                assert_eq!(
                    got, expected_count,
                    "{kind:?} Count build={build_rows} cap={chunk_cap}"
                );
                let eff_cap = knobs.effective_chunk_cap() as u64;
                assert!(
                    stats.max_blocking_chunk_rows > 0 && stats.max_blocking_chunk_rows <= eff_cap,
                    "{kind:?} Count build={build_rows} cap={chunk_cap}: blocking sink got {} rows",
                    stats.max_blocking_chunk_rows
                );
            }
        }
    }

    // Long strings (including >256 KiB out-of-line exact buffers) on the build side of Right/Full
    // outer joins, both in-memory and spilled, with an expression-key Sort that allocates while
    // consuming the final join-end chunk.
    let right_strings = string_rows(12_000);
    let right_docs = encode(STRINGS, DataType::String, &right_strings);
    let spilled_eng = engine_with_spill(ExecutionKnobs::default(), Some(512 * 1024));
    for kind in [JoinKind::Right, JoinKind::Full] {
        let join = hash_join(scan(PAIRS), scan(STRINGS), 0, 0, kind);
        let sparse = below(join, 2);
        let p = params(1_200);
        // Expression key (`col(2) + 1`) exercises arena-lending expression eval during Sort feed.
        let expr_sort = PlanNode::Sort {
            input: Box::new(sparse),
            keys: vec![SortKeySpec {
                expr: bin(BinaryOp::Add, col(2), Expr::Param(2)),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            }],
            prefix_sorted_len: 0,
        };
        let sort_spec = spec(expr_sort);
        let expected = reference(&sort_spec, &p, &[(PAIRS, &left), (STRINGS, &right_strings)]);
        assert_eq!(expected.len(), 1_200);
        let feeds = [
            (PAIRS, Feed::Decoded(&left)),
            (STRINGS, Feed::Pages(right_docs.clone())),
        ];
        assert_eq!(run_with(&sort_spec, &p, &feeds, 1 << 20, true), expected);
        let (got_spilled, stats) =
            run_on_with_stats(&spilled_eng, &sort_spec, &p, &feeds, 128, true);
        assert_eq!(got_spilled, expected, "{kind:?} spilled long strings");
        assert!(stats.spill_bytes > 0, "{kind:?} expected spill");
    }

    // >256 KiB out-of-line strings on a spilled Right/Full join with an expression-key Sort.
    let big_right: Rows = (0..12i64)
        .map(|i| {
            let ch = (b'a' + (i as u8 % 26)) as char;
            vec![
                int(i),
                ScalarValue::String(ch.to_string().repeat(300 * 1024)),
            ]
        })
        .collect();
    let big_spilled = engine_with_spill(ExecutionKnobs::default(), Some(1 << 20));
    for kind in [JoinKind::Right, JoinKind::Full] {
        let join = hash_join(scan(PAIRS), scan(STRINGS), 0, 0, kind);
        let expr_sort = PlanNode::Sort {
            input: Box::new(join),
            keys: vec![SortKeySpec {
                expr: bin(BinaryOp::Add, col(2), Expr::Param(2)),
                dir: SortDir::Asc,
                nulls: NullOrder::NullsLast,
            }],
            prefix_sorted_len: 0,
        };
        let sort_spec = spec(expr_sort);
        let p = params(100);
        let expected = reference(&sort_spec, &p, &[(PAIRS, &left), (STRINGS, &big_right)]);
        let feeds = [
            (PAIRS, Feed::Decoded(&left)),
            (STRINGS, Feed::Decoded(&big_right)),
        ];
        let (got, stats) = run_on_with_stats(&big_spilled, &sort_spec, &p, &feeds, 1 << 20, true);
        assert_eq!(got, expected, "{kind:?} spilled >256KiB strings");
        assert!(stats.spill_bytes > 0, "{kind:?} big strings expected spill");
    }
}

/// Chained `Right -> Right` and `Full -> Right` outer joins in one pipeline reset `DrainCursor`
/// between stages and flush packed join-end rows for both stages (small and >1,024 rows,
/// in-memory and spilled).
#[test]
fn chained_right_and_full_joins_keep_all_unmatched_rows() {
    let left: Rows = vec![vec![int(0), int(0)], vec![int(5), int(5)]];
    let spilled_eng = engine_with_spill(ExecutionKnobs::default(), Some(512 * 1024));
    for n in [120usize, 1_500] {
        let right1: Rows = (0..n as i64).map(|i| vec![int(i), int(i % 25)]).collect();
        let right2: Rows = (0..n as i64)
            .map(|i| vec![int(i * 2), int(i % 25)])
            .collect();
        for first_kind in [JoinKind::Right, JoinKind::Full] {
            let j1 = hash_join(scan(PAIRS), scan(RIGHT), 0, 0, first_kind);
            let j2 = hash_join(j1, scan(RIGHT2), 2, 0, JoinKind::Right);
            // Filter on second build side's col(5) = `i % 25 < 6` (sparse density 0.24 < 0.25).
            let sparse = below(j2, 5);
            let sort_spec = spec(sort(sparse, &[4, 2, 0]));
            let p = params(6);
            let expected = reference(
                &sort_spec,
                &p,
                &[(PAIRS, &left), (RIGHT, &right1), (RIGHT2, &right2)],
            );
            assert!(!expected.is_empty());
            let feeds = [
                (PAIRS, Feed::Decoded(&left)),
                (RIGHT, Feed::Decoded(&right1)),
                (RIGHT2, Feed::Decoded(&right2)),
            ];
            assert_eq!(
                run_with(&sort_spec, &p, &feeds, 1 << 20, true),
                expected,
                "chained {first_kind:?}->Right in-memory n={n}"
            );
            assert_eq!(
                run_on(&spilled_eng, &sort_spec, &p, &feeds, 128, true),
                expected,
                "chained {first_kind:?}->Right tight-budget n={n}"
            );
        }
    }
}

/// Long strings nested inside a `List<String>` build column are detected by `has_long_view_from`
/// so the sparse pack does not retain views into an arena reset by the next drain chunk.
#[test]
fn right_and_full_join_list_of_long_strings_survive_sparse_pack() {
    let left: Rows = vec![vec![int(-1), int(-1)]];
    let right: Rows = (0..2_200i64)
        .map(|i| {
            vec![
                int(i),
                ScalarValue::List(vec![
                    ScalarValue::String(format!("list-long-string-alpha-{i:06}")),
                    ScalarValue::String(format!("list-long-string-beta-{i:06}")),
                ]),
            ]
        })
        .collect();
    for kind in [JoinKind::Right, JoinKind::Full] {
        let join = hash_join(scan(PAIRS), scan(STR_LISTS), 0, 0, kind);
        let sparse = below(join, 2);
        let sort_spec = spec(sort(sparse, &[2]));
        let p = params(400);
        let expected = reference(&sort_spec, &p, &[(PAIRS, &left), (STR_LISTS, &right)]);
        assert_eq!(expected.len(), 400);
        let feeds = [
            (PAIRS, Feed::Decoded(&left)),
            (STR_LISTS, Feed::Decoded(&right)),
        ];
        assert_eq!(
            run_with(&sort_spec, &p, &feeds, 1 << 20, true),
            expected,
            "{kind:?} List<String> build column"
        );
    }
}

/// A hash-join build side fed through a sparse filter packs survivors before `HashJoinBuild`.
/// Verify pack sizes just under, at, and just over `chunk_cap` (including stepping over across
/// page boundaries) match the reference evaluator and never exceed `chunk_cap`.
#[test]
fn hash_join_build_side_through_sparse_filter_around_chunk_cap() {
    let make_build = |survivors: usize| -> Rows {
        // Every 5th row passes `col(1) < 1` (density 0.20 < 0.25), yielding exactly `survivors`.
        (0..(survivors * 5) as i64)
            .map(|i| vec![int(i / 5), int(i % 5)])
            .collect()
    };

    for chunk_cap in [60usize, DEFAULT_CHUNK_CAP] {
        let eng = engine_with(ExecutionKnobs {
            chunk_cap,
            ..ExecutionKnobs::default()
        });
        // Just under, at, just over, and well over (multi-flush stepping across cap).
        for survivors in [chunk_cap - 1, chunk_cap, chunk_cap + 1, chunk_cap + 50] {
            let right = make_build(survivors);
            let left: Rows = (0..survivors as i64)
                .step_by(7)
                .map(|k| vec![int(k), int(k * 3)])
                .collect();
            let join = hash_join(scan(PAIRS), below(scan(RIGHT), 1), 0, 0, JoinKind::Inner);
            let plan = spec(sort(join, &[0]));
            let p = params(1);
            let expected = reference(&plan, &p, &[(PAIRS, &left), (RIGHT, &right)]);
            assert_eq!(expected.len(), left.len());
            let feeds = [
                (PAIRS, Feed::Decoded(&left)),
                (RIGHT, Feed::Decoded(&right)),
            ];
            let (got, stats) = run_on_with_stats(&eng, &plan, &p, &feeds, 256, true);
            assert_eq!(
                got, expected,
                "build survivors={survivors} chunk_cap={chunk_cap}"
            );
            assert!(
                stats.max_blocking_chunk_rows > 0
                    && stats.max_blocking_chunk_rows <= chunk_cap as u64,
                "build survivors={survivors} chunk_cap={chunk_cap}: blocking sink got {} rows",
                stats.max_blocking_chunk_rows
            );
        }
    }
}
