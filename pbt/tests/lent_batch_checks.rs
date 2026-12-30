// A lent column batch is checked before its cursor opens, every call that continues it verifies
// its buffers, and no bind reads outside the lent data whatever the offsets hold (spec 1 step 12,
// invariant L1).

use std::sync::Arc;

use sagax::{
    BinaryOp, CacheConfig, CappedLedger, CheckedBatch, CollectionId, CollectionSchema, ColumnBatch,
    ColumnBufferRef, ColumnData, DataChunk, DataType, Engine, ExecutionKnobs, Expr, FieldId,
    FieldSchema, MemoryCatalog, MemoryRowSink, MemorySpillStore, NativeHooks, NullOrder, PipelineDriver,
    PlanLowerer, PlanNode, PlanSpec, ResumeInput, RowSink, SagaxError, ScalarValue, SimdTable,
    SinkStatus, SortDir, SortKeySpec, StandardDialect, Step,
};
use sagax_pbt::{OwnedColumns, SampleHost, borrow_params, sample_catalog};

fn rows() -> Vec<Vec<ScalarValue>> {
    (0..12)
        .map(|i| {
            let lead = if i == 0 { "\u{e9}" } else { "" };
            vec![
                ScalarValue::String(format!("{lead}a_string_longer_than_the_inline_view_{i}")),
                ScalarValue::Int64(i),
                ScalarValue::Float64(i as f64),
                ScalarValue::Bool(i % 2 == 0),
            ]
        })
        .collect()
}

fn scan() -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
        reverse: false,
        include_meta: false,
    }
}

/// `age >= param` over the scan: the string column is output-only, so the staged path binds it
/// for the selected rows only.
fn filter_plan() -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Filter {
            input: Box::new(scan()),
            predicates: vec![Expr::Binary {
                op: BinaryOp::Ge,
                left: Box::new(Expr::Column(1)),
                right: Box::new(Expr::Param(0)),
            }],
        },
    }
}

fn scan_plan() -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64],
        root: scan(),
    }
}

fn driver<'p>(
    plan: &PlanSpec,
    params: &'p [sagax::ParamValue<'p>],
    host: &SampleHost,
    cap: usize,
) -> PipelineDriver<'p> {
    let prog = Arc::new(
        PlanLowerer::lower(plan, &sample_catalog(1), &StandardDialect::new()).expect("lower"),
    );
    PipelineDriver::new(
        prog,
        params,
        Arc::new(StandardDialect::new()),
        host.registry(),
        None,
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        ExecutionKnobs {
            chunk_cap: cap,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        65536,
    )
    .expect("driver")
}

#[test]
fn an_invalid_batch_fails_the_same_way_each_time_it_is_passed() {
    type Mutation = (&'static str, fn(&mut OwnedColumns));
    let mutations: [Mutation; 6] = [
        ("invalid UTF-8", |c| c.id_data[0] = 0xFF),
        ("offset splits a character", |c| c.id_offsets[1] = 1),
        ("decreasing offsets", |c| {
            c.id_offsets[3] = c.id_offsets[2] - 1
        }),
        ("offset past the data", |c| {
            c.id_offsets[12] = c.id_data.len() as i32 + 100;
        }),
        ("short values buffer", |c| c.ages.truncate(5)),
        ("short bits buffer", |c| c.active_bits.truncate(1)),
    ];
    let params = [ScalarValue::Int64(0)];
    let p_refs = borrow_params(&params);
    let host = SampleHost::new(rows());
    for plan in [filter_plan(), scan_plan()] {
        for (name, mutate) in mutations {
            let mut cols = OwnedColumns::from_rows(&rows());
            mutate(&mut cols);
            let refs = cols.as_refs();
            let batch = ColumnBatch {
                columns: &refs,
                len: cols.len,
            };
            let mut d = driver(&plan, &p_refs, &host, 4);
            let mut sink = MemoryRowSink::new();
            assert!(matches!(
                d.resume(None, 100, &mut sink),
                Ok(Step::NeedPage(_))
            ));
            for attempt in 0..2 {
                let r = d.resume(Some(ResumeInput::Batch(batch)), 100, &mut sink);
                assert!(
                    matches!(r, Err(SagaxError::ColumnBatch(_))),
                    "{name}, attempt {attempt}: {r:?}"
                );
            }
            assert!(sink.rows.is_empty(), "{name}");
        }
    }
}

/// An empty variable length column needs no offsets (Arrow hosts send none for an empty array).
#[test]
fn an_empty_batch_without_offsets_is_accepted() {
    let params = [ScalarValue::Int64(0)];
    let p_refs = borrow_params(&params);
    let host = SampleHost::new(rows());
    let cols = OwnedColumns::from_rows(&[]);
    let mut refs = cols.as_refs();
    refs[0].1 = ColumnBufferRef::Utf8 {
        offsets: &[],
        data: &[],
        validity: &[],
    };
    let batch = ColumnBatch {
        columns: &refs,
        len: 0,
    };
    for plan in [filter_plan(), scan_plan()] {
        let mut d = driver(&plan, &p_refs, &host, 4);
        let mut sink = MemoryRowSink::new();
        assert!(matches!(
            d.resume(None, 100, &mut sink),
            Ok(Step::NeedPage(_))
        ));
        let r = d.resume(Some(ResumeInput::Batch(batch)), 100, &mut sink);
        assert!(matches!(r, Ok(Step::Done)), "{r:?}");
        assert!(sink.rows.is_empty());
    }
}

/// Budget `Yield` with no chunk held, then the host reuses the column array address for other
/// buffers: refused as a different page, never read.
#[test]
fn a_continued_batch_with_other_buffers_is_a_protocol_error_without_a_held_chunk() {
    let params = [ScalarValue::Int64(0)];
    let p_refs = borrow_params(&params);
    let host = SampleHost::new(rows());
    let (a, b) = (
        OwnedColumns::from_rows(&rows()),
        OwnedColumns::from_rows(&rows()),
    );
    for plan in [filter_plan(), scan_plan()] {
        let mut refs = a.as_refs();
        let mut d = driver(&plan, &p_refs, &host, 4);
        let mut sink = MemoryRowSink::new();
        assert!(matches!(
            d.resume(None, 1, &mut sink),
            Ok(Step::NeedPage(_))
        ));
        let first = ColumnBatch {
            columns: &refs,
            len: a.len,
        };
        let step = d.resume(Some(ResumeInput::Batch(first)), 1, &mut sink);
        assert!(matches!(step, Ok(Step::Yield)), "{step:?}");
        assert_eq!(sink.rows.len(), 4);
        refs.clone_from_slice(&b.as_refs());
        let again = ColumnBatch {
            columns: &refs,
            len: a.len,
        };
        let r = d.resume(Some(ResumeInput::Batch(again)), 1, &mut sink);
        assert!(matches!(r, Err(SagaxError::Protocol(_))), "{r:?}");
        assert_eq!(sink.rows.len(), 4);
    }
}

/// Takes every selected row through `emit_chunk` and counts the slots the selection leaves out
/// whose string view is not empty.
#[derive(Default)]
struct SlotSink {
    unselected: usize,
    dirty: usize,
}

impl RowSink for SlotSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len();
        let kept: Vec<usize> = (0..n).map(|p| chunk.selection.get(p) as usize).collect();
        if let ColumnData::String(views) = &chunk.columns[0].data {
            for (r, v) in views.iter().enumerate().take(chunk.row_count) {
                if !kept.contains(&r) {
                    self.unselected += 1;
                    self.dirty += usize::from(v.len() != 0);
                }
            }
        }
        Ok(Some(n))
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        Ok(SinkStatus::Ok)
    }
}

#[test]
fn an_output_only_string_column_has_empty_views_in_unselected_slots() {
    let params = [ScalarValue::Int64(6)];
    let p_refs = borrow_params(&params);
    let host = SampleHost::new(rows());
    let cols = OwnedColumns::from_rows(&rows());
    let refs = cols.as_refs();
    let batch = ColumnBatch {
        columns: &refs,
        len: cols.len,
    };
    let mut d = driver(&filter_plan(), &p_refs, &host, 64);
    let mut sink = SlotSink::default();
    assert!(matches!(
        d.resume(None, 100, &mut sink),
        Ok(Step::NeedPage(_))
    ));
    let r = d.resume(Some(ResumeInput::Batch(batch)), 100, &mut sink);
    assert!(matches!(r, Ok(Step::NeedPage(_))), "{r:?}");
    assert_eq!(sink.unselected, 6);
    assert_eq!(sink.dirty, 0, "unselected slots must be StringView::EMPTY");
}

// Probes of the review: the host's offsets point outside the lent data slice, which is the first
// quarter of one allocation (the rest is `z`).

/// Counts string views whose bytes lie outside `[lo, hi)`, without reading them.
struct BoundsSink {
    lo: usize,
    hi: usize,
    rows: usize,
    outside: usize,
}

impl RowSink for BoundsSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len();
        if let ColumnData::String(views) = &chunk.columns[0].data {
            for pos in 0..n {
                let v = views[chunk.selection.get(pos) as usize];
                if v.len() > 12 {
                    // SAFETY: only the address is taken, the bytes are not read.
                    let p = unsafe { v.as_bytes() }.as_ptr() as usize;
                    self.outside += usize::from(p < self.lo || p + v.len() as usize > self.hi);
                }
            }
        }
        self.rows += n;
        Ok(Some(n))
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        Ok(SinkStatus::Ok)
    }
}

fn engine() -> Engine {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(5),
        name: "Docs".to_owned(),
        fields: vec![FieldSchema {
            id: FieldId(1),
            name: "name".to_owned(),
            data_type: DataType::String,
            nullable: true,
        }],
    });
    Engine::builder()
        .catalog(Arc::new(catalog))
        .dialect(Arc::new(StandardDialect::new()))
        .cache(CacheConfig::memory().max_memory(4 << 20).load_mode(sagax::LoadMode::InterpreterOnly).build().unwrap())
        .build()
        .unwrap()
}

fn docs_plan() -> PlanNode {
    PlanNode::Scan {
        collection: CollectionId(5),
        projection: vec![FieldId(1)],
        reverse: false,
        include_meta: false,
    }
}

/// A batch of `n` 16-byte values in the first quarter of a `z`-filled allocation.
fn quarter(n: usize) -> Vec<u8> {
    let mut big = vec![b'z'; 4 * n * 16];
    big[..n * 16].fill(b'a');
    big
}

#[test]
fn a_batch_that_failed_its_check_is_not_bound_on_the_next_call() {
    let engine = engine();
    let n = 64usize;
    let big = quarter(n);
    let data = &big[..n * 16];
    let bad: Vec<i32> = (0..=n)
        .map(|i| (i * 16 + if i > 32 { 512 } else { 0 }) as i32)
        .collect();
    let mut ws = engine.workspace();
    let pb = ws.plan_builder(&[]).unwrap();
    let _ = pb.finish_node(&docs_plan()).unwrap();
    let prepared = engine.prepare_workspace(&mut ws).unwrap();
    let mut run = prepared.start_in_workspace(&mut ws, &[]).unwrap();
    let lo = data.as_ptr() as usize;
    let mut sink = BoundsSink {
        lo,
        hi: lo + data.len(),
        rows: 0,
        outside: 0,
    };
    let cols = [(
        FieldId(1),
        ColumnBufferRef::Utf8 {
            offsets: &bad,
            data,
            validity: &[],
        },
    )];
    let batch = ColumnBatch {
        columns: &cols,
        len: n,
    };
    assert!(matches!(
        run.resume(None, 1 << 20, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    for attempt in 0..2 {
        let r = run.resume(Some(ResumeInput::Batch(batch)), 1 << 20, &mut sink);
        assert!(
            matches!(r, Err(SagaxError::ColumnBatch(_))),
            "{attempt}: {r:?}"
        );
    }
    assert_eq!((sink.outside, sink.rows), (0, 0));
}

/// Full after the first row, then takes every row; records whether a row held a byte from
/// outside the lent data.
#[derive(Default)]
struct FirstRowFull {
    rows: usize,
    saw_outside: bool,
}

impl RowSink for FirstRowFull {
    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows += 1;
        if let ScalarValue::String(s) = &row[0] {
            self.saw_outside |= s.contains('z');
        }
        Ok(if self.rows == 1 {
            SinkStatus::Full
        } else {
            SinkStatus::Ok
        })
    }
}

/// A held chunk is rebound from offsets the host changed in place (same addresses and lengths):
/// the identity matches, so the bind clamps, and no byte outside the data is read.
#[test]
fn a_held_chunk_rebound_from_offsets_changed_in_place_stays_inside_the_data() {
    let engine = engine();
    let n = 1024usize;
    let big = quarter(n);
    let data = &big[..n * 16];
    let mut offs: Vec<i32> = (0..=n).map(|i| (i * 16) as i32).collect();
    let mut ws = engine.workspace();
    let pb = ws.plan_builder(&[]).unwrap();
    let _ = pb.finish_node(&docs_plan()).unwrap();
    let prepared = engine.prepare_workspace(&mut ws).unwrap();
    let mut run = prepared.start_in_workspace(&mut ws, &[]).unwrap();
    let mut sink = FirstRowFull::default();
    assert!(matches!(
        run.resume(None, 1 << 20, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    for call in 0..2 {
        let cols = [(
            FieldId(1),
            ColumnBufferRef::Utf8 {
                offsets: &offs,
                data,
                validity: &[],
            },
        )];
        let batch = ColumnBatch {
            columns: &cols,
            len: n,
        };
        let r = run.resume(Some(ResumeInput::Batch(batch)), 1 << 20, &mut sink);
        if call == 0 {
            assert!(matches!(r, Ok(Step::Yield)), "{r:?}");
            for o in &mut offs[2..] {
                *o += (n * 16) as i32;
            }
        }
    }
    assert!(
        !sink.saw_outside,
        "a rebound chunk read outside the lent data"
    );
}

#[test]
fn a_batch_passed_again_with_other_buffers_is_refused_before_it_is_bound() {
    let engine = engine();
    let n = 2048usize;
    let big = quarter(n);
    let data = &big[..n * 16];
    let good: Vec<i32> = (0..=n).map(|i| (i * 16) as i32).collect();
    let bad: Vec<i32> = (0..=n)
        .map(|i| if i <= 1024 { i * 16 } else { n * 16 + (i - 1024) * 16 } as i32)
        .collect();
    let mut ws = engine.workspace();
    let pb = ws.plan_builder(&[]).unwrap();
    let _ = pb.finish_node(&docs_plan()).unwrap();
    let prepared = engine.prepare_workspace(&mut ws).unwrap();
    let mut run = prepared.start_in_workspace(&mut ws, &[]).unwrap();
    let lo = data.as_ptr() as usize;
    let mut sink = BoundsSink {
        lo,
        hi: lo + data.len(),
        rows: 0,
        outside: 0,
    };
    let mut cols = Vec::with_capacity(1);
    cols.push((
        FieldId(1),
        ColumnBufferRef::Utf8 {
            offsets: &good,
            data,
            validity: &[],
        },
    ));
    assert!(matches!(
        run.resume(None, 1, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let first = ColumnBatch {
        columns: &cols,
        len: n,
    };
    let step = run
        .resume(Some(ResumeInput::Batch(first)), 1, &mut sink)
        .unwrap();
    assert!(matches!(step, Step::Yield), "{step:?}");
    assert_eq!(sink.rows, 1024);
    cols.clear();
    cols.push((
        FieldId(1),
        ColumnBufferRef::Utf8 {
            offsets: &bad,
            data,
            validity: &[],
        },
    ));
    let again = ColumnBatch {
        columns: &cols,
        len: n,
    };
    let r = run.resume(Some(ResumeInput::Batch(again)), 1, &mut sink);
    assert!(matches!(r, Err(SagaxError::Protocol(_))), "{r:?}");
    assert_eq!(sink.outside, 0);
}

fn sort_plan() -> PlanSpec {
    PlanSpec {
        param_types: vec![DataType::Int64],
        root: PlanNode::Sort {
            input: Box::new(scan()),
            keys: vec![SortKeySpec {
                expr: Expr::Column(1),
                dir: SortDir::Desc,
                nulls: NullOrder::NullsFirst,
            }],
            prefix_sorted_len: 0,
        },
    }
}

/// Runs `plan` over `batch` with a budget that yields inside it. Returns the rows, the number of
/// yields and the number of batches the driver checked itself.
fn run_batch(
    plan: &PlanSpec,
    cap: usize,
    batch: ColumnBatch<'_>,
    checked: Option<CheckedBatch<'_>>,
) -> (Vec<Vec<ScalarValue>>, usize, u64) {
    let params = [ScalarValue::Int64(3)];
    let p_refs = borrow_params(&params);
    let host = SampleHost::new(rows());
    let mut d = driver(plan, &p_refs, &host, cap);
    let mut sink = MemoryRowSink::new();
    assert!(matches!(
        d.resume(None, 2, &mut sink),
        Ok(Step::NeedPage(_))
    ));
    let (mut yields, mut fed) = (0, false);
    loop {
        let input = if fed {
            Some(ResumeInput::DecodedRows {
                rows: Vec::new(),
                eof: true,
            })
        } else {
            Some(match checked {
                Some(c) => ResumeInput::CheckedBatch(c),
                None => ResumeInput::Batch(batch),
            })
        };
        match d.resume(input, 2, &mut sink).expect("resume") {
            Step::Yield => yields += 1,
            Step::NeedPage(_) => fed = true,
            Step::Done => break,
            other => panic!("unexpected {other:?}"),
        }
    }
    (sink.rows, yields, d.stats().batches_checked)
}

#[test]
fn a_checked_batch_runs_like_a_batch_and_the_driver_makes_no_pass_over_it() {
    let cols = OwnedColumns::from_rows(&rows());
    let refs = cols.as_refs();
    let batch = ColumnBatch {
        columns: &refs,
        len: cols.len,
    };
    let proof = batch.checked().expect("valid batch");
    for (name, plan) in [("filter", filter_plan()), ("sort", sort_plan())] {
        for cap in [1, 3, 64] {
            let (plain, _, plain_checks) = run_batch(&plan, cap, batch, None);
            let (kept, yields, kept_checks) = run_batch(&plan, cap, batch, Some(proof));
            assert!(!plain.is_empty(), "{name} cap {cap}");
            assert_eq!(plain, kept, "{name} cap {cap}");
            assert_eq!((plain_checks, kept_checks), (1, 0), "{name} cap {cap}");
            if name == "filter" && cap < 12 {
                assert!(yields > 0, "{name} cap {cap} never yielded");
            }
        }
    }
}

#[test]
fn a_different_checked_batch_after_a_yield_is_a_protocol_error() {
    let params = [ScalarValue::Int64(0)];
    let p_refs = borrow_params(&params);
    let host = SampleHost::new(rows());
    let (a, b) = (
        OwnedColumns::from_rows(&rows()),
        OwnedColumns::from_rows(&rows()),
    );
    let (a_refs, b_refs) = (a.as_refs(), b.as_refs());
    let first = ColumnBatch {
        columns: &a_refs,
        len: a.len,
    }
    .checked()
    .unwrap();
    let other = ColumnBatch {
        columns: &b_refs,
        len: b.len,
    }
    .checked()
    .unwrap();
    for plan in [filter_plan(), scan_plan()] {
        let mut d = driver(&plan, &p_refs, &host, 4);
        let mut sink = MemoryRowSink::new();
        assert!(matches!(
            d.resume(None, 1, &mut sink),
            Ok(Step::NeedPage(_))
        ));
        let step = d.resume(Some(ResumeInput::CheckedBatch(first)), 1, &mut sink);
        assert!(matches!(step, Ok(Step::Yield)), "{step:?}");
        let r = d.resume(Some(ResumeInput::CheckedBatch(other)), 1, &mut sink);
        assert!(matches!(r, Err(SagaxError::Protocol(_))), "{r:?}");
        let r = d.resume(None, 1, &mut sink);
        assert!(matches!(r, Err(SagaxError::Protocol(_))), "{r:?}");
        let r = d.resume(Some(ResumeInput::CheckedBatch(first)), 1, &mut sink);
        assert!(matches!(r, Err(SagaxError::Protocol(_))), "{r:?}");
    }
}
