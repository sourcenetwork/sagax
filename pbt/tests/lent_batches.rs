// Expected behaviour: spec 1 step 12 (a lent column batch is read in place: fixed-width values,
// validity and string bytes are the host's own, and the output equals `ReferenceEvaluator`'s for
// every chunk cap, chunk start, selection form, stop inside a batch and nullable string column).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    BinaryOp, CappedLedger, CollectionId, ColumnBatch, ColumnBufferRef, DataChunk, DataType,
    ExecutionKnobs, Expr, FieldId, MemorySpillStore, NativeHooks, ParamValue, PipelineDriver,
    PlanLowerer, PlanNode, PlanSpec, ReferenceEvaluator, Result, ResumeInput, RowSink,
    SagaxError, ScalarValue, SimdTable, SinkStatus, StandardDialect, Step,
};
use sagax_pbt::{SampleHost, borrow_params, check_source, gen_filter_plan, gen_rows, sample_catalog};

/// Columns of the sample collection with a nullable `id`, validity buffers of exactly
/// `ceil(len / 8)` bytes (no padding), and `id` bytes shared by every batch cut from it.
struct Cols {
    id_offsets: Vec<i32>,
    id_data: Vec<u8>,
    id_valid: Vec<u8>,
    ages: Vec<i64>,
    age_valid: Vec<u8>,
    scores: Vec<f64>,
    score_valid: Vec<u8>,
    bits: Vec<u8>,
    bits_valid: Vec<u8>,
    len: usize,
}

impl Cols {
    fn from_rows(rows: &[Vec<ScalarValue>]) -> Self {
        let n = rows.len();
        let bytes = n.div_ceil(8);
        let mut c = Self {
            id_offsets: vec![0],
            id_data: Vec::new(),
            id_valid: vec![0; bytes],
            ages: vec![0; n],
            age_valid: vec![0; bytes],
            scores: vec![0.0; n],
            score_valid: vec![0; bytes],
            bits: vec![0; bytes],
            bits_valid: vec![0; bytes],
            len: n,
        };
        for (i, r) in rows.iter().enumerate() {
            let set = |v: &mut Vec<u8>| v[i / 8] |= 1 << (i % 8);
            if let ScalarValue::String(s) = &r[0] {
                c.id_data.extend_from_slice(s.as_bytes());
                set(&mut c.id_valid);
            } else {
                // A null slot may hold bytes the host never cleaned up.
                c.id_data.extend_from_slice(b"stale");
            }
            c.id_offsets.push(c.id_data.len() as i32);
            if let ScalarValue::Int64(v) = r[1] {
                c.ages[i] = v;
                set(&mut c.age_valid);
            }
            if let ScalarValue::Float64(v) = r[2] {
                c.scores[i] = v;
                set(&mut c.score_valid);
            }
            if let ScalarValue::Bool(b) = r[3] {
                set(&mut c.bits_valid);
                if b {
                    set(&mut c.bits);
                }
            }
        }
        c
    }

    fn refs(&self) -> [(FieldId, ColumnBufferRef<'_>); 4] {
        [
            (
                FieldId(0),
                ColumnBufferRef::Utf8 {
                    offsets: &self.id_offsets,
                    data: &self.id_data,
                    validity: &self.id_valid,
                },
            ),
            (
                FieldId(1),
                ColumnBufferRef::Int64 {
                    values: &self.ages,
                    validity: &self.age_valid,
                },
            ),
            (
                FieldId(2),
                ColumnBufferRef::Float64 {
                    values: &self.scores,
                    validity: &self.score_valid,
                },
            ),
            (
                FieldId(3),
                ColumnBufferRef::Bool {
                    bits: &self.bits,
                    validity: &self.bits_valid,
                },
            ),
        ]
    }
}

/// Sink that takes part of a chunk through `emit_chunk` and answers `Full` every few rows.
struct CutSink {
    rows: Vec<Vec<ScalarValue>>,
    take: Option<usize>,
    full_every: Option<usize>,
    since_full: usize,
}

impl RowSink for CutSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> Result<Option<usize>> {
        let Some(take) = self.take else {
            return Ok(None);
        };
        let n = chunk.selection.len().min(take);
        for pos in 0..n {
            let phys = chunk.selection.get(pos) as usize;
            self.rows.push(
                chunk
                    .columns
                    .iter()
                    // SAFETY: the chunk is read inside the call that bound it.
                    .map(|c| unsafe { c.get_scalar(phys) })
                    .collect(),
            );
        }
        Ok(Some(n))
    }

    fn emit_row(&mut self, row: &[ScalarValue]) -> Result<SinkStatus> {
        self.rows.push(row.to_vec());
        self.since_full += 1;
        if self.full_every.is_some_and(|e| self.since_full >= e) {
            self.since_full = 0;
            return Ok(SinkStatus::Full);
        }
        Ok(SinkStatus::Ok)
    }
}

/// Rows with a nullable string `id`, some of them multi-byte text and some past the inline view.
fn gen_batch_rows(g: &mut Source, max: usize) -> Vec<Vec<ScalarValue>> {
    let mut rows = gen_rows(g, max);
    for (i, r) in rows.iter_mut().enumerate() {
        if g.bool_with(0.25) {
            r[0] = ScalarValue::Null;
        } else if g.bool_with(0.2) {
            r[0] = ScalarValue::String(format!("\u{e9}\u{20AC}-{i}-\u{1F600}_tail_of_the_identifier"));
        }
    }
    rows
}

fn gen_plan(g: &mut Source) -> (PlanSpec, Vec<ScalarValue>) {
    if g.bool_with(0.4) {
        return gen_filter_plan(g);
    }
    let ops = [BinaryOp::Eq, BinaryOp::Ne, BinaryOp::Lt, BinaryOp::Ge];
    let op = *g.pick(&ops);
    let scan = PlanNode::Scan {
        collection: CollectionId(1),
        projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
        reverse: false,
        include_meta: false,
    };
    let filter = PlanNode::Filter {
        input: Box::new(scan),
        predicates: vec![Expr::Binary {
            op,
            left: Box::new(Expr::Column(0)),
            right: Box::new(Expr::Param(0)),
        }],
    };
    let root = if g.bool() {
        PlanNode::Project {
            input: Box::new(filter),
            exprs: vec![Expr::Column(1), Expr::Column(0)],
        }
    } else {
        filter
    };
    let pivot = format!("d{}", g.int(0u32..=40));
    (
        PlanSpec {
            param_types: vec![DataType::String],
            root,
        },
        vec![ScalarValue::String(pivot)],
    )
}

const CAPS: [usize; 10] = [1, 3, 7, 8, 9, 63, 64, 65, 100, 1024];

fn drive(
    driver: &mut PipelineDriver<'_>,
    batches: &[ColumnBatch<'_>],
    budget: usize,
    sink: &mut dyn RowSink,
) -> Result<()> {
    let mut current: Option<ColumnBatch<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    for _ in 0..100_000 {
        let input = answer.take().or_else(|| current.map(ResumeInput::Batch));
        match driver.resume(input, budget, sink)? {
            Step::NeedPage(req) => {
                current = batches.get(req.cursor as usize).copied();
                if current.is_none() {
                    answer = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
            }
            Step::Yield => {}
            Step::Done => return Ok(()),
            other => return Err(SagaxError::Protocol(format!("unexpected step {other:?}"))),
        }
    }
    Err(SagaxError::Execution("run did not finish".to_owned()))
}

fn new_driver<'p>(
    prog: &Arc<sagax::BytecodeProgram>,
    params: &'p [ParamValue<'p>],
    host: &SampleHost,
    chunk_cap: usize,
) -> Result<PipelineDriver<'p>> {
    PipelineDriver::new(
        Arc::clone(prog),
        params,
        Arc::new(StandardDialect::new()),
        host.registry(),
        None,
        Arc::new(CappedLedger::new(8 * 1024 * 1024)),
        Arc::new(MemorySpillStore::new()),
        SimdTable::scalar(),
        ExecutionKnobs {
            chunk_cap,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        65536,
    )
}

#[test]
fn prop_lent_batches_equal_the_reference() {
    let cat = sample_catalog(1);
    let dialect = StandardDialect::new();
    check_source(&Config::default().tests(200), |g: &mut Source| {
        let rows = gen_batch_rows(g, 300);
        let host = SampleHost::new(rows.clone());
        let (plan, params) = gen_plan(g);
        let p_refs = borrow_params(&params);
        let expected = ReferenceEvaluator::new(&dialect, &host)
            .eval(&plan, &p_refs, None)
            .map_err(|e| e.to_string())?;
        let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &dialect).map_err(|e| e.to_string())?);

        // Batches cut at random rows, so a chunk starts at every bit offset of the validity.
        let mut owned = Vec::new();
        let mut at = 0;
        while at < rows.len() {
            let end = (at + g.int(1usize..=rows.len())).min(rows.len());
            owned.push(Cols::from_rows(&rows[at..end]));
            at = end;
        }
        let refs: Vec<_> = owned.iter().map(Cols::refs).collect();
        let batches: Vec<ColumnBatch<'_>> = owned
            .iter()
            .zip(&refs)
            .map(|(c, r)| ColumnBatch {
                columns: r,
                len: c.len,
            })
            .collect();
        let cap = if g.bool() { *g.pick(&CAPS) } else { g.int(1usize..=300) };
        let mut d = new_driver(&prog, &p_refs, &host, cap).map_err(|e| e.to_string())?;
        let mut sink = CutSink {
            rows: Vec::new(),
            take: g.bool().then(|| g.int(1usize..=50)),
            full_every: g.bool().then(|| g.int(1usize..=9)),
            since_full: 0,
        };
        let budget = g.int(1usize..=60);
        drive(&mut d, &batches, budget, &mut sink).map_err(|e| e.to_string())?;
        if sink.rows != expected {
            return Err(format!(
                "cap {cap}: {} rows, want {}",
                sink.rows.len(),
                expected.len()
            ));
        }
        Ok(())
    })
    .assert_passed();
}

/// Twelve rows, an all-pass filter on `age` and (or not) a projection, a sink that answers `Full`
/// after every row: the first call stops inside the first chunk.
fn held_plan(project: bool) -> PlanSpec {
    let filter = PlanNode::Filter {
        input: Box::new(PlanNode::Scan {
            collection: CollectionId(1),
            projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
            reverse: false,
            include_meta: false,
        }),
        predicates: vec![Expr::Binary {
            op: BinaryOp::Ge,
            left: Box::new(Expr::Column(1)),
            right: Box::new(Expr::Param(0)),
        }],
    };
    PlanSpec {
        param_types: vec![DataType::Int64],
        root: if project {
            PlanNode::Project {
                input: Box::new(filter),
                exprs: vec![Expr::Column(0), Expr::Column(1)],
            }
        } else {
            filter
        },
    }
}

fn held_rows() -> Vec<Vec<ScalarValue>> {
    (0..12)
        .map(|i| {
            vec![
                ScalarValue::String(format!("a_string_longer_than_the_inline_view_{i}")),
                ScalarValue::Int64(i),
                ScalarValue::Float64(i as f64),
                ScalarValue::Bool(i % 2 == 0),
            ]
        })
        .collect()
}

#[test]
fn a_held_chunk_rebinds_on_the_same_batch_and_refuses_changed_buffers() {
    let params = [ScalarValue::Int64(0)];
    let p_refs = borrow_params(&params);
    for project in [false, true] {
        let rows = held_rows();
        let host = SampleHost::new(rows.clone());
        let plan = held_plan(project);
        let expected = ReferenceEvaluator::new(&StandardDialect::new(), &host)
            .eval(&plan, &p_refs, None)
            .unwrap();
        let prog = Arc::new(
            PlanLowerer::lower(&plan, &sample_catalog(1), &StandardDialect::new()).unwrap(),
        );
        let (a, b) = (Cols::from_rows(&rows), Cols::from_rows(&rows));

        // The same batch passed again after every `Full`: the held chunk is bound again each time.
        let refs = a.refs();
        let batch = ColumnBatch {
            columns: &refs,
            len: a.len,
        };
        let mut d = new_driver(&prog, &p_refs, &host, 4).unwrap();
        let mut sink = sagax::MemoryRowSink::with_yield_every(1);
        assert!(matches!(d.resume(None, 100, &mut sink).unwrap(), Step::NeedPage(_)));
        let mut calls = 0;
        loop {
            match d.resume(Some(ResumeInput::Batch(batch)), 100, &mut sink).unwrap() {
                Step::Yield => calls += 1,
                Step::NeedPage(_) => break,
                other => panic!("{other:?}"),
            }
            assert!(calls < 100);
        }
        assert_eq!(sink.rows, expected);
        assert!(calls >= 11, "{calls}");

        // The same column array, one buffer swapped for another allocation: refused, not read.
        let mut refs = a.refs();
        let mut d = new_driver(&prog, &p_refs, &host, 4).unwrap();
        let mut sink = sagax::MemoryRowSink::with_yield_every(1);
        assert!(matches!(d.resume(None, 100, &mut sink).unwrap(), Step::NeedPage(_)));
        let first = ColumnBatch {
            columns: &refs,
            len: a.len,
        };
        assert!(matches!(
            d.resume(Some(ResumeInput::Batch(first)), 100, &mut sink).unwrap(),
            Step::Yield
        ));
        refs[1] = b.refs()[1];
        let again = ColumnBatch {
            columns: &refs,
            len: a.len,
        };
        match d.resume(Some(ResumeInput::Batch(again)), 100, &mut sink) {
            Err(SagaxError::Protocol(_)) => {}
            other => panic!("project {project}: want a protocol error, got {other:?}"),
        }
    }
}
