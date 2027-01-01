// Expected behaviour: master plan 2.3 & 2.4 (a run stops at a row, a sink `Full` or a lookup step
// inside a page and continues in that page on the next call: the host keeps the page it delivered
// and passes it again until the driver asks for the next one; output equals the reference).

use std::sync::Arc;

use ephyra::{Config, Source};
use sagax::{
    CappedLedger, CollectionId, ColumnBatch, DataChunk, ExecutionKnobs, Expr, FieldId, HostStepId,
    IndexId, MemoryRowSink, MemorySpillStore, NativeHooks, PipelineDriver, PlanLowerer, PlanNode,
    PlanSpec, ReferenceEvaluator, ReferenceHost, Result, ResumeInput, RowEntry, RowPage, RowSink,
    SagaxError, ScalarValue, SimdTable, SinkStatus, SourceId, StandardDialect, Step,
};
use sagax_pbt::{
    OwnedColumns, SampleHost, borrow_params, check_source, gen_filter_plan, gen_rows,
    sample_catalog,
};

/// Reference host whose keyed lookup finds a row by its `id` field.
struct LookupHost(SampleHost);

impl ReferenceHost for LookupHost {
    fn scan_collection(
        &self,
        collection: CollectionId,
        projection: &[FieldId],
        reverse: bool,
        include_meta: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        self.0
            .scan_collection(collection, projection, reverse, include_meta)
    }

    fn scan_index(
        &self,
        collection: CollectionId,
        index: IndexId,
        key_fields: &[FieldId],
        reverse: bool,
        bounds: Option<(&ScalarValue, &ScalarValue)>,
        fetch_docs: bool,
    ) -> Result<Vec<Vec<ScalarValue>>> {
        self.0
            .scan_index(collection, index, key_fields, reverse, bounds, fetch_docs)
    }

    fn lookup_keys(
        &self,
        _collection: CollectionId,
        keys: &[ScalarValue],
        projection: &[FieldId],
    ) -> Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
        Ok(keys
            .iter()
            .filter_map(|k| {
                let ScalarValue::String(want) = k else {
                    return None;
                };
                self.0
                    .rows
                    .iter()
                    .find(|r| matches!(&r[0], ScalarValue::String(id) if id == want))
                    .map(|r| {
                        (
                            k.clone(),
                            projection.iter().map(|f| r[f.0 as usize].clone()).collect(),
                        )
                    })
            })
            .collect())
    }

    fn host_source(&self, source_id: SourceId) -> Result<Vec<Vec<ScalarValue>>> {
        self.0.host_source(source_id)
    }

    fn host_step(
        &self,
        step_id: HostStepId,
        rows: &[Vec<ScalarValue>],
    ) -> Result<Vec<Vec<ScalarValue>>> {
        self.0.host_step(step_id, rows)
    }
}

/// Sink that can accept part of a chunk through `emit_chunk` and answer `Full` every few rows.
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

fn cut_sink(g: &mut Source) -> CutSink {
    CutSink {
        rows: Vec::new(),
        take: g.bool().then(|| g.int(1usize..=50)),
        full_every: g.bool().then(|| g.int(1usize..=12)),
        since_full: 0,
    }
}

const SPECIAL_CAPS: [usize; 7] = [1, 2, 3, 7, 64, 100, 1024];

fn chunk_cap(g: &mut Source) -> usize {
    if g.bool() {
        *g.pick(&SPECIAL_CAPS)
    } else {
        g.int(1usize..=1024)
    }
}

/// Split `0..n` into random consecutive ranges.
fn cut_ranges(g: &mut Source, n: usize) -> Vec<(usize, usize)> {
    let max = g.int(1usize..=(n.max(1)));
    let mut out = Vec::new();
    let mut at = 0;
    while at < n {
        let end = (at + g.int(1usize..=max)).min(n);
        out.push((at, end));
        at = end;
    }
    out
}

fn gen_plan(g: &mut Source) -> (PlanSpec, Vec<ScalarValue>) {
    match g.int(0u8..=3) {
        0 => gen_filter_plan(g),
        1 => (
            PlanSpec {
                param_types: Vec::new(),
                root: PlanNode::Project {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
                        reverse: false,
                        include_meta: false,
                    }),
                    exprs: vec![Expr::Column(0), Expr::Column(1), Expr::Column(3)],
                },
            },
            Vec::new(),
        ),
        2 => (
            // The scan stops at the limit: the bound is met inside a page, so the rest is dropped.
            PlanSpec {
                param_types: vec![sagax::DataType::Int64, sagax::DataType::Int64],
                root: PlanNode::Limit {
                    input: Box::new(PlanNode::Scan {
                        collection: CollectionId(1),
                        projection: vec![FieldId(0), FieldId(1)],
                        reverse: false,
                        include_meta: false,
                    }),
                    limit_param: 0,
                    offset_param: 1,
                },
            },
            vec![
                ScalarValue::Int64(g.int(0i64..=60)),
                ScalarValue::Int64(g.int(0i64..=20)),
            ],
        ),
        _ => {
            let (plan, params) = gen_filter_plan(g);
            let PlanNode::Project { input, .. } = plan.root else {
                unreachable!("the filter plan generator roots at a project");
            };
            let kind = if g.bool() {
                sagax::JoinKind::Inner
            } else {
                sagax::JoinKind::Left
            };
            (
                PlanSpec {
                    param_types: plan.param_types,
                    root: PlanNode::LookupJoin {
                        left: input,
                        right_collection: CollectionId(1),
                        left_key_col: 0,
                        right_projection: vec![FieldId(1)],
                        kind,
                    },
                },
                params,
            )
        }
    }
}

fn driver<'p>(
    prog: &Arc<sagax::BytecodeProgram>,
    params: &'p [sagax::ParamValue<'p>],
    host: &SampleHost,
    cap: usize,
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
            chunk_cap: cap,
            ..ExecutionKnobs::default()
        },
        NativeHooks::default(),
        65536,
    )
}

/// The host loop of the contract: keep the delivered page and pass it again on every call until
/// `NeedPage` or `Done`, except on a call that answers `NeedKeys` or `Host`.
fn drive_pages(
    driver: &mut PipelineDriver<'_>,
    host: &LookupHost,
    pages: &[RowPage<'_>],
    budget: usize,
    sink: &mut dyn RowSink,
) -> Result<()> {
    let mut current: Option<RowPage<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    let mut mask_buf: Vec<u64> = Vec::new();
    let mut pending_mask = false;
    for _ in 0..100_000 {
        let input = if pending_mask {
            pending_mask = false;
            Some(ResumeInput::AccessMask(&mask_buf))
        } else {
            answer.take().or_else(|| current.map(ResumeInput::Page))
        };
        match driver.resume(input, budget, sink)? {
            Step::NeedPage(req) => {
                current = pages.get(req.cursor as usize).copied();
                if current.is_none() {
                    answer = Some(ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    });
                }
            }
            Step::NeedKeys(k) => {
                answer = Some(ResumeInput::Keys(host.lookup_keys(
                    k.collection,
                    &k.keys,
                    &k.projection,
                )?));
            }
            Step::Host(h) => {
                answer = Some(ResumeInput::HostColumns(
                    host.host_step(h.step_id, &h.rows)?,
                ));
            }
            Step::NeedAccessMask(req) => {
                let ids = driver.pending_access_ids();
                debug_assert_eq!(ids.len(), req.row_count);
                mask_buf.clear();
                mask_buf.resize(ids.len().div_ceil(64), 0);
                for (i, &id) in ids.iter().enumerate() {
                    if host.access_allow(id as i64)? {
                        mask_buf[i / 64] |= 1u64 << (i % 64);
                    }
                }
                pending_mask = true;
            }
            Step::Yield => {}
            Step::Done => return Ok(()),
            other => return Err(SagaxError::Protocol(format!("unexpected step {other:?}"))),
        }
    }
    Err(SagaxError::Execution("run did not finish".to_owned()))
}

/// The same loop for column batches.
fn drive_batches(
    driver: &mut PipelineDriver<'_>,
    host: &LookupHost,
    batches: &[ColumnBatch<'_>],
    budget: usize,
    sink: &mut dyn RowSink,
) -> Result<()> {
    let mut current: Option<ColumnBatch<'_>> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    let mut mask_buf: Vec<u64> = Vec::new();
    let mut pending_mask = false;
    for _ in 0..100_000 {
        let input = if pending_mask {
            pending_mask = false;
            Some(ResumeInput::AccessMask(&mask_buf))
        } else {
            answer.take().or_else(|| current.map(ResumeInput::Batch))
        };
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
            Step::NeedKeys(k) => {
                answer = Some(ResumeInput::Keys(host.lookup_keys(
                    k.collection,
                    &k.keys,
                    &k.projection,
                )?));
            }
            Step::Host(h) => {
                answer = Some(ResumeInput::HostColumns(
                    host.host_step(h.step_id, &h.rows)?,
                ));
            }
            Step::NeedAccessMask(req) => {
                let ids = driver.pending_access_ids();
                debug_assert_eq!(ids.len(), req.row_count);
                mask_buf.clear();
                mask_buf.resize(ids.len().div_ceil(64), 0);
                for (i, &id) in ids.iter().enumerate() {
                    if host.access_allow(id as i64)? {
                        mask_buf[i / 64] |= 1u64 << (i % 64);
                    }
                }
                pending_mask = true;
            }
            Step::Yield => {}
            Step::Done => return Ok(()),
            other => return Err(SagaxError::Protocol(format!("unexpected step {other:?}"))),
        }
    }
    Err(SagaxError::Execution("run did not finish".to_owned()))
}

fn entries(host: &SampleHost) -> Vec<RowEntry<'_>> {
    host.encoded
        .iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: i as u64,
        })
        .collect()
}

#[test]
fn prop_row_pages_continue_inside_a_page() {
    let cat = sample_catalog(1);
    let dialect = StandardDialect::new();
    check_source(&Config::default().tests(150), |g: &mut Source| {
        let host = LookupHost(SampleHost::new(gen_rows(g, 160)));
        let (plan, params) = gen_plan(g);
        let p_refs = borrow_params(&params);
        let expected = ReferenceEvaluator::new(&dialect, &host)
            .eval(&plan, &p_refs, None)
            .map_err(|e| e.to_string())?;
        let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &dialect).map_err(|e| e.to_string())?);

        let all = entries(&host.0);
        let pages: Vec<RowPage<'_>> = cut_ranges(g, all.len())
            .into_iter()
            .enumerate()
            .map(|(i, (s, e))| RowPage {
                page_id: i as u64 + 1,
                entries: &all[s..e],
            })
            .collect();
        let mut d = driver(&prog, &p_refs, &host.0, chunk_cap(g)).map_err(|e| e.to_string())?;
        let mut sink = cut_sink(g);
        let budget = g.int(1usize..=40);
        drive_pages(&mut d, &host, &pages, budget, &mut sink).map_err(|e| e.to_string())?;
        if sink.rows != expected {
            return Err(format!(
                "page continuation changed the output: {} rows, want {}",
                sink.rows.len(),
                expected.len()
            ));
        }
        Ok(())
    })
    .assert_passed();
}

/// Host loop that records the rows of work (the most rows any operator took in) of every call.
/// `input_at(i)` is the page or batch the cursor `i` of a `NeedPage` names.
fn drive_counting<'a>(
    driver: &mut PipelineDriver<'_>,
    input_at: &dyn Fn(usize) -> Option<ResumeInput<'a>>,
    budget: usize,
    sink: &mut dyn RowSink,
) -> Result<Vec<u64>> {
    let work = |d: &PipelineDriver<'_>| {
        d.stats()
            .operators
            .iter()
            .map(|o| o.rows_in)
            .max()
            .unwrap_or(0)
    };
    let mut current: Option<usize> = None;
    let mut calls = Vec::new();
    let mut before = 0;
    for _ in 0..100_000 {
        let input = current.and_then(input_at);
        let step = driver.resume(input, budget, sink)?;
        let now = work(driver);
        calls.push(now - before);
        before = now;
        match step {
            Step::NeedPage(req) => {
                let at = req.cursor as usize;
                if input_at(at).is_some() {
                    current = Some(at);
                } else {
                    // No page is left: the empty final input ends the scan.
                    current = None;
                    let step = driver.resume(
                        Some(ResumeInput::DecodedRows {
                            rows: Vec::new(),
                            eof: true,
                        }),
                        budget,
                        sink,
                    )?;
                    if matches!(step, Step::Done) {
                        return Ok(calls);
                    }
                }
            }
            Step::Yield => {}
            Step::Done => return Ok(calls),
            other => return Err(SagaxError::Execution(format!("unexpected step {other:?}"))),
        }
    }
    Err(SagaxError::Execution("run did not finish".to_owned()))
}

/// A filter whose selectivity the generator picks (down to dropping every row), so the rows
/// emitted say little about the rows read.
fn gen_counted_plan(g: &mut Source) -> (PlanSpec, Vec<ScalarValue>) {
    let plan = PlanSpec {
        param_types: vec![sagax::DataType::Int64],
        root: PlanNode::Project {
            input: Box::new(PlanNode::Filter {
                input: Box::new(PlanNode::Scan {
                    collection: CollectionId(1),
                    projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
                    reverse: false,
                    include_meta: false,
                }),
                predicates: vec![Expr::Binary {
                    op: sagax::BinaryOp::Lt,
                    left: Box::new(Expr::Column(1)),
                    right: Box::new(Expr::Param(0)),
                }],
            }),
            exprs: vec![Expr::Column(0), Expr::Column(1)],
        },
    };
    let bound = *g.pick(&[-1_000_000i64, -100, 0, 100, 1_000_000]);
    (plan, vec![ScalarValue::Int64(bound)])
}

#[test]
fn prop_rows_of_work_in_one_call_stay_within_budget_and_one_chunk() {
    let cat = sample_catalog(1);
    let dialect = StandardDialect::new();
    check_source(&Config::default().tests(150), |g: &mut Source| {
        let host = LookupHost(SampleHost::new(gen_rows(g, 160)));
        let (plan, params) = gen_counted_plan(g);
        let p_refs = borrow_params(&params);
        let expected = ReferenceEvaluator::new(&dialect, &host)
            .eval(&plan, &p_refs, None)
            .map_err(|e| e.to_string())?;
        let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &dialect).map_err(|e| e.to_string())?);
        let cap = g.int(1usize..=16);
        let budget = g.int(1usize..=40);

        let all = entries(&host.0);
        let pages: Vec<RowPage<'_>> = cut_ranges(g, all.len())
            .into_iter()
            .enumerate()
            .map(|(i, (s, e))| RowPage {
                page_id: i as u64 + 1,
                entries: &all[s..e],
            })
            .collect();
        let mut d = driver(&prog, &p_refs, &host.0, cap).map_err(|e| e.to_string())?;
        let mut sink = cut_sink(g);
        let calls = drive_counting(
            &mut d,
            &|i| pages.get(i).copied().map(ResumeInput::Page),
            budget,
            &mut sink,
        )
        .map_err(|e| e.to_string())?;
        if sink.rows != expected {
            return Err("row pages under a budget changed the output".to_owned());
        }
        let limit = (budget + cap - 1) as u64;
        if let Some(w) = calls.iter().find(|&&w| w > limit) {
            return Err(format!("a page call read {w} rows, limit {limit}"));
        }

        let cols: Vec<OwnedColumns> = cut_ranges(g, host.0.rows.len())
            .into_iter()
            .map(|(s, e)| OwnedColumns::from_rows(&host.0.rows[s..e]))
            .collect();
        let refs: Vec<_> = cols.iter().map(OwnedColumns::as_refs).collect();
        let batches: Vec<ColumnBatch<'_>> = cols
            .iter()
            .zip(&refs)
            .map(|(c, r)| ColumnBatch {
                columns: r,
                len: c.len,
            })
            .collect();
        let mut d = driver(&prog, &p_refs, &host.0, cap).map_err(|e| e.to_string())?;
        let mut sink = cut_sink(g);
        let calls = drive_counting(
            &mut d,
            &|i| batches.get(i).copied().map(ResumeInput::Batch),
            budget,
            &mut sink,
        )
        .map_err(|e| e.to_string())?;
        if sink.rows != expected {
            return Err("batches under a budget changed the output".to_owned());
        }
        if let Some(w) = calls.iter().find(|&&w| w > limit) {
            return Err(format!("a batch call read {w} rows, limit {limit}"));
        }
        Ok(())
    })
    .assert_passed();
}

#[test]
fn prop_column_batches_continue_inside_a_batch() {
    let cat = sample_catalog(1);
    let dialect = StandardDialect::new();
    check_source(&Config::default().tests(150), |g: &mut Source| {
        let host = LookupHost(SampleHost::new(gen_rows(g, 160)));
        let (plan, params) = gen_plan(g);
        let p_refs = borrow_params(&params);
        let expected = ReferenceEvaluator::new(&dialect, &host)
            .eval(&plan, &p_refs, None)
            .map_err(|e| e.to_string())?;
        let prog = Arc::new(PlanLowerer::lower(&plan, &cat, &dialect).map_err(|e| e.to_string())?);

        let cols: Vec<OwnedColumns> = cut_ranges(g, host.0.rows.len())
            .into_iter()
            .map(|(s, e)| OwnedColumns::from_rows(&host.0.rows[s..e]))
            .collect();
        let refs: Vec<_> = cols.iter().map(OwnedColumns::as_refs).collect();
        let batches: Vec<ColumnBatch<'_>> = cols
            .iter()
            .zip(&refs)
            .map(|(c, r)| ColumnBatch {
                columns: r,
                len: c.len,
            })
            .collect();
        let mut d = driver(&prog, &p_refs, &host.0, chunk_cap(g)).map_err(|e| e.to_string())?;
        let mut sink = cut_sink(g);
        let budget = g.int(1usize..=40);
        drive_batches(&mut d, &host, &batches, budget, &mut sink).map_err(|e| e.to_string())?;
        if sink.rows != expected {
            return Err(format!(
                "batch continuation changed the output: {} rows, want {}",
                sink.rows.len(),
                expected.len()
            ));
        }
        Ok(())
    })
    .assert_passed();
}

/// A scan and project over twelve rows with a sink that answers `Full` after every row, so the
/// first call stops inside the page.
fn stopped_inside_input() -> (SampleHost, PlanSpec) {
    let rows: Vec<Vec<ScalarValue>> = (0..12)
        .map(|i| {
            vec![
                ScalarValue::String(format!("d{i}")),
                ScalarValue::Int64(i),
                ScalarValue::Float64(i as f64),
                ScalarValue::Bool(true),
            ]
        })
        .collect();
    let plan = PlanSpec {
        param_types: Vec::new(),
        root: PlanNode::Project {
            input: Box::new(PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1), FieldId(2), FieldId(3)],
                reverse: false,
                include_meta: false,
            }),
            exprs: vec![Expr::Column(0), Expr::Column(1)],
        },
    };
    (SampleHost::new(rows), plan)
}

fn full_every_row() -> MemoryRowSink {
    MemoryRowSink::with_yield_every(1)
}

fn expect_protocol(res: Result<Step>) {
    match res {
        Err(SagaxError::Protocol(_)) => {}
        other => panic!("want a protocol error, got {other:?}"),
    }
}

#[test]
fn none_inside_a_page_is_a_protocol_error() {
    let (host, plan) = stopped_inside_input();
    let prog = Arc::new(
        PlanLowerer::lower(&plan, &sample_catalog(1), &StandardDialect::new()).expect("lower"),
    );
    let all = entries(&host);
    let page = RowPage {
        page_id: 1,
        entries: &all,
    };
    let mut d = driver(&prog, &[], &host, 4).expect("driver");
    let mut sink = full_every_row();
    assert!(matches!(
        d.resume(None, 100, &mut sink).expect("first"),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        d.resume(Some(ResumeInput::Page(page)), 100, &mut sink)
            .expect("page"),
        Step::Yield
    ));
    expect_protocol(d.resume(None, 100, &mut sink));
    // The error ended the run: the right page now gets the same error, and nothing is emitted.
    expect_protocol(d.resume(Some(ResumeInput::Page(page)), 100, &mut sink));
    assert_eq!(sink.rows.len(), 1, "a failed run emitted more rows");
}

#[test]
fn a_different_page_inside_a_page_is_a_protocol_error() {
    let (host, plan) = stopped_inside_input();
    let prog = Arc::new(
        PlanLowerer::lower(&plan, &sample_catalog(1), &StandardDialect::new()).expect("lower"),
    );
    let all = entries(&host);
    let page = RowPage {
        page_id: 1,
        entries: &all,
    };
    let other = RowPage {
        page_id: 2,
        entries: &all[1..],
    };
    let mut d = driver(&prog, &[], &host, 4).expect("driver");
    let mut sink = full_every_row();
    assert!(matches!(
        d.resume(None, 100, &mut sink).expect("first"),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        d.resume(Some(ResumeInput::Page(page)), 100, &mut sink)
            .expect("page"),
        Step::Yield
    ));
    expect_protocol(d.resume(Some(ResumeInput::Page(other)), 100, &mut sink));
    expect_protocol(d.resume(Some(ResumeInput::Page(page)), 100, &mut sink));
    assert_eq!(sink.rows.len(), 1, "a failed run emitted more rows");
}

#[test]
fn a_different_batch_or_none_inside_a_batch_is_a_protocol_error() {
    let (host, plan) = stopped_inside_input();
    let prog = Arc::new(
        PlanLowerer::lower(&plan, &sample_catalog(1), &StandardDialect::new()).expect("lower"),
    );
    let cols = OwnedColumns::from_rows(&host.rows);
    let refs = cols.as_refs();
    let batch = ColumnBatch {
        columns: &refs,
        len: cols.len,
    };
    let shorter = ColumnBatch {
        columns: &refs,
        len: cols.len - 1,
    };
    for different in [Some(shorter), None] {
        let mut d = driver(&prog, &[], &host, 4).expect("driver");
        let mut sink = full_every_row();
        assert!(matches!(
            d.resume(None, 100, &mut sink).expect("first"),
            Step::NeedPage(_)
        ));
        assert!(matches!(
            d.resume(Some(ResumeInput::Batch(batch)), 100, &mut sink)
                .expect("batch"),
            Step::Yield
        ));
        expect_protocol(d.resume(different.map(ResumeInput::Batch), 100, &mut sink));
        expect_protocol(d.resume(Some(ResumeInput::Batch(batch)), 100, &mut sink));
        assert_eq!(sink.rows.len(), 1, "a failed run emitted more rows");
    }
}

#[test]
fn a_finished_page_passed_again_is_ignored() {
    let (host, plan) = stopped_inside_input();
    let prog = Arc::new(
        PlanLowerer::lower(&plan, &sample_catalog(1), &StandardDialect::new()).expect("lower"),
    );
    let all = entries(&host);
    let page = RowPage {
        page_id: 1,
        entries: &all,
    };
    let mut d = driver(&prog, &[], &host, 64).expect("driver");
    // `Full` on the last row of the page: the page is finished when the call returns.
    let mut sink = MemoryRowSink::with_yield_every(12);
    assert!(matches!(
        d.resume(None, 100, &mut sink).expect("first"),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        d.resume(Some(ResumeInput::Page(page)), 100, &mut sink)
            .expect("page"),
        Step::Yield
    ));
    // A host that passes the finished page again gets the next request, not a second copy.
    assert!(matches!(
        d.resume(Some(ResumeInput::Page(page)), 100, &mut sink)
            .expect("again"),
        Step::NeedPage(_)
    ));
    assert_eq!(sink.rows.len(), 12);
}
