//! A stage that makes several rows of one (an Unnest, a LookupJoin) gives the stages after it
//! chunks of at most the chunk cap, however many rows one input chunk turns into, and the plans
//! above it return what the reference evaluator returns: a count and a sum, a sort, the rows
//! themselves and a hash join probe. A chunk cap outside its range is refused when a run starts.
mod common;
mod pooled_support;

use pooled_support::*;
use sagax::{
    AggSpec, AggregateKind, CollectionId, DEFAULT_CHUNK_CAP, DataChunk, ExecutionKnobs, FieldId,
    JoinKind, MemoryRowSink, ParamValue, PlanNode, ReferenceEvaluator, ReferenceHost, ResumeInput,
    RowSink, RunStats, SagaxError, ScalarValue, SinkStatus, StandardDialect, Step, UnnestMode,
};

/// `lists` documents, each with a list of `items` distinct values, and the Unnest of them.
fn unnest(lists: i64, items: i64) -> (Rows, PlanNode) {
    let data: Rows = (0..lists)
        .map(|i| {
            vec![
                int(i),
                ScalarValue::List((0..items).map(|k| int(i * items + k)).collect()),
            ]
        })
        .collect();
    let node = PlanNode::Unnest {
        input: Box::new(scan(LISTS)),
        col_idx: 1,
        mode: UnnestMode::List,
    };
    (data, node)
}

fn count_and_sum(input: PlanNode, sum_col: u16) -> PlanNode {
    PlanNode::Aggregate {
        input: Box::new(input),
        group_by: vec![],
        aggs: vec![
            AggSpec {
                kind: AggregateKind::Count,
                expr: None,
                filter: None,
            },
            AggSpec {
                kind: AggregateKind::Sum,
                expr: Some(col(sum_col)),
                filter: None,
            },
        ],
        keep_group_members: false,
    }
}

/// Every plan over the unnest of `lists` x `items`, with the rows its feeds need: a count and a
/// sum, a sort, the rows to the host, a hash join probe (the unnested rows probe a build side of
/// every seventh value) and a nest join.
fn plans(lists: i64, items: i64) -> (Rows, Rows, Vec<(&'static str, PlanNode, bool)>) {
    let (data, node) = unnest(lists, items);
    let right: Rows = (0..lists * items)
        .step_by(7)
        .map(|k| vec![int(k), int(k * 3)])
        .collect();
    let join = sort(
        PlanNode::HashJoin {
            left: Box::new(node.clone()),
            right: Box::new(scan(RIGHT)),
            left_keys: vec![col(1)],
            right_keys: vec![col(0)],
            on_filter: None,
            kind: JoinKind::Inner,
        },
        &[1],
    );
    let nest = PlanNode::NestJoin {
        parent: Box::new(node.clone()),
        child: Box::new(scan(RIGHT)),
        parent_key: col(1),
        child_key: col(0),
        child_sort: vec![sagax::SortKeySpec {
            expr: col(1),
            dir: sagax::SortDir::Desc,
            nulls: sagax::NullOrder::NullsLast,
        }],
        child_limit_param: None,
        child_offset_param: None,
    };
    let mut plans = vec![
        ("count and sum", count_and_sum(node.clone(), 1), false),
        ("sort", sort(node.clone(), &[1]), false),
        ("rows to the host", node, false),
        ("hash join probe", join, true),
    ];
    // The reference nests by comparing every parent with every child: only over a few thousand
    // rows, which is past the chunk cap all the same.
    if lists * items <= 3_000 {
        plans.push(("nest join", nest, true));
    }
    (data, right, plans)
}

/// Run every plan of `plans(lists, items)` on `eng` with a work budget of `budget` and compare
/// it with the reference.
fn check_unnest(eng: &sagax::Engine, lists: i64, items: i64, budget: usize) {
    let (data, right, plans) = plans(lists, items);
    let p = params(0);
    for (name, root, with_right) in plans {
        let plan = spec(root);
        let mut data_refs: Vec<(CollectionId, &Rows)> = vec![(LISTS, &data)];
        let mut feeds = vec![(LISTS, Feed::Decoded(&data))];
        if with_right {
            data_refs.push((RIGHT, &right));
            feeds.push((RIGHT, Feed::Decoded(&right)));
        }
        let expected = reference(&plan, &p, &data_refs);
        let (got, stats) = run_on_with_stats(eng, &plan, &p, &feeds, budget, false);
        assert_eq!(
            got,
            expected,
            "{lists} lists x {items} items = {} rows, {name}, budget {budget}",
            lists * items
        );
        assert!(
            stats.max_blocking_chunk_rows <= DEFAULT_CHUNK_CAP as u64,
            "{name}: a blocking sink took a chunk of {} rows",
            stats.max_blocking_chunk_rows
        );
    }
}

/// One page of documents whose lists make one chunk of 1,000 to 90,000 rows: past 1,024 (the
/// chunk cap) and past 65,536 (what a selection vector can address). Includes one row that
/// expands to 2,000 rows.
#[test]
fn an_unnest_that_makes_a_wide_chunk_matches_the_reference() {
    let eng = engine();
    for (lists, items) in [
        (250i64, 4i64),
        (250, 10),
        (250, 280),
        (1000, 70),
        (1, 2000),
        (300, 220),
    ] {
        check_unnest(&eng, lists, items, 256);
    }
}

/// The rows a fan-out has not delivered when a budget ends, or a probe parks, are delivered by
/// later calls, in order, at any chunk cap.
#[test]
fn a_fan_out_continues_across_budgets_and_small_chunk_caps() {
    for chunk_cap in [1usize, 7, 300] {
        let eng = engine_with(ExecutionKnobs {
            chunk_cap,
            ..ExecutionKnobs::default()
        });
        for budget in [1usize, 5, 100_000] {
            check_unnest(&eng, 40, 31, budget);
            check_unnest(&eng, 2, 2000, budget);
        }
    }
}

/// A sink that keeps the rows and the widest chunk it was given.
#[derive(Default)]
struct WidthSink {
    widest: usize,
    rows: Rows,
}

impl RowSink for WidthSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> sagax::Result<Option<usize>> {
        let n = chunk.selection.len();
        self.widest = self.widest.max(n);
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

    fn emit_row(&mut self, row: &[ScalarValue]) -> sagax::Result<SinkStatus> {
        self.rows.push(row.to_vec());
        Ok(SinkStatus::Ok)
    }
}

/// The chunks the host receives from a fan-out are no wider than the cap.
#[test]
fn the_host_never_receives_a_chunk_wider_than_the_cap() {
    let (data, node) = unnest(250, 280);
    let plan = spec(node);
    let p = params(0);
    let expected = reference(&plan, &p, &[(LISTS, &data)]);
    for chunk_cap in [DEFAULT_CHUNK_CAP, 300, 7] {
        let eng = engine_with(ExecutionKnobs {
            chunk_cap,
            ..ExecutionKnobs::default()
        });
        let mut sink = WidthSink::default();
        run_into(
            &eng,
            &plan,
            &p,
            &[(LISTS, Feed::Decoded(&data))],
            256,
            false,
            &mut sink,
        );
        assert_eq!(sink.rows, expected, "cap {chunk_cap}");
        assert!(sink.widest > 0, "the sink took chunks");
        assert!(
            sink.widest <= chunk_cap,
            "cap {chunk_cap}: a chunk of {} rows",
            sink.widest
        );
    }
}

/// A build side too big for the budget spills, and a probe of 70,000 unnested rows still gives the
/// reference's rows.
#[test]
fn a_probe_fan_out_over_a_spilled_build_side_matches_the_reference() {
    let (lists, items) = (250i64, 280i64);
    let (data, node) = unnest(lists, items);
    // Build rows with a wide string-free payload: enough of them to pass a 256 KiB budget.
    let right: Rows = (0..lists * items)
        .map(|k| vec![int(k), int(k * 3)])
        .collect();
    let join = sort(
        PlanNode::HashJoin {
            left: Box::new(node),
            right: Box::new(scan(RIGHT)),
            left_keys: vec![col(1)],
            right_keys: vec![col(0)],
            on_filter: None,
            kind: JoinKind::Full,
        },
        &[1],
    );
    let plan = spec(join);
    let p = params(0);
    let expected = reference(&plan, &p, &[(LISTS, &data), (RIGHT, &right)]);
    let eng = engine_with_spill(ExecutionKnobs::default(), Some(256 * 1024));
    let (got, stats) = run_on_with_stats(
        &eng,
        &plan,
        &p,
        &[
            (LISTS, Feed::Decoded(&data)),
            (RIGHT, Feed::Decoded(&right)),
        ],
        256,
        false,
    );
    assert!(stats.spill_bytes > 0, "the build side spilled");
    assert_eq!(got, expected);
}

/// A host whose keyed lookup answers every key `fan` times: the rows of the right collection
/// `(n * 1000 + j, j)`, none for a key whose number is a multiple of five.
struct FanHost {
    left: Rows,
    fan: i64,
}

impl ReferenceHost for FanHost {
    fn scan_collection(
        &self,
        _collection: CollectionId,
        projection: &[FieldId],
        _reverse: bool,
        _include_meta: bool,
    ) -> sagax::Result<Rows> {
        Ok(self
            .left
            .iter()
            .map(|r| {
                projection
                    .iter()
                    .map(|f| r[f.0 as usize - 1].clone())
                    .collect()
            })
            .collect())
    }

    fn scan_index(
        &self,
        _collection: CollectionId,
        _index: sagax::IndexId,
        _key_fields: &[FieldId],
        _reverse: bool,
        _bounds: Option<(&ScalarValue, &ScalarValue)>,
        _fetch_docs: bool,
    ) -> sagax::Result<Rows> {
        Ok(Vec::new())
    }

    fn lookup_keys(
        &self,
        _collection: CollectionId,
        keys: &[ScalarValue],
        projection: &[FieldId],
    ) -> sagax::Result<Vec<(ScalarValue, Vec<ScalarValue>)>> {
        let mut out = Vec::new();
        for key in keys {
            let n: i64 = match key {
                ScalarValue::String(text) => text[1..].parse().expect("a key is k<number>"),
                ScalarValue::Int64(n) => *n,
                _ => continue,
            };
            if n % 5 == 0 {
                continue;
            }
            for j in 0..self.fan {
                let row = projection
                    .iter()
                    .map(|f| int(if f.0 == 1 { n * 1000 + j } else { j }))
                    .collect();
                out.push((key.clone(), row));
            }
        }
        Ok(out)
    }

    fn host_source(&self, _source_id: sagax::SourceId) -> sagax::Result<Rows> {
        Ok(Vec::new())
    }

    fn host_step(
        &self,
        _step_id: sagax::HostStepId,
        rows: &[Vec<ScalarValue>],
    ) -> sagax::Result<Rows> {
        Ok(vec![vec![]; rows.len()])
    }
}

/// Drive `plan` over the left rows of `host` in one decoded page, answering its keyed lookups.
fn run_lookup(
    eng: &sagax::Engine,
    plan: &sagax::PlanSpec,
    p: &[ParamValue<'_>],
    host: &FanHost,
    budget: usize,
    sink: &mut dyn RowSink,
) -> RunStats {
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(plan);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let mut run = prep.start_in_workspace(&mut ws, p).unwrap();
    let mut step = run.resume(None, budget, sink).unwrap();
    loop {
        step = match step {
            Step::NeedPage(req) => {
                let rows = if req.cursor == 0 {
                    host.left.clone()
                } else {
                    Vec::new()
                };
                run.resume(
                    Some(ResumeInput::DecodedRows { rows, eof: true }),
                    budget,
                    sink,
                )
                .unwrap()
            }
            Step::NeedKeys(req) => {
                let pairs = host
                    .lookup_keys(req.collection, &req.keys, &req.projection)
                    .unwrap();
                run.resume(Some(ResumeInput::Keys(pairs)), budget, sink)
                    .unwrap()
            }
            Step::Yield => run.resume(None, budget, sink).unwrap(),
            Step::Done => return run.stats().clone(),
            other => panic!("unexpected step: {other:?}"),
        };
    }
}

/// A fan-out into a fan-out: the rows an Unnest has not sent yet wait while the lookup after it
/// asks the host for keys and sends its own rows a chunk at a time.
#[test]
fn an_unnest_wider_than_the_cap_feeds_a_lookup_join() {
    let (left, node) = unnest(3, 1500);
    let host = FanHost { left, fan: 3 };
    let lookup = PlanNode::LookupJoin {
        left: Box::new(node),
        right_collection: RIGHT,
        left_key_col: 1,
        right_projection: vec![FieldId(1), FieldId(2)],
        kind: JoinKind::Left,
    };
    let p = params(0);
    for root in [count_and_sum(lookup.clone(), 2), lookup] {
        let plan = spec(root);
        let expected = ReferenceEvaluator::new(&StandardDialect::new(), &host)
            .eval(&plan, &p, None)
            .unwrap();
        for (chunk_cap, budget) in [(DEFAULT_CHUNK_CAP, 100_000), (DEFAULT_CHUNK_CAP, 1), (7, 5)] {
            let eng = engine_with(ExecutionKnobs {
                chunk_cap,
                ..ExecutionKnobs::default()
            });
            let mut sink = WidthSink::default();
            run_lookup(&eng, &plan, &p, &host, budget, &mut sink);
            assert_eq!(sink.rows, expected, "cap {chunk_cap}, budget {budget}");
        }
    }
}

/// One chunk of 250 parents each matching 300 children is 60,000 to 75,000 rows from one lookup.
#[test]
fn a_lookup_join_fan_out_matches_the_reference() {
    let left: Rows = (0..250)
        .map(|i| vec![int(i), ScalarValue::String(format!("k{i}"))])
        .collect();
    let host = FanHost { left, fan: 300 };
    let lookup = |kind| PlanNode::LookupJoin {
        left: Box::new(scan(STRINGS)),
        right_collection: RIGHT,
        left_key_col: 1,
        right_projection: vec![FieldId(1), FieldId(2)],
        kind,
    };
    let p = params(0);
    for kind in [JoinKind::Inner, JoinKind::Left] {
        let roots = [
            ("count and sum", count_and_sum(lookup(kind), 2)),
            ("sort", sort(lookup(kind), &[2, 0])),
            ("rows to the host", lookup(kind)),
        ];
        for (name, root) in roots {
            let plan = spec(root);
            let expected = ReferenceEvaluator::new(&StandardDialect::new(), &host)
                .eval(&plan, &p, None)
                .unwrap();
            for (chunk_cap, budget) in [(DEFAULT_CHUNK_CAP, 256), (7, 1), (300, 5)] {
                let eng = engine_with(ExecutionKnobs {
                    chunk_cap,
                    ..ExecutionKnobs::default()
                });
                let mut sink = WidthSink::default();
                run_lookup(&eng, &plan, &p, &host, budget, &mut sink);
                assert_eq!(sink.rows, expected, "{kind:?} {name}, cap {chunk_cap}");
                if name == "rows to the host" {
                    assert!(
                        sink.widest > 0 && sink.widest <= chunk_cap,
                        "{name}: {}",
                        sink.widest
                    );
                }
            }
        }
    }
}

/// A chunk cap of 0 or above 1,024 is refused when a run starts, with an error that names it,
/// where 1 and 1,024 run.
#[test]
fn a_chunk_cap_outside_its_range_is_refused_when_a_run_starts() {
    let plan = spec(scan(RIGHT));
    let p = params(0);
    for (chunk_cap, ok) in [
        (0usize, false),
        (1, true),
        (DEFAULT_CHUNK_CAP, true),
        (DEFAULT_CHUNK_CAP + 1, false),
        (2048, false),
    ] {
        let eng = engine_with(ExecutionKnobs {
            chunk_cap,
            ..ExecutionKnobs::default()
        });
        let mut ws = eng.workspace();
        let bytes = common::encode_spec(&plan);
        let prep = eng.prepare(&mut ws, &bytes).unwrap();
        let mut sink = MemoryRowSink::default();
        let started = prep
            .start_in_workspace(&mut ws, &p[..])
            .and_then(|mut run| run.resume(None, 64, &mut sink).map(|_| ()));
        if ok {
            assert!(started.is_ok(), "cap {chunk_cap}: {started:?}");
        } else {
            assert!(
                matches!(started, Err(SagaxError::InvalidKnobs(_))),
                "cap {chunk_cap}: {started:?}"
            );
        }
    }
}
