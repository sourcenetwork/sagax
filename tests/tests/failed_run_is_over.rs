//! A run whose call returned an error is over: every later call returns the same error and emits
//! nothing, so a host cannot retry a failed page and finish `Done` with the rows of the earlier
//! pages missing. The workspace of the failed run is free for the next run.
mod common;
mod pooled_support;

use pooled_support::*;
use sagax::{
    BinaryOp, DataType, ExecutionKnobs, Expr, MemoryRowSink, ResumeInput, RowEntry, RowPage,
    SagaxError, ScalarValue, Step,
};

fn s(v: &str) -> ScalarValue {
    ScalarValue::String(v.to_owned())
}

/// Pages of `(a, b)` rows where `-a > 0` keeps only the two rows with a negative `a`: one short
/// string in the first page, one long string in the good page. The bad page is the good one with
/// `i64::MIN` in a row, whose negation overflows.
struct Pages {
    first: Rows,
    good: Rows,
    bad: Rows,
}

fn pages() -> Pages {
    let filler = || vec![int(5), s("x")];
    let mut first: Rows = (0..16).map(|_| filler()).collect();
    first[3] = vec![int(-1), s("short")];
    let mut good: Rows = (0..32).map(|_| filler()).collect();
    good[2] = vec![int(-2), s("a-string-longer-than-twelve-bytes")];
    let mut bad = good.clone();
    bad[20] = vec![int(i64::MIN), s("x")];
    Pages { first, good, bad }
}

fn sorted_filter() -> sagax::PlanSpec {
    let negated = Expr::Unary {
        op: sagax::UnaryOp::Neg,
        expr: Box::new(col(0)),
    };
    let filter = sagax::PlanNode::Filter {
        input: Box::new(scan(STRINGS)),
        predicates: vec![bin(BinaryOp::Gt, negated, Expr::Param(0))],
    };
    spec(sort(filter, &[0]))
}

fn entries(docs: &[Vec<u8>]) -> Vec<RowEntry<'_>> {
    docs.iter()
        .enumerate()
        .map(|(i, raw)| RowEntry {
            key: &[],
            value: raw.as_slice(),
            doc_id: None,
            deleted: false,
            version: i as u64 + 1,
        })
        .collect()
}

#[test]
fn a_failed_page_ends_the_run_and_a_retry_returns_the_same_error() {
    let pg = pages();
    let plan = sorted_filter();
    let p = params(0);
    let all: Rows = pg.first.iter().chain(&pg.good).cloned().collect();
    let expected = reference(&plan, &p, &[(STRINGS, &all)]);
    assert_eq!(expected.len(), 2);
    let eng = engine_with(ExecutionKnobs {
        chunk_cap: 16,
        ..ExecutionKnobs::default()
    });
    let mut ws = eng.workspace();
    let bytes = common::encode_spec(&plan);
    let prep = eng.prepare(&mut ws, &bytes).unwrap();
    let docs = [
        encode(STRINGS, DataType::String, &pg.first),
        encode(STRINGS, DataType::String, &pg.bad),
        encode(STRINGS, DataType::String, &pg.good),
        Vec::new(),
    ];
    let pages: Vec<Vec<RowEntry<'_>>> = docs.iter().map(|d| entries(d)).collect();
    let page = |n: usize, id: u64| {
        Some(ResumeInput::Page(RowPage {
            page_id: id,
            entries: &pages[n],
        }))
    };
    let budget = 1 << 20;

    let mut run = prep.start_in_workspace(&mut ws, &p[..]).unwrap();
    let mut sink = MemoryRowSink::default();
    assert!(matches!(
        run.resume(None, budget, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    assert!(matches!(
        run.resume(page(0, 1), budget, &mut sink).unwrap(),
        Step::NeedPage(_)
    ));
    let failed = run
        .resume(page(1, 2), budget, &mut sink)
        .expect_err("the bad page fails");
    assert!(matches!(failed, SagaxError::Execution(_)), "{failed:?}");

    // The host retries with the corrected page, with the next one, with nothing and with the
    // first one again: the run is over, and nothing is emitted.
    let calls = [page(2, 2), page(3, 3), None, page(0, 1), page(2, 2)];
    for input in calls {
        let again = run
            .resume(input, budget, &mut sink)
            .expect_err("a failed run does not resume");
        assert_eq!(again.to_string(), failed.to_string());
    }
    assert!(sink.rows.is_empty(), "a failed run emitted {:?}", sink.rows);

    // The workspace is free: the next run over the corrected pages returns the reference's rows.
    run.recycle_into(&mut ws);
    let mut run = prep.start_in_workspace(&mut ws, &p[..]).unwrap();
    let mut sink = MemoryRowSink::default();
    let mut step = run.resume(None, budget, &mut sink).unwrap();
    let mut next = [page(0, 1), page(2, 2), page(3, 3)].into_iter();
    while !matches!(step, Step::Done) {
        step = match step {
            Step::NeedPage(_) => run
                .resume(next.next().expect("a page"), budget, &mut sink)
                .unwrap(),
            Step::Yield => run.resume(None, budget, &mut sink).unwrap(),
            other => panic!("unexpected step: {other:?}"),
        };
    }
    assert_eq!(sink.rows, expected);
}
