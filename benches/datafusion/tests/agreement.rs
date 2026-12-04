//! End to end: every query, every configuration, one answer.

use datafusion::arrow::array::{Array, AsArray};
use sagax_vs_datafusion::checksum::Outcome;
use sagax_vs_datafusion::config::POINT_STRIDE;
use sagax_vs_datafusion::config::{Config, Query};
use sagax_vs_datafusion::data::Dataset;
use sagax_vs_datafusion::df_side::{self, DfSide, Tuning};
use sagax_vs_datafusion::harness;
use sagax_vs_datafusion::report::Status;

fn small() -> (Config, Dataset) {
    let mut cfg = Config::new(65_536, 4, 1, 1024).expect("valid config");
    // Three pages of 1024 rows less a short one: the last page of `docs` is a slice.
    cfg.request_rows = 3000;
    cfg.requests = 20;
    let ds = Dataset::generate(cfg.rows, cfg.page_rows, cfg.threads);
    (cfg, ds)
}

#[test]
fn all_configurations_agree_on_all_queries() {
    let (cfg, ds) = small();
    let res = harness::run_all(&cfg, &ds).expect("harness ran");
    assert!(res.failures.is_empty(), "{:#?}", res.failures);
    assert!(res.rows.iter().all(|r| r.status == Status::Ok));
    for q in Query::ALL {
        let rows: Vec<_> = res.rows.iter().filter(|r| r.query == q.name()).collect();
        // datafusion and sagax interp at 1 and 4 threads at the very least; a request row runs
        // at one thread only.
        let at_least = if q.is_request() { 2 } else { 4 };
        assert!(
            rows.len() >= at_least,
            "{}: only {} rows measured",
            q.name(),
            rows.len()
        );
        assert!(
            rows.iter().all(|r| r.outcome == rows[0].outcome),
            "{} disagrees: {:?}",
            q.name(),
            rows.iter()
                .map(|r| (r.engine, r.threads, r.outcome))
                .collect::<Vec<_>>()
        );
        assert!(
            rows[0].outcome.is_some_and(|o| o.rows > 0),
            "{} produced no rows",
            q.name()
        );
    }
}

#[test]
fn a_wrong_reference_is_reported_as_failure() {
    let (mut cfg, ds) = small();
    cfg.queries = vec![Query::Filter];
    let wrong = Outcome {
        rows: 1,
        checksum: 1,
        ..Outcome::default()
    };
    let res = harness::run_against(&cfg, &ds, |_| Some(wrong)).expect("harness ran");
    assert!(!res.failures.is_empty());
    assert!(!res.rows.is_empty());
    assert!(res.rows.iter().all(|r| r.status == Status::Mismatch));
    assert!(res.rows.iter().all(|r| r.ratio.is_none()));
}

fn join_plan(
    ds: &Dataset,
    threads: usize,
    tuning: Tuning,
) -> (
    DfSide,
    std::sync::Arc<dyn datafusion::physical_plan::ExecutionPlan>,
) {
    let df = DfSide::with_tuning(ds, threads, tuning).expect("session");
    let plan = df.plan(Query::Join).expect("plan");
    (df, plan)
}

fn assert_customers_build(plan: &std::sync::Arc<dyn datafusion::physical_plan::ExecutionPlan>) {
    let joins = df_side::hash_joins(plan);
    assert_eq!(joins.len(), 1, "{}", df_side::explain(plan));
    let names: Vec<_> = joins[0]
        .left()
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(names, ["cust_id", "tier"], "{}", df_side::explain(plan));
}

#[test]
fn the_join_builds_on_customers_by_the_query_order() {
    let (_, ds) = small();
    for threads in [1, 4] {
        for tuning in [
            Tuning::default(),
            Tuning {
                no_join_selection: true,
                ..Tuning::default()
            },
        ] {
            let (_, plan) = join_plan(&ds, threads, tuning);
            assert_customers_build(&plan);
        }
    }
}

#[test]
fn only_the_default_join_row_uses_the_array_lookup() {
    let (_, ds) = small();
    for (hash_table_join, expect_array) in [(false, true), (true, false)] {
        let tuning = Tuning {
            hash_table_join,
            ..Tuning::default()
        };
        let (df, plan) = join_plan(&ds, 1, tuning);
        let out = df.run(Query::Join, &plan).expect("run");
        assert!(out.rows > 0);
        assert_eq!(
            df_side::array_lookups(&plan) > 0,
            expect_array,
            "hash_table_join {hash_table_join}: {}",
            df_side::explain(&plan)
        );
    }
}

#[test]
fn the_hash_table_join_row_is_reported_and_agrees() {
    let (mut cfg, ds) = small();
    cfg.queries = vec![Query::Join];
    let res = harness::run_all(&cfg, &ds).expect("harness ran");
    assert!(res.failures.is_empty(), "{:#?}", res.failures);
    let hashed: Vec<_> = res
        .rows
        .iter()
        .filter(|r| r.engine == df_side::HASH_TABLE_LABEL)
        .collect();
    assert_eq!(hashed.len(), cfg.thread_configs().len());
    assert!(hashed.iter().all(|r| r.status == Status::Ok));
}

const REQUEST_ROWS: [Query; 4] = [
    Query::ReqOne,
    Query::ReqPoint,
    Query::ReqFilter,
    Query::ReqTopk,
];

/// Rows of `orders` whose id is `key`, counted straight from the pages.
fn rows_with_id(ds: &Dataset, key: &str) -> usize {
    ds.orders
        .iter()
        .map(|p| {
            let ids = p.column(0).as_string::<i32>();
            (0..ids.len()).filter(|&i| ids.value(i) == key).count()
        })
        .sum()
}

/// Run the four request rows over `ds` and check every engine and tier agrees; return the rows
/// of the lookups' outcomes against a count taken from the data.
fn request_rows_agree(ds: &Dataset, request_rows: usize, requests: usize) {
    let mut cfg = Config::new(ds.rows, 1, 2, ds.page_rows).expect("valid config");
    cfg.queries = REQUEST_ROWS.to_vec();
    cfg.request_rows = request_rows;
    cfg.requests = requests;
    let res = harness::run_all(&cfg, ds).expect("harness ran");
    assert!(res.failures.is_empty(), "{:#?}", res.failures);
    let docs = ds.head(request_rows);
    for q in REQUEST_ROWS {
        let rows: Vec<_> = res.rows.iter().filter(|r| r.query == q.name()).collect();
        // datafusion and the interpreter always run; the jit row only when a kernel compiled.
        assert!(rows.len() >= 2, "{}: {} rows", q.name(), rows.len());
        assert!(
            rows.iter()
                .all(|r| r.status == Status::Ok && r.threads == 1)
        );
        assert!(
            rows.iter().all(|r| r.outcome == rows[0].outcome),
            "{}",
            q.name()
        );
        let out = rows[0].outcome.expect("measured");
        let expect = match q {
            Query::ReqOne => Some(requests * rows_with_id(&ds.head(1), &ds.id(0).unwrap())),
            Query::ReqPoint => Some(
                (0..requests)
                    .map(|i| rows_with_id(&docs, &docs.id(i * POINT_STRIDE % docs.rows).unwrap()))
                    .sum(),
            ),
            _ => None,
        };
        if let Some(n) = expect {
            assert_eq!(n, requests, "an id is not unique in the data");
            assert_eq!(out.rows as usize, n, "{} rows out", q.name());
        } else {
            assert!(out.rows > 0, "{} produced no rows", q.name());
        }
        if q == Query::ReqTopk {
            assert_eq!(out.order_violations, 0);
            assert_eq!(out.rows as usize, requests * 25.min(docs.rows));
        }
    }
}

#[test]
fn request_rows_agree_on_a_collection_that_ends_in_a_sliced_page() {
    let ds = Dataset::generate(65_536, 1024, 2);
    request_rows_agree(&ds, 3000, 30);
}

#[test]
fn request_rows_agree_when_the_collection_is_the_whole_table() {
    let ds = Dataset::generate(2000, 1024, 1);
    request_rows_agree(&ds, 10_000, 30);
}

#[test]
fn request_rows_agree_on_pages_sliced_from_the_middle_of_their_buffers() {
    let d = Dataset::generate(8192, 1024, 1);
    // Every page starts 5 rows into its buffers, so string offsets do not start at 0.
    let orders: Vec<_> = d
        .orders
        .iter()
        .map(|p| p.slice(5, p.num_rows() - 5))
        .collect();
    let ds = Dataset {
        rows: orders.iter().map(|p| p.num_rows()).sum(),
        orders,
        ..d
    };
    request_rows_agree(&ds, 5000, 30);
}
