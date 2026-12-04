//! End to end: every query, every configuration, one answer.

use sagax_vs_datafusion::checksum::Outcome;
use sagax_vs_datafusion::config::{Config, Query};
use sagax_vs_datafusion::data::Dataset;
use sagax_vs_datafusion::df_side::{self, DfSide, Tuning};
use sagax_vs_datafusion::harness;
use sagax_vs_datafusion::report::Status;

fn small() -> (Config, Dataset) {
    let cfg = Config::new(65_536, 4, 1, 1024).expect("valid config");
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
        // datafusion and sagax interp at 1 and 4 threads at the very least.
        assert!(
            rows.len() >= 4,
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
