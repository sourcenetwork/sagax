//! End to end: every query, every configuration, one answer.

use sagax_vs_datafusion::checksum::Outcome;
use sagax_vs_datafusion::config::{Config, Query};
use sagax_vs_datafusion::data::Dataset;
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
