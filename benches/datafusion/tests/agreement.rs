//! End to end: every query, every configuration, one answer.

use sagax_vs_datafusion::config::{Config, Query};
use sagax_vs_datafusion::data::Dataset;
use sagax_vs_datafusion::harness;

#[test]
fn all_configurations_agree_on_all_queries() {
    let mut cfg = Config::new(65_536, 4, 1, 1024).expect("valid config");
    cfg.queries = Query::ALL.to_vec();
    let ds = Dataset::generate(cfg.rows, cfg.page_rows, cfg.threads);
    let res = harness::run_all(&cfg, &ds).expect("harness ran");
    assert!(res.failures.is_empty(), "{:#?}", res.failures);
    for q in Query::ALL {
        let rows: Vec<_> = res.rows.iter().filter(|r| r.query == q.name()).collect();
        // datafusion and sagax interpreter at 1 and 4 threads at the very least.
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
        assert!(rows[0].outcome.rows > 0, "{} produced no rows", q.name());
    }
}
