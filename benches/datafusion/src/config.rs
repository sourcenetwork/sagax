//! Run configuration: environment knobs and the five benchmark queries.

use std::env;
use std::thread;

/// Row ids carry the row index in 27 bits of `sort_key`, so the row count is capped at 2^27.
pub const MAX_ROWS: usize = 1 << 27;

/// One of the five compared queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Query {
    /// Selective three-predicate filter.
    Filter,
    /// Group by with COUNT, SUM, AVG.
    Groupby,
    /// Inner hash join of orders and customers.
    Join,
    /// Full sort.
    Sort,
    /// Sort with LIMIT 50.
    Topk,
}

impl Query {
    /// Every query, in report order.
    pub const ALL: [Query; 5] = [
        Query::Filter,
        Query::Groupby,
        Query::Join,
        Query::Sort,
        Query::Topk,
    ];

    /// Name used by `SAGAX_BENCH_QUERIES` and the report.
    pub fn name(self) -> &'static str {
        match self {
            Query::Filter => "filter",
            Query::Groupby => "groupby",
            Query::Join => "join",
            Query::Sort => "sort",
            Query::Topk => "topk",
        }
    }

    /// Whether the output order is defined (checksum is position-weighted).
    pub fn ordered(self) -> bool {
        matches!(self, Query::Sort | Query::Topk)
    }

    /// DataFusion SQL text.
    pub fn sql(self) -> &'static str {
        match self {
            Query::Filter => {
                "SELECT id, dept, amount FROM orders \
                 WHERE dept >= 500 AND amount >= 40000.0 AND country = 'DE'"
            }
            Query::Groupby => {
                "SELECT dept, COUNT(*), SUM(amount), AVG(amount) FROM orders GROUP BY dept"
            }
            Query::Join => {
                "SELECT o.cust_id, o.dept, o.amount, c.cust_id, c.tier \
                 FROM orders o JOIN customers c ON o.cust_id = c.cust_id"
            }
            Query::Sort => {
                "SELECT cust_id, dept, amount, sort_key FROM orders \
                 ORDER BY sort_key DESC NULLS LAST"
            }
            Query::Topk => {
                "SELECT cust_id, dept, amount, sort_key FROM orders \
                 ORDER BY sort_key DESC NULLS LAST LIMIT 50"
            }
        }
    }

    /// Column holding `sort_key` in the output of an ordered query.
    pub const SORT_KEY_COL: usize = 3;
}

/// Benchmark configuration.
#[derive(Clone, Debug)]
pub struct Config {
    /// Rows in `orders`.
    pub rows: usize,
    /// Worker threads for the multi-thread configuration.
    pub threads: usize,
    /// Timed runs per row of the report.
    pub samples: usize,
    /// Rows per page.
    pub page_rows: usize,
    /// Queries to run.
    pub queries: Vec<Query>,
    /// Print each DataFusion physical plan once.
    pub explain: bool,
}

impl Config {
    /// Explicit configuration with every query and no explain output.
    pub fn new(
        rows: usize,
        threads: usize,
        samples: usize,
        page_rows: usize,
    ) -> Result<Self, String> {
        let c = Self {
            rows,
            threads,
            samples,
            page_rows,
            queries: Query::ALL.to_vec(),
            explain: false,
        };
        c.validate()?;
        Ok(c)
    }

    /// Read the `SAGAX_BENCH_*` environment variables.
    pub fn from_env() -> Result<Self, String> {
        let default_threads = thread::available_parallelism().map_or(1, |n| n.get());
        let queries = match env::var("SAGAX_BENCH_QUERIES") {
            Ok(list) => list
                .split(',')
                .map(|n| {
                    Query::ALL
                        .into_iter()
                        .find(|q| q.name() == n.trim())
                        .ok_or_else(|| format!("SAGAX_BENCH_QUERIES: unknown query `{n}`"))
                })
                .collect::<Result<Vec<_>, _>>()?,
            Err(_) => Query::ALL.to_vec(),
        };
        let c = Self {
            rows: var("SAGAX_BENCH_ROWS", 100_000_000)?,
            threads: var("SAGAX_BENCH_THREADS", default_threads)?,
            samples: var("SAGAX_BENCH_SAMPLES", 3)?,
            page_rows: var("SAGAX_BENCH_PAGE_ROWS", 8192)?,
            queries,
            explain: env::var("SAGAX_BENCH_EXPLAIN").is_ok_and(|v| v == "1"),
        };
        c.validate()?;
        Ok(c)
    }

    fn validate(&self) -> Result<(), String> {
        if self.rows == 0 || self.rows > MAX_ROWS {
            return Err(format!(
                "SAGAX_BENCH_ROWS must be in 1..={MAX_ROWS} (2^27), got {}",
                self.rows
            ));
        }
        if self.page_rows == 0 || !self.page_rows.is_multiple_of(8) {
            return Err(format!(
                "SAGAX_BENCH_PAGE_ROWS must be a positive multiple of 8, got {}",
                self.page_rows
            ));
        }
        if self.threads == 0 || self.samples == 0 {
            return Err(
                "SAGAX_BENCH_THREADS and SAGAX_BENCH_SAMPLES must be at least 1".to_owned(),
            );
        }
        if self.queries.is_empty() {
            return Err("SAGAX_BENCH_QUERIES selected no queries".to_owned());
        }
        Ok(())
    }

    /// Customers in the join dimension table.
    pub fn n_customers(&self) -> usize {
        (self.rows / 100).max(1)
    }

    /// Thread counts to measure: 1, then the configured count when it differs.
    pub fn thread_configs(&self) -> Vec<usize> {
        if self.threads == 1 {
            vec![1]
        } else {
            vec![1, self.threads]
        }
    }
}

fn var(name: &str, default: usize) -> Result<usize, String> {
    match env::var(name) {
        Ok(v) => v
            .trim()
            .parse()
            .map_err(|_| format!("{name} must be a non-negative integer, got `{v}`")),
        Err(_) => Ok(default),
    }
}
