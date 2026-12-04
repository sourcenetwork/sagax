//! Run configuration: environment knobs and the benchmark queries.

use std::env;
use std::thread;

/// Row ids carry the row index in 27 bits of `sort_key`, so the row count is capped at 2^27.
pub const MAX_ROWS: usize = 1 << 27;

/// One of the compared queries: five full-table analytics and four request rows.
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
    /// Request row: one id lookup over a one-row collection.
    ReqOne,
    /// Request row: one id lookup over the request collection; request `i` asks for row
    /// `(i * 7919) % rows`.
    ReqPoint,
    /// Request row: the filter query over the request collection.
    ReqFilter,
    /// Request row: sort with LIMIT 25 over the request collection.
    ReqTopk,
}

/// Key stride of [`Query::ReqPoint`]: request `i` looks up row `(i * POINT_STRIDE) % rows`.
pub const POINT_STRIDE: usize = 7919;

impl Query {
    /// Every query, in report order.
    pub const ALL: [Query; 9] = [
        Query::Filter,
        Query::Groupby,
        Query::Join,
        Query::Sort,
        Query::Topk,
        Query::ReqOne,
        Query::ReqPoint,
        Query::ReqFilter,
        Query::ReqTopk,
    ];

    /// Name used by `SAGAX_BENCH_QUERIES` and the report.
    pub fn name(self) -> &'static str {
        match self {
            Query::Filter => "filter",
            Query::Groupby => "groupby",
            Query::Join => "join",
            Query::Sort => "sort",
            Query::Topk => "topk",
            Query::ReqOne => "req_one",
            Query::ReqPoint => "req_point",
            Query::ReqFilter => "req_filter",
            Query::ReqTopk => "req_topk",
        }
    }

    /// Whether the output order is defined (checksum is position-weighted).
    pub fn ordered(self) -> bool {
        matches!(self, Query::Sort | Query::Topk | Query::ReqTopk)
    }

    /// Whether this is a request row: a small query run many times back to back on one thread.
    pub fn is_request(self) -> bool {
        matches!(
            self,
            Query::ReqOne | Query::ReqPoint | Query::ReqFilter | Query::ReqTopk
        )
    }

    /// Whether each request carries an id as its parameter.
    pub fn is_lookup(self) -> bool {
        matches!(self, Query::ReqOne | Query::ReqPoint)
    }

    /// SQL of one request: [`Query::sql`] with the id `key` in place of `{key}` (the other
    /// queries have no placeholder). Ids are hex and `-` only, so no quoting is needed.
    pub fn request_sql(self, key: &str) -> String {
        self.sql().replace("{key}", key)
    }

    /// DataFusion SQL text; the lookups carry a `{key}` placeholder, see [`Query::request_sql`]. The join names `customers` first so it is the build side by the
    /// query's own order, as in the SAGAX plan, with no reliance on the optimizer's swap.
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
                 FROM customers c JOIN orders o ON c.cust_id = o.cust_id"
            }
            Query::Sort => {
                "SELECT cust_id, dept, amount, sort_key FROM orders \
                 ORDER BY sort_key DESC NULLS LAST"
            }
            Query::Topk => {
                "SELECT cust_id, dept, amount, sort_key FROM orders \
                 ORDER BY sort_key DESC NULLS LAST LIMIT 50"
            }
            Query::ReqOne | Query::ReqPoint => {
                "SELECT id, dept, amount FROM orders WHERE id = '{key}'"
            }
            Query::ReqFilter => Query::Filter.sql(),
            Query::ReqTopk => {
                "SELECT cust_id, dept, amount, sort_key FROM orders \
                 ORDER BY sort_key DESC NULLS LAST LIMIT 25"
            }
        }
    }

    /// Column holding `sort_key` in the output of an ordered query.
    pub const SORT_KEY_COL: usize = 3;
}

/// Most requests per sample: the other engine holds one plan per request per sample.
pub const MAX_REQUESTS: usize = 100_000;

/// Default rows of the request collection.
pub const DEFAULT_REQUEST_ROWS: usize = 10_000;
/// Default requests per timed sample of a request row.
pub const DEFAULT_REQUESTS: usize = 1_000;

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
    /// Rows of the request collection (the first rows of `orders`).
    pub request_rows: usize,
    /// Requests executed back to back in one timed sample of a request row.
    pub requests: usize,
}

impl Config {
    /// Explicit configuration with every query.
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
            request_rows: DEFAULT_REQUEST_ROWS,
            requests: DEFAULT_REQUESTS,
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
            samples: var("SAGAX_BENCH_SAMPLES", 5)?,
            page_rows: var("SAGAX_BENCH_PAGE_ROWS", 8192)?,
            queries,
            request_rows: var("SAGAX_BENCH_REQUEST_ROWS", DEFAULT_REQUEST_ROWS)?,
            requests: var("SAGAX_BENCH_REQUESTS", DEFAULT_REQUESTS)?,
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
        if self.request_rows == 0 || self.requests == 0 {
            return Err(
                "SAGAX_BENCH_REQUEST_ROWS and SAGAX_BENCH_REQUESTS must be at least 1".to_owned(),
            );
        }
        if self.requests > MAX_REQUESTS {
            return Err(format!(
                "SAGAX_BENCH_REQUESTS must be at most {MAX_REQUESTS}, got {}",
                self.requests
            ));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_knobs_must_be_at_least_one() {
        let mut c = Config::new(1000, 1, 1, 8).expect("valid config");
        assert_eq!((c.request_rows, c.requests), (10_000, 1_000));
        c.request_rows = 0;
        assert!(c.validate().is_err());
        c.request_rows = 1;
        c.requests = 0;
        assert!(c.validate().is_err());
        c.requests = MAX_REQUESTS + 1;
        assert!(c.validate().is_err());
        c.requests = MAX_REQUESTS;
        assert!(c.validate().is_ok());
    }
}
