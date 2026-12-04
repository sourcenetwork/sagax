//! Printed output: header, per-row progress lines, and the final markdown table.

use std::fmt;
use std::time::Duration;

use crate::checksum::Outcome;
use crate::config::Config;

/// Whether a configuration produced the validated answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Every run matched the reference of its query.
    Ok,
    /// At least one run differed from the reference or broke the sort order.
    Mismatch,
    /// The configuration failed before it produced samples; one plain sentence.
    Error(String),
}

impl fmt::Display for Status {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Status::Ok => f.write_str("ok"),
            Status::Mismatch => f.write_str("MISMATCH"),
            Status::Error(e) => write!(f, "ERROR: {e}"),
        }
    }
}

/// Spread of the timed samples of one row.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    /// Fastest timed run.
    pub min: Duration,
    /// Median timed run.
    pub median: Duration,
    /// Slowest timed run.
    pub max: Duration,
    /// Input rows (orders) per second at the median; for a request row, collection rows
    /// scanned per second across the sample's requests.
    pub rows_per_s: f64,
    /// Median sample divided by its request count (request rows only).
    pub per_request: Option<Duration>,
}

/// One attempted configuration of one query.
#[derive(Clone, Debug)]
pub struct Row {
    /// Query name.
    pub query: &'static str,
    /// Engine label: `datafusion`, `datafusion (hash table)` (join only), `sagax interp` or `sagax jit-loaded`.
    pub engine: &'static str,
    /// Worker threads.
    pub threads: usize,
    /// How the row validated.
    pub status: Status,
    /// Timed samples (`None` when the configuration errored).
    pub timing: Option<Timing>,
    /// DataFusion median divided by this median at the same thread count; only for `ok` rows.
    pub ratio: Option<f64>,
    /// Output of the warm-up run (`None` when the configuration errored).
    pub outcome: Option<Outcome>,
}

/// Print the run header: what is measured and how.
pub fn header(cfg: &Config, orders: usize, customers: usize) {
    println!(
        "SAGAX vs Apache DataFusion {}",
        datafusion::DATAFUSION_VERSION
    );
    println!("rows        orders {orders}, customers {customers}");
    println!("page rows   {}", cfg.page_rows);
    println!(
        "threads     1 and {} (samples per row: {})",
        cfg.threads, cfg.samples
    );
    println!(
        "build       release bench profile, lto, codegen-units 1, target-cpu=native, mimalloc"
    );
    println!(
        "memory      unbounded for both engines: SAGAX never spills, DataFusion uses its default unbounded pool"
    );
    println!(
        "data        one copy of the Arrow buffers, one compact set per page; both engines read the same pages and partitions"
    );
    println!(
        "timed       DataFusion: execute and consume every output batch (plan built untimed). \
         SAGAX: start messages to the persistent workers to last row consumed, including the host combine step"
    );
    println!(
        "ratio       DataFusion median / row median at the same thread count (above 1 is faster than DataFusion); none unless the row is ok"
    );
    println!("rate        orders rows per second at the median");
    if cfg.queries.iter().any(|q| q.is_request()) {
        println!(
            "requests    request rows (req_*) run at 1 thread, once, whatever the thread count above says: {} requests per sample over {} rows (req_one: 1 row)",
            cfg.requests,
            cfg.request_rows.min(orders)
        );
        println!(
            "req timed   both engines: execute each prepared request and fold every output row into the checksum; parsing, planning and preparing untimed. per request = sample median / requests; rate = collection rows scanned per second"
        );
    }
    println!();
}

fn ratio_cell(s: Option<f64>) -> String {
    s.map_or_else(|| "-".to_owned(), |s| format!("{s:.2}x"))
}

fn secs(t: Option<Timing>, f: impl Fn(Timing) -> f64) -> String {
    t.map_or_else(|| "-".to_owned(), |t| format!("{:.3}", f(t)))
}

/// A time per request: nanoseconds under one microsecond, else microseconds.
fn per_request_cell(d: Duration) -> String {
    let ns = d.as_secs_f64() * 1e9;
    if ns < 1000.0 {
        format!("{ns:.0} ns")
    } else {
        format!("{:.2} us", ns / 1e3)
    }
}

fn rows_cell(o: Option<Outcome>) -> (String, String) {
    o.map_or_else(
        || ("-".to_owned(), "-".to_owned()),
        |o| (o.rows.to_string(), format!("{:016x}", o.checksum)),
    )
}

/// Print one row as soon as it is measured.
pub fn progress(r: &Row) {
    let (rows, sum) = rows_cell(r.outcome);
    let per_request = r
        .timing
        .and_then(|t| t.per_request)
        .map_or_else(String::new, |d| {
            format!("  per request {:>10}", per_request_cell(d))
        });
    println!(
        "{:<8} {:<23} {:>2}T  min {:>9} s  median {:>9} s{per_request}  max {:>9} s  {:>8} M rows/s  {:>7}  rows {rows} checksum {sum}  {}",
        r.query,
        r.engine,
        r.threads,
        secs(r.timing, |t| t.min.as_secs_f64()),
        secs(r.timing, |t| t.median.as_secs_f64()),
        secs(r.timing, |t| t.max.as_secs_f64()),
        secs(r.timing, |t| t.rows_per_s / 1e6),
        ratio_cell(r.ratio),
        r.status,
    );
}

/// Print the final markdown table of every attempted row.
pub fn table(rows: &[Row]) {
    println!();
    // The per request column exists only when a request row ran, so other tables are unchanged.
    let requests = rows
        .iter()
        .any(|r| r.timing.is_some_and(|t| t.per_request.is_some()));
    let (head, rule) = if requests {
        (" per request |", "---:|")
    } else {
        ("", "")
    };
    println!(
        "| query | engine | threads | outcome | min (s) | median (s) |{head} max (s) | M rows/s | ratio (DataFusion median / row median) | rows out | checksum |"
    );
    println!("|---|---|---:|---|---:|---:|{rule}---:|---:|---:|---:|---|");
    for r in rows {
        let (n, sum) = rows_cell(r.outcome);
        let cell = if requests {
            let c = r
                .timing
                .and_then(|t| t.per_request)
                .map_or_else(|| "-".to_owned(), per_request_cell);
            format!(" {c} |")
        } else {
            String::new()
        };
        println!(
            "| {} | {} | {} | {} | {} | {} |{cell} {} | {} | {} | {n} | {sum} |",
            r.query,
            r.engine,
            r.threads,
            r.status,
            secs(r.timing, |t| t.min.as_secs_f64()),
            secs(r.timing, |t| t.median.as_secs_f64()),
            secs(r.timing, |t| t.max.as_secs_f64()),
            secs(r.timing, |t| t.rows_per_s / 1e6),
            ratio_cell(r.ratio),
        );
    }
}
