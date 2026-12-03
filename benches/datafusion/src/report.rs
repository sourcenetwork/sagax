//! Printed output: header, per-row progress lines, and the final markdown table.

use std::time::Duration;

use crate::checksum::Outcome;
use crate::config::Config;

/// One measured configuration of one query.
#[derive(Clone, Debug)]
pub struct Row {
    /// Query name.
    pub query: &'static str,
    /// Engine label: `datafusion`, `sagax interpreter` or `sagax native`.
    pub engine: &'static str,
    /// Worker threads.
    pub threads: usize,
    /// Fastest timed run.
    pub min: Duration,
    /// Median timed run.
    pub median: Duration,
    /// Input rows (orders) per second at the median.
    pub rows_per_s: f64,
    /// DataFusion median divided by this median at the same thread count (`None` for DataFusion).
    pub speedup: Option<f64>,
    /// Validated output of the warm-up run.
    pub outcome: Outcome,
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
        "data        one copy of the Arrow buffers; both engines read the same pages and partitions"
    );
    println!(
        "timed       DataFusion: execute and consume every output batch (plan built untimed). \
         SAGAX: run creation to last row consumed, including thread spawn and the host combine step"
    );
    println!(
        "speedup     DataFusion median / row median at the same thread count (above 1 is faster than DataFusion)"
    );
    println!("rate        orders rows per second at the median");
    println!();
}

/// Print one row as soon as it is measured.
pub fn progress(r: &Row) {
    println!(
        "{:<8} {:<18} {:>2}T  min {:>9.3} s  median {:>9.3} s  {:>8.2} M rows/s  {:>7}  rows {} checksum {:016x}",
        r.query,
        r.engine,
        r.threads,
        r.min.as_secs_f64(),
        r.median.as_secs_f64(),
        r.rows_per_s / 1e6,
        speedup_cell(r.speedup),
        r.outcome.rows,
        r.outcome.checksum,
    );
}

fn speedup_cell(s: Option<f64>) -> String {
    s.map_or_else(|| "-".to_owned(), |s| format!("{s:.2}x"))
}

/// Print the final markdown table of every row.
pub fn table(rows: &[Row]) {
    println!();
    println!(
        "| query | engine | threads | min (s) | median (s) | M rows/s | speedup vs DataFusion | rows out | checksum |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|---|");
    for r in rows {
        println!(
            "| {} | {} | {} | {:.3} | {:.3} | {:.2} | {} | {} | {:016x} |",
            r.query,
            r.engine,
            r.threads,
            r.min.as_secs_f64(),
            r.median.as_secs_f64(),
            r.rows_per_s / 1e6,
            speedup_cell(r.speedup),
            r.outcome.rows,
            r.outcome.checksum,
        );
    }
}
