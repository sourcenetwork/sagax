//! `cargo bench` entry: SAGAX vs DataFusion at `SAGAX_BENCH_ROWS` rows (default 100 million).

use std::process::ExitCode;
use std::time::Instant;

use sagax_vs_datafusion::config::Config;
use sagax_vs_datafusion::data::Dataset;
use sagax_vs_datafusion::harness;

#[global_allocator]
static ALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() -> ExitCode {
    let cfg = match Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let t = Instant::now();
    let ds = Dataset::generate(cfg.rows, cfg.page_rows, cfg.threads);
    eprintln!(
        "generated {} orders in {:.1} s",
        ds.rows,
        t.elapsed().as_secs_f64()
    );
    match harness::run_all(&cfg, &ds) {
        Ok(r) if r.failures.is_empty() => ExitCode::SUCCESS,
        Ok(r) => {
            eprintln!(
                "{} configuration(s) not ok, see the table above",
                r.failures.len()
            );
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
