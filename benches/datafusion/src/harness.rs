//! Orchestration: one warm-up run (which also validates) then timed samples per configuration,
//! with every output compared to the first configuration of the same query.

use std::time::{Duration, Instant};

use crate::Error;
use crate::checksum::Outcome;
use crate::config::Config;
use crate::data::Dataset;
use crate::df_side::{self, DfSide};
use crate::report::{self, Row};
use crate::sagax_side::views::views;
use crate::sagax_side::{SagaxSide, Tier};

/// Everything measured, plus the validation failures seen.
pub struct Results {
    /// Rows in report order.
    pub rows: Vec<Row>,
    /// One line per output that differed from the reference of its query.
    pub failures: Vec<String>,
}

struct Measured {
    outcomes: Vec<Outcome>,
    times: Vec<Duration>,
}

/// Untimed `setup` then timed `run`, once for the warm-up and `samples` more times.
fn measure<S>(
    samples: usize,
    mut setup: impl FnMut() -> Result<S, Error>,
    mut run: impl FnMut(S) -> Result<Outcome, Error>,
) -> Result<Measured, Error> {
    let mut m = Measured {
        outcomes: Vec::with_capacity(samples + 1),
        times: Vec::with_capacity(samples),
    };
    for i in 0..=samples {
        let s = setup()?;
        let t = Instant::now();
        let o = run(s)?;
        let dt = t.elapsed();
        m.outcomes.push(o);
        if i > 0 {
            m.times.push(dt);
        }
    }
    Ok(m)
}

fn median(sorted: &[Duration]) -> Duration {
    sorted[sorted.len() / 2]
}

/// An engine error on one configuration is a validation failure of that row, not a reason to
/// stop the other queries.
fn engine_failed(q: &str, engine: &str, t: usize, e: &Error, res: &mut Results) {
    let msg = format!("FAIL {q} {engine} {t}T: engine error: {e}");
    println!("{msg}");
    res.failures.push(msg);
}

/// Run every selected query in every configuration over `ds`, printing as it goes.
pub fn run_all(cfg: &Config, ds: &Dataset) -> Result<Results, Error> {
    let order_views = views(&ds.orders)?;
    let customer_views = views(&ds.customers)?;
    let interp = SagaxSide::new(Tier::Interpreter, &order_views, &customer_views)?;
    let native = SagaxSide::new(Tier::Default, &order_views, &customer_views)?;
    let dfs = cfg
        .thread_configs()
        .into_iter()
        .map(|t| Ok((t, DfSide::new(ds, t)?)))
        .collect::<Result<Vec<_>, Error>>()?;

    report::header(cfg, ds.rows, ds.n_customers);
    let mut res = Results {
        rows: Vec::new(),
        failures: Vec::new(),
    };
    for &q in &cfg.queries {
        let mut reference: Option<Outcome> = None;
        for (t, df) in &dfs {
            let t = *t;
            let mut df_median = None;
            if cfg.explain {
                println!(
                    "-- {} datafusion {t}T physical plan\n{}",
                    q.name(),
                    df_side::explain(&df.plan(q)?)
                );
            }
            let mut record = |engine: &'static str, m: Measured, res: &mut Results| {
                let mut times = m.times;
                times.sort();
                let (min, med) = (times[0], median(&times));
                let speedup = df_median.map(|d: Duration| d.as_secs_f64() / med.as_secs_f64());
                if engine == "datafusion" {
                    df_median = Some(med);
                }
                let reference = *reference.get_or_insert(m.outcomes[0]);
                for o in &m.outcomes {
                    if *o != reference || o.order_violations != 0 {
                        let msg = format!(
                            "FAIL {} {engine} {t}T: rows {} checksum {:016x} order violations {} \
                             vs reference rows {} checksum {:016x}",
                            q.name(),
                            o.rows,
                            o.checksum,
                            o.order_violations,
                            reference.rows,
                            reference.checksum,
                        );
                        println!("{msg}");
                        res.failures.push(msg);
                        break;
                    }
                }
                let row = Row {
                    query: q.name(),
                    engine,
                    threads: t,
                    min,
                    median: med,
                    rows_per_s: ds.rows as f64 / med.as_secs_f64(),
                    speedup,
                    outcome: m.outcomes[0],
                };
                report::progress(&row);
                res.rows.push(row);
            };

            let m = measure(cfg.samples, || df.plan(q), |plan| df.run(q, &plan))?;
            record("datafusion", m, &mut res);

            let m = interp.prepare(q, t).and_then(|prep| {
                let mut st = interp.state(&prep);
                measure(cfg.samples, || Ok(()), |()| interp.run(&prep, &mut st))
            });
            match m {
                Ok(m) => record("sagax interpreter", m, &mut res),
                Err(e) => engine_failed(q.name(), "sagax interpreter", t, &e, &mut res),
            }

            let prep = native.prepare(q, t);
            if let Err(e) = &prep {
                engine_failed(q.name(), "sagax native", t, e, &mut res);
            } else if prep.as_ref().is_ok_and(|p| p.native) {
                let prep = prep?;
                let mut st = native.state(&prep);
                match measure(cfg.samples, || Ok(()), |()| native.run(&prep, &mut st)) {
                    Ok(m) => record("sagax native", m, &mut res),
                    Err(e) => engine_failed(q.name(), "sagax native", t, &e, &mut res),
                }
            } else {
                println!(
                    "{:<8} sagax native         {t:>2}T  no native kernel for this plan; the interpreter row stands for it",
                    q.name()
                );
            }
        }
    }
    report::table(&res.rows);
    Ok(res)
}
