//! Orchestration: one warm-up run (which also validates) then timed samples per configuration,
//! with every output compared to the reference of its query (the first configuration that ran,
//! unless the caller supplies one). Every attempted configuration is a row, ok or not.

use std::time::{Duration, Instant};

use crate::Error;
use crate::checksum::Outcome;
use crate::config::{Config, Query};
use crate::data::Dataset;
use crate::df_side::{self, DEFAULT_LABEL, DfSide, HASH_TABLE_LABEL, Tuning};
use crate::report::{self, Row, Status, Timing};
use crate::sagax_side::views::views;
use crate::sagax_side::{SagaxSide, Tier};

/// Everything measured, plus the failures seen.
pub struct Results {
    /// Every attempted configuration, in report order.
    pub rows: Vec<Row>,
    /// One line per row that is not `ok`.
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

/// One sentence for a table cell: whitespace collapsed, no column separators.
fn plain(e: &Error) -> String {
    e.to_string()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace('|', "/")
}

/// Rows of one `(query, thread count)` pair, validated against one reference.
struct Group<'a> {
    q: Query,
    threads: usize,
    orders: usize,
    reference: &'a mut Option<Outcome>,
    df_median: Option<Duration>,
    res: &'a mut Results,
}

impl Group<'_> {
    fn record(&mut self, engine: &'static str, m: Result<Measured, Error>) {
        let (q, t) = (self.q.name(), self.threads);
        let mut row = Row {
            query: q,
            engine,
            threads: t,
            status: Status::Ok,
            timing: None,
            ratio: None,
            outcome: None,
        };
        match m {
            Err(e) => row.status = Status::Error(plain(&e)),
            Ok(m) => {
                let mut times = m.times;
                times.sort();
                let median = times[times.len() / 2];
                row.timing = Some(Timing {
                    min: times[0],
                    median,
                    max: times[times.len() - 1],
                    rows_per_s: self.orders as f64 / median.as_secs_f64(),
                });
                row.outcome = Some(m.outcomes[0]);
                let reference = *self.reference.get_or_insert(m.outcomes[0]);
                if let Some(o) = m
                    .outcomes
                    .iter()
                    .find(|o| **o != reference || o.order_violations != 0)
                {
                    row.status = Status::Mismatch;
                    self.res.failures.push(format!(
                        "FAIL {q} {engine} {t}T: rows {} checksum {:016x} order violations {} \
                         vs reference rows {} checksum {:016x}",
                        o.rows, o.checksum, o.order_violations, reference.rows, reference.checksum,
                    ));
                } else if engine == DEFAULT_LABEL {
                    self.df_median = Some(median);
                } else {
                    row.ratio = self
                        .df_median
                        .map(|d| d.as_secs_f64() / median.as_secs_f64());
                }
            }
        }
        if let Status::Error(e) = &row.status {
            self.res
                .failures
                .push(format!("FAIL {q} {engine} {t}T: {e}"));
        }
        report::progress(&row);
        self.res.rows.push(row);
    }
}

/// Run every selected query in every configuration over `ds`, printing as it goes.
pub fn run_all(cfg: &Config, ds: &Dataset) -> Result<Results, Error> {
    run_against(cfg, ds, |_| None)
}

/// [`run_all`] with a known-good answer per query in place of the first configuration's.
pub fn run_against(
    cfg: &Config,
    ds: &Dataset,
    expected: impl Fn(Query) -> Option<Outcome>,
) -> Result<Results, Error> {
    let order_views = views(&ds.orders)?;
    let customer_views = views(&ds.customers)?;
    let interp = SagaxSide::new(Tier::Interpreter, &order_views, &customer_views)?;
    let jit = SagaxSide::new(Tier::Default, &order_views, &customer_views)?;
    let dfs = cfg
        .thread_configs()
        .into_iter()
        .map(|t| {
            let hash_table = cfg.queries.contains(&Query::Join).then(|| {
                let tuning = Tuning {
                    hash_table_join: true,
                    ..Tuning::default()
                };
                DfSide::with_tuning(ds, t, tuning)
            });
            Ok((t, DfSide::new(ds, t)?, hash_table.transpose()?))
        })
        .collect::<Result<Vec<_>, Error>>()?;

    report::header(cfg, ds.rows, ds.n_customers);
    let mut res = Results {
        rows: Vec::new(),
        failures: Vec::new(),
    };
    for &q in &cfg.queries {
        let mut reference = expected(q);
        for (t, df, df_hash) in &dfs {
            let t = *t;
            let mut g = Group {
                q,
                threads: t,
                orders: ds.rows,
                reference: &mut reference,
                df_median: None,
                res: &mut res,
            };
            // The plan actually used is on record next to the numbers (join mode, partitioning).
            let mut sides = vec![(DEFAULT_LABEL, df)];
            if let Some(h) = df_hash.as_ref().filter(|_| q == Query::Join) {
                sides.push((HASH_TABLE_LABEL, h));
            }
            for (label, side) in sides {
                let m = side.plan(q).and_then(|plan| {
                    println!(
                        "-- {} {label} {t}T physical plan\n{}",
                        q.name(),
                        df_side::explain(&plan)
                    );
                    measure(cfg.samples, || side.plan(q), |plan| side.run(q, &plan))
                });
                g.record(label, m);
            }

            let m = interp.prepare(q, t).and_then(|prep| {
                interp.session(&prep, |s| measure(cfg.samples, || Ok(()), |()| s.run()))
            });
            g.record("sagax interp", m);

            match jit.prepare(q, t) {
                Ok(prep) if !prep.jit_loaded => println!(
                    "{:<8} sagax jit-loaded        {t:>2}T  no kernel compiled for this plan; the interp row stands for it",
                    q.name()
                ),
                Ok(prep) => {
                    let m = jit.session(&prep, |s| measure(cfg.samples, || Ok(()), |()| s.run()));
                    g.record("sagax jit-loaded", m);
                }
                Err(e) => g.record("sagax jit-loaded", Err(e)),
            }
        }
    }
    report::table(&res.rows);
    Ok(res)
}
