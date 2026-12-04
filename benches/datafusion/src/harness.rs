//! Orchestration: one warm-up run (which also validates) then timed samples per configuration,
//! with every output compared to the reference of its query (the first configuration that ran,
//! unless the caller supplies one). Every attempted configuration is a row, ok or not.

use std::time::{Duration, Instant};

use crate::Error;
use crate::checksum::Outcome;
use crate::config::{Config, POINT_STRIDE, Query};
use crate::data::Dataset;
use crate::df_side::{self, DEFAULT_LABEL, DfSide, HASH_TABLE_LABEL, Tuning};
use crate::report::{self, Row, Status, Timing};
use crate::sagax_side::views::{PageView, views};
use crate::sagax_side::{Prepared, SagaxSide, Tier};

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
    /// Rows of the collection the query reads.
    orders: usize,
    /// Requests per sample, for a request row.
    requests: Option<usize>,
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
                    rows_per_s: (self.orders * self.requests.unwrap_or(1)) as f64
                        / median.as_secs_f64(),
                    per_request: self.requests.map(|n| median.div_f64(n as f64)),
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
    for &q in cfg.queries.iter().filter(|q| !q.is_request()) {
        let mut reference = expected(q);
        for (t, df, df_hash) in &dfs {
            let t = *t;
            let mut g = Group {
                q,
                threads: t,
                orders: ds.rows,
                requests: None,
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
                Ok(prep) if !prep.jit_loaded => no_kernel(q, t),
                Ok(prep) => {
                    let m = jit.session(&prep, |s| measure(cfg.samples, || Ok(()), |()| s.run()));
                    g.record("sagax jit-loaded", m);
                }
                Err(e) => g.record("sagax jit-loaded", Err(e)),
            }
        }
    }
    let customers = views(&ds.customers)?;
    request_rows(cfg, ds, &customers, &expected, &mut res)?;
    report::table(&res.rows);
    Ok(res)
}

fn no_kernel(q: Query, t: usize) {
    println!(
        "{:<8} sagax jit-loaded        {t:>2}T  no kernel compiled for this plan; the interp row stands for it",
        q.name()
    );
}

/// The id each request of `q` asks for over the collection `small` (empty for requests that
/// carry none): `req_one` asks for the one row, `req_point` for row `(i * POINT_STRIDE) % rows`.
fn request_keys(q: Query, small: &Dataset, requests: usize) -> Result<Vec<String>, Error> {
    let id = |row: usize| small.id(row).ok_or("request key is past the collection");
    Ok(match q {
        Query::ReqOne => vec![id(0)?; requests],
        Query::ReqPoint => (0..requests)
            .map(|i| id(i * POINT_STRIDE % small.rows).map_err(Error::from))
            .collect::<Result<_, _>>()?,
        _ => vec![String::new(); requests],
    })
}

/// The request rows of the selected queries, one thread each: `docs` is the first
/// `request_rows` rows of `orders`, `one` its first row, both sharing the main buffers.
fn request_rows(
    cfg: &Config,
    ds: &Dataset,
    customers: &[PageView<'_>],
    expected: &impl Fn(Query) -> Option<Outcome>,
    res: &mut Results,
) -> Result<(), Error> {
    if !cfg.queries.iter().any(|q| q.is_request()) {
        return Ok(());
    }
    let (docs, one) = (ds.head(cfg.request_rows), ds.head(1));
    let (docs_views, one_views) = (views(&docs.orders)?, views(&one.orders)?);
    for &q in cfg.queries.iter().filter(|q| q.is_request()) {
        let (small, small_views) = if q == Query::ReqOne {
            (&one, &one_views)
        } else {
            (&docs, &docs_views)
        };
        let keys = request_keys(q, small, cfg.requests)?;
        let df = DfSide::new(small, 1)?;
        let interp = SagaxSide::new(Tier::Interpreter, small_views, customers)?;
        let jit = SagaxSide::new(Tier::Default, small_views, customers)?;
        let mut reference = expected(q);
        let mut g = Group {
            q,
            threads: 1,
            orders: small.rows,
            requests: Some(cfg.requests),
            reference: &mut reference,
            df_median: None,
            res,
        };
        g.record(DEFAULT_LABEL, df_requests(cfg, &df, q, &keys, small.rows));

        let run = |side: &SagaxSide<'_>, p: &Prepared<'_>| {
            sagax_requests(cfg, side, p, &keys, small.rows)
        };
        g.record(
            "sagax interp",
            interp
                .prepare_request(q, &keys)
                .and_then(|p| run(&interp, &p)),
        );
        match jit.prepare_request(q, &keys) {
            Ok(p) if !p.jit_loaded => no_kernel(q, 1),
            Ok(p) => g.record("sagax jit-loaded", run(&jit, &p)),
            Err(e) => g.record("sagax jit-loaded", Err(e)),
        }
    }
    Ok(())
}

/// DataFusion side of a request row. One untimed sample is executed first and its plans are
/// checked for a full scan (each plan was executed exactly once); then the timed samples.
fn df_requests(
    cfg: &Config,
    df: &DfSide,
    q: Query,
    keys: &[String],
    rows: usize,
) -> Result<Measured, Error> {
    let mut first = df.request_plans(q, keys)?;
    if let Some(plan) = first.plans.first() {
        println!(
            "-- {} {DEFAULT_LABEL} 1T physical plan\n{}",
            q.name(),
            df_side::explain(plan)
        );
    }
    df.run_requests(q, &mut first)?;
    first
        .plans
        .iter()
        .try_for_each(|p| df_side::check_full_scan(p, rows))?;
    measure(
        cfg.samples,
        || df.request_plans(q, keys),
        |mut rp| df.run_requests(q, &mut rp),
    )
}

/// SAGAX side of a request row: confirm from the run statistics that one request read every
/// row of the collection, then the timed samples.
fn sagax_requests(
    cfg: &Config,
    side: &SagaxSide<'_>,
    p: &Prepared<'_>,
    keys: &[String],
    rows: usize,
) -> Result<Measured, Error> {
    let mut s = side.requests(p, keys);
    let read = s.rows_scanned()?;
    if read != rows as u64 {
        return Err(format!(
            "SAGAX read {read} of {rows} rows in one request, so the request is not a full scan"
        )
        .into());
    }
    measure(cfg.samples, || Ok(()), |()| s.run(cfg.requests))
}
