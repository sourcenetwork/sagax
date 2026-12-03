//! SAGAX side: engines, prepared plans, and the per-query multi-thread drivers with their
//! host combine steps. Pages are lent from the shared Arrow buffers via [`views`].

mod plans;
mod sinks;
pub mod views;

use std::ops::Range;

use sagax::{
    CacheConfig, CollectionId, ColumnBufferRef, Engine, LoadMode, ParamValue, PreparedPlan,
    QueryRun, ResumeInput, RowSink, SagaxEngine, StandardDialect, Step, Workspace,
};

use self::plans::Role;
use self::sinks::{CollectSink, HashSink, OrderedSink};
use self::views::{CUSTOMERS, ORDERS, PARTIALS, PageView};
use crate::Error;
use crate::checksum::{Ordered, Outcome, RowHasher};
use crate::config::Query;
use crate::data::page_range;
use crate::merge::Merger;

/// Rows per `resume` step; large enough that a run never yields mid-batch.
const BUDGET: usize = 1 << 40;

/// Which engine configuration to build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// `LoadMode::InterpreterOnly`: native code can never load.
    Interpreter,
    /// Default configuration: kernels compile in the background after the warm-up.
    Default,
}

/// A plan prepared for one query and thread count.
pub struct Prepared {
    q: Query,
    threads: usize,
    main: PreparedPlan,
    fin: Option<PreparedPlan>,
    /// Whether the per-thread plan runs a native kernel (always false for the interpreter tier).
    pub native: bool,
}

/// An engine bound to the shared page views.
pub struct SagaxSide<'a> {
    engine: Engine,
    tier: Tier,
    orders: &'a [PageView<'a>],
    customers: &'a [PageView<'a>],
}

impl<'a> SagaxSide<'a> {
    /// Build an engine that never spills (`soft_spill_budget` raised) over `orders`/`customers`.
    pub fn new(
        tier: Tier,
        orders: &'a [PageView<'a>],
        customers: &'a [PageView<'a>],
    ) -> Result<Self, Error> {
        let mut cache = CacheConfig::memory().max_memory(64 * 1024 * 1024);
        if tier == Tier::Interpreter {
            cache = cache.load_mode(LoadMode::InterpreterOnly);
        }
        let engine = SagaxEngine::builder()
            .catalog(views::catalog())
            .dialect(std::sync::Arc::new(StandardDialect::new()))
            .cache(cache.build()?)
            .soft_spill_budget(usize::MAX / 2)
            .build()?;
        Ok(Self {
            engine,
            tier,
            orders,
            customers,
        })
    }

    /// Prepare the plans of `q` for `threads`. The default tier also runs the native warm-up:
    /// prepare, drain jobs, one untimed full run, drain jobs, then read `has_native_code`.
    pub fn prepare(&self, q: Query, threads: usize) -> Result<Prepared, Error> {
        let mut ws = self.engine.workspace();
        let main = self
            .engine
            .prepare(&mut ws, &plans::bytes(q, Role::Main, threads)?)?;
        let fin = if q == Query::Groupby && threads > 1 {
            let bytes = plans::bytes(q, Role::GroupbyFinal, threads)?;
            Some(self.engine.prepare(&mut ws, &bytes)?)
        } else {
            None
        };
        let mut p = Prepared {
            q,
            threads,
            main,
            fin,
            native: false,
        };
        if self.tier == Tier::Default {
            while self.engine.run_job() {}
            let mut st = self.state(&p);
            self.run(&p, &mut st)?;
            while self.engine.run_job() {}
            p.native = p.main.has_native_code();
        }
        Ok(p)
    }

    /// Preallocated state for repeated runs of `p`: sinks, collectors, merge heap and the
    /// calling thread's workspace. Everything a timed run can reuse is created here.
    pub fn state(&self, p: &Prepared) -> State {
        let t = p.threads;
        let ranges: Vec<_> = (0..t)
            .map(|i| page_range(self.orders.len(), i, t))
            .collect();
        let (ints, floats, cap) = match (p.q, t) {
            (_, 1) | (Query::Filter | Query::Join, _) => (0, 0, 0),
            (Query::Groupby, _) => (2, 1, 1000),
            (Query::Sort, _) => (2, 2, 0),
            (Query::Topk, _) => (2, 2, 50),
        };
        let workers = ranges
            .iter()
            .map(|r| {
                let cap = if p.q == Query::Sort {
                    self.rows_in(r)
                } else {
                    cap
                };
                Worker {
                    hash: HashSink::default(),
                    ordered: OrderedSink::default(),
                    collect: CollectSink::new(ints, floats, if ints == 0 { 0 } else { cap }),
                    err: None,
                }
            })
            .collect();
        State {
            ws: self.engine.workspace(),
            gathered: CollectSink::new(ints, floats, if p.q == Query::Sort { 0 } else { cap * t }),
            fin_hash: HashSink::default(),
            fin_ordered: OrderedSink::default(),
            merger: Merger::new(t),
            ranges,
            workers,
        }
    }

    /// One timed-region run: from run creation to the last row consumed, including thread
    /// spawn and the host combine step.
    pub fn run(&self, p: &Prepared, st: &mut State) -> Result<Outcome, Error> {
        let State {
            ws,
            ranges,
            workers,
            gathered,
            fin_hash,
            fin_ordered,
            merger,
        } = st;
        let t = p.threads;
        let collect = t > 1 && matches!(p.q, Query::Groupby | Query::Sort | Query::Topk);
        let ordered = t == 1 && p.q.ordered();
        for w in workers.iter_mut() {
            w.hash.reset();
            w.ordered.reset();
            w.collect.clear();
            w.err = None;
        }
        let work = |w: &mut Worker, r: &Range<usize>, ws: &mut Workspace| {
            let sink: &mut dyn RowSink = if collect {
                &mut w.collect
            } else if ordered {
                &mut w.ordered
            } else {
                &mut w.hash
            };
            w.err = self.run_range(ws, p, r, sink).err();
        };
        if let ([w], [r]) = (&mut workers[..], &ranges[..]) {
            work(w, r, ws);
        } else {
            std::thread::scope(|s| {
                for (w, r) in workers.iter_mut().zip(ranges.iter()) {
                    let work = &work;
                    s.spawn(move || work(w, r, &mut self.engine.workspace()));
                }
            });
        }
        if let Some(e) = workers.iter_mut().find_map(|w| w.err.take()) {
            return Err(e);
        }

        match (p.q, t) {
            (Query::Sort | Query::Topk, 1) => Ok(workers[0].ordered.outcome()),
            (Query::Sort, _) => {
                let mut ord = Ordered::default();
                merger.merge_desc(
                    t,
                    |r, i| workers[r].collect.floats[1].get(i).copied(),
                    |r, i| {
                        let c = &workers[r].collect;
                        let mut h = RowHasher::default();
                        h.i64(c.ints[0][i]);
                        h.i64(c.ints[1][i]);
                        h.f64(c.floats[0][i]);
                        h.f64(c.floats[1][i]);
                        ord.add_row(h, c.floats[1][i]);
                    },
                );
                Ok(ord.outcome())
            }
            (Query::Topk, _) => {
                gathered.clear();
                workers.iter().for_each(|w| gathered.extend(&w.collect));
                let view = PageView::from_columns(1, buffers(gathered), gathered.rows());
                fin_ordered.reset();
                let feed = [(ORDERS, &[view][..]), (CUSTOMERS, &[][..])];
                self.run_plan(ws, &p.main, plans::params(Query::Topk), &feed, fin_ordered)?;
                Ok(fin_ordered.outcome())
            }
            (Query::Groupby, 2..) => {
                gathered.clear();
                workers.iter().for_each(|w| gathered.extend(&w.collect));
                let view = PageView::from_columns(0, buffers(gathered), gathered.rows());
                fin_hash.reset();
                let fin = p.fin.as_ref().ok_or("group-by final plan missing")?;
                let feed = [(PARTIALS, &[view][..]), (CUSTOMERS, &[][..])];
                self.run_plan(ws, fin, &[], &feed, fin_hash)?;
                Ok(fin_hash.out)
            }
            _ => {
                let mut total = Outcome::default();
                workers.iter().for_each(|w| total.add(w.hash.out));
                Ok(total)
            }
        }
    }

    fn rows_in(&self, r: &Range<usize>) -> usize {
        self.orders[r.clone()].iter().map(|p| p.batch().len).sum()
    }

    fn run_range(
        &self,
        ws: &mut Workspace,
        p: &Prepared,
        r: &Range<usize>,
        sink: &mut dyn RowSink,
    ) -> Result<(), Error> {
        // Every thread serves all customer pages: the build table cannot be shared.
        let feed = [
            (ORDERS, &self.orders[r.clone()]),
            (CUSTOMERS, self.customers),
        ];
        self.run_plan(ws, &p.main, plans::params(p.q), &feed, sink)
    }

    fn run_plan(
        &self,
        ws: &mut Workspace,
        plan: &PreparedPlan,
        params: &[ParamValue<'_>],
        feed: &[(CollectionId, &[PageView<'_>])],
        sink: &mut dyn RowSink,
    ) -> Result<(), Error> {
        let mut plan = plan.clone();
        let mut run = plan.start_in_workspace(ws, params)?;
        drive(&mut run, feed, sink)?;
        run.recycle_into(ws);
        Ok(())
    }
}

/// Per-thread reusable sinks.
struct Worker {
    hash: HashSink,
    ordered: OrderedSink,
    collect: CollectSink,
    err: Option<Error>,
}

/// Reusable run state created by [`SagaxSide::state`].
pub struct State {
    ws: Workspace,
    ranges: Vec<Range<usize>>,
    workers: Vec<Worker>,
    gathered: CollectSink,
    fin_hash: HashSink,
    fin_ordered: OrderedSink,
    merger: Merger,
}

fn drive(
    run: &mut QueryRun,
    feed: &[(CollectionId, &[PageView<'_>])],
    sink: &mut dyn RowSink,
) -> Result<(), Error> {
    let mut input: Option<ResumeInput<'_>> = None;
    loop {
        match run.resume(input.take(), BUDGET, sink)? {
            Step::NeedPage(req) => {
                let pages = feed
                    .iter()
                    .find(|(c, _)| Some(*c) == req.collection)
                    .map(|(_, pages)| *pages)
                    .ok_or("run requested a collection the host does not serve")?;
                input = Some(match pages.get(req.cursor as usize) {
                    Some(page) => ResumeInput::Batch(page.batch()),
                    None => ResumeInput::DecodedRows {
                        rows: Vec::new(),
                        eof: true,
                    },
                });
            }
            Step::Yield => {}
            Step::Done => return Ok(()),
            other => return Err(format!("unexpected step {other:?}").into()),
        }
    }
}

fn buffers(c: &CollectSink) -> impl Iterator<Item = ColumnBufferRef<'_>> {
    c.ints
        .iter()
        .map(|v| ColumnBufferRef::Int64 {
            values: v,
            validity: &[],
        })
        .chain(c.floats.iter().map(|v| ColumnBufferRef::Float64 {
            values: v,
            validity: &[],
        }))
}
