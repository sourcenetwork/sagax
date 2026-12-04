//! SAGAX side: engines, prepared plans, and the per-query multi-thread drivers (a persistent
//! worker pool per prepared plan) with their host combine steps. Pages are lent from the
//! shared Arrow buffers via [`views`].

mod plans;
mod sinks;
pub mod views;

use std::ops::Range;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};

use sagax::{
    CacheConfig, CheckedBatch, CollectionId, ColumnBufferRef, Engine, LoadMode, ParamValue,
    PreparedPlan, QueryRun, ResumeInput, RowSink, SagaxEngine, StandardDialect, Step, Workspace,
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

const LOST: &str = "a SAGAX worker thread stopped before the run finished";

/// Which engine configuration to build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    /// `LoadMode::InterpreterOnly`: native code can never load.
    Interpreter,
    /// Default configuration: kernels compile in the background after the warm-up.
    Default,
}

/// A plan prepared for one query and thread count.
pub struct Prepared<'e> {
    q: Query,
    threads: usize,
    main: PreparedPlan<'e>,
    fin: Option<PreparedPlan<'e>>,
    /// Whether a native kernel was compiled for the per-thread plan (always false for the
    /// interpreter tier). The public API cannot say whether it executes on this input path.
    pub jit_loaded: bool,
}

/// An engine bound to the shared page views.
pub struct SagaxSide<'a> {
    engine: Engine,
    tier: Tier,
    orders: &'a [PageView<'a>],
    customers: &'a [PageView<'a>],
    /// The same pages, each checked once when the side is built.
    orders_checked: Vec<CheckedBatch<'a>>,
    customers_checked: Vec<CheckedBatch<'a>>,
}

/// The pages one collection is served from.
#[derive(Clone, Copy)]
enum Pages<'a> {
    /// Pages the driver checks itself (built during a run).
    Views(&'a [PageView<'a>]),
    /// Pages checked once before any run.
    Checked(&'a [CheckedBatch<'a>]),
}

impl<'a> Pages<'a> {
    /// Page `i` as the input of a resume call.
    fn input(self, i: usize) -> Option<ResumeInput<'a>> {
        match self {
            Self::Views(p) => p.get(i).map(|v| ResumeInput::Batch(v.batch())),
            Self::Checked(p) => p.get(i).copied().map(ResumeInput::CheckedBatch),
        }
    }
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
        let check = |pages: &'a [PageView<'a>]| -> Result<Vec<_>, Error> {
            pages.iter().map(PageView::checked).collect()
        };
        Ok(Self {
            engine,
            tier,
            orders,
            customers,
            orders_checked: check(orders)?,
            customers_checked: check(customers)?,
        })
    }

    /// Prepare the plans of `q` for `threads`. The default tier also runs the native warm-up:
    /// prepare, drain jobs, one untimed full run, drain jobs, then read `has_native_code`.
    pub fn prepare(&self, q: Query, threads: usize) -> Result<Prepared<'_>, Error> {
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
            jit_loaded: false,
        };
        if self.tier == Tier::Default {
            while self.engine.run_job() {}
            self.session(&p, |s| s.run())?;
            while self.engine.run_job() {}
            p.jit_loaded = p.main.has_native_code();
        }
        Ok(p)
    }

    /// Run `f` with a [`Session`] of `p`: sinks, collectors, merge heap and, for more than one
    /// thread, a pool of persistent workers, all created here and torn down when `f` returns.
    pub fn session<R>(&self, p: &Prepared<'_>, f: impl FnOnce(&mut Session<'_, 'a>) -> R) -> R {
        let st = self.state(p);
        let mode = Mode::of(p);
        std::thread::scope(|s| {
            let pool = (p.threads > 1).then(|| {
                let mut pool = Pool {
                    cmd: Vec::with_capacity(p.threads),
                    done: Vec::with_capacity(p.threads),
                };
                for r in &st.ranges {
                    // Capacity 1 is the preallocated array channel: sends never allocate.
                    let ((ctx, crx), (dtx, drx)) = (sync_channel(1), sync_channel(1));
                    let r = r.clone();
                    s.spawn(move || self.worker_loop(p, &r, mode, &crx, &dtx));
                    pool.cmd.push(ctx);
                    pool.done.push(drx);
                }
                pool
            });
            f(&mut Session {
                side: self,
                p,
                st,
                pool,
            })
        })
    }

    /// Body of one pool thread. The workspace is `!Send`, so it is created here and lives as
    /// long as the pool; the worker's sinks arrive by message and go back with the result.
    fn worker_loop(
        &self,
        p: &Prepared<'_>,
        r: &Range<usize>,
        mode: Mode,
        rx: &Receiver<Worker>,
        tx: &SyncSender<Worker>,
    ) {
        let mut ws = self.engine.workspace();
        while let Ok(mut w) = rx.recv() {
            w.run(self, p, r, &mut ws, mode);
            if tx.send(w).is_err() {
                break;
            }
        }
    }

    fn state(&self, p: &Prepared<'_>) -> State {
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
                Some(Worker {
                    hash: HashSink::default(),
                    ordered: OrderedSink::default(),
                    collect: CollectSink::new(ints, floats, if ints == 0 { 0 } else { cap }),
                    err: None,
                })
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

    fn rows_in(&self, r: &Range<usize>) -> usize {
        self.orders[r.clone()].iter().map(|p| p.batch().len).sum()
    }

    fn run_range(
        &self,
        ws: &mut Workspace,
        p: &Prepared<'_>,
        r: &Range<usize>,
        sink: &mut dyn RowSink,
    ) -> Result<(), Error> {
        // Every thread serves all customer pages: the build table cannot be shared.
        let feed = [
            (ORDERS, Pages::Checked(&self.orders_checked[r.clone()])),
            (CUSTOMERS, Pages::Checked(&self.customers_checked)),
        ];
        self.run_plan(ws, &p.main, plans::params(p.q), &feed, sink)
    }

    fn run_plan(
        &self,
        ws: &mut Workspace,
        plan: &PreparedPlan<'_>,
        params: &[ParamValue<'_>],
        feed: &[(CollectionId, Pages<'_>)],
        sink: &mut dyn RowSink,
    ) -> Result<(), Error> {
        let plan = plan.clone();
        let mut run = plan.start_in_workspace(ws, params)?;
        drive(&mut run, feed, sink)?;
        run.recycle_into(ws);
        Ok(())
    }
}

/// Which sink a per-thread run feeds.
#[derive(Clone, Copy)]
enum Mode {
    /// Order-insensitive checksum.
    Hash,
    /// Position-weighted checksum (one thread, ordered query).
    Ordered,
    /// Typed columns for the host combine step (several threads).
    Collect,
}

impl Mode {
    fn of(p: &Prepared<'_>) -> Self {
        if p.threads > 1 && matches!(p.q, Query::Groupby | Query::Sort | Query::Topk) {
            Mode::Collect
        } else if p.threads == 1 && p.q.ordered() {
            Mode::Ordered
        } else {
            Mode::Hash
        }
    }
}

/// Per-thread reusable sinks. A worker is owned by its pool thread while a run is in flight
/// (moved there and back by message), so nothing written per row is shared between threads.
struct Worker {
    hash: HashSink,
    ordered: OrderedSink,
    collect: CollectSink,
    err: Option<Error>,
}

impl Worker {
    fn run(
        &mut self,
        side: &SagaxSide<'_>,
        p: &Prepared<'_>,
        r: &Range<usize>,
        ws: &mut Workspace,
        mode: Mode,
    ) {
        self.hash.reset();
        self.ordered.reset();
        self.collect.clear();
        let sink: &mut dyn RowSink = match mode {
            Mode::Hash => &mut self.hash,
            Mode::Ordered => &mut self.ordered,
            Mode::Collect => &mut self.collect,
        };
        self.err = side.run_range(ws, p, r, sink).err();
    }
}

/// Command and result channels of the persistent workers, one pair per thread.
struct Pool {
    cmd: Vec<SyncSender<Worker>>,
    done: Vec<Receiver<Worker>>,
}

/// Reusable run state created by [`SagaxSide::state`].
struct State {
    ws: Workspace,
    ranges: Vec<Range<usize>>,
    /// `None` only while a worker is out on a run (or lost).
    workers: Vec<Option<Worker>>,
    gathered: CollectSink,
    fin_hash: HashSink,
    fin_ordered: OrderedSink,
    merger: Merger,
}

/// Repeated runs of one prepared plan over the shared pages.
pub struct Session<'s, 'a> {
    side: &'s SagaxSide<'a>,
    p: &'s Prepared<'s>,
    st: State,
    pool: Option<Pool>,
}

impl Session<'_, '_> {
    /// One timed-region run: from the start messages to the last row consumed, including the
    /// host combine step. Allocation-free on the bench side once warmed.
    pub fn run(&mut self) -> Result<Outcome, Error> {
        let Self { side, p, st, pool } = self;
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
        if let Some(pool) = pool {
            for (slot, tx) in workers.iter_mut().zip(&pool.cmd) {
                tx.send(slot.take().ok_or(LOST)?).map_err(|_| LOST)?;
            }
            for (slot, rx) in workers.iter_mut().zip(&pool.done) {
                *slot = Some(rx.recv().map_err(|_| LOST)?);
            }
        } else {
            let w = workers[0].as_mut().ok_or(LOST)?;
            w.run(side, p, &ranges[0], ws, Mode::of(p));
        }
        if let Some(e) = workers.iter_mut().flatten().find_map(|w| w.err.take()) {
            return Err(e);
        }

        match (p.q, t) {
            (Query::Sort | Query::Topk, 1) => workers[0]
                .as_ref()
                .map(|w| w.ordered.outcome())
                .ok_or_else(|| LOST.into()),
            (Query::Sort, _) => {
                let runs = &workers[..];
                let mut ord = Ordered::default();
                merger.merge_desc(
                    t,
                    |r, i| runs[r].as_ref()?.collect.floats[1].get(i).copied(),
                    |r, i| {
                        let Some(w) = runs[r].as_ref() else { return };
                        let c = &w.collect;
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
                workers
                    .iter()
                    .flatten()
                    .for_each(|w| gathered.extend(&w.collect));
                let view = PageView::from_columns(1, buffers(gathered), gathered.rows());
                fin_ordered.reset();
                let feed = [
                    (ORDERS, Pages::Views(&[view])),
                    (CUSTOMERS, Pages::Views(&[])),
                ];
                side.run_plan(ws, &p.main, plans::params(Query::Topk), &feed, fin_ordered)?;
                Ok(fin_ordered.outcome())
            }
            (Query::Groupby, 2..) => {
                gathered.clear();
                workers
                    .iter()
                    .flatten()
                    .for_each(|w| gathered.extend(&w.collect));
                let view = PageView::from_columns(0, buffers(gathered), gathered.rows());
                fin_hash.reset();
                let fin = p.fin.as_ref().ok_or("group-by final plan missing")?;
                let feed = [
                    (PARTIALS, Pages::Views(&[view])),
                    (CUSTOMERS, Pages::Views(&[])),
                ];
                side.run_plan(ws, fin, &[], &feed, fin_hash)?;
                Ok(fin_hash.out)
            }
            _ => {
                let mut total = Outcome::default();
                workers.iter().flatten().for_each(|w| total.add(w.hash.out));
                Ok(total)
            }
        }
    }
}

fn drive(
    run: &mut QueryRun,
    feed: &[(CollectionId, Pages<'_>)],
    sink: &mut dyn RowSink,
) -> Result<(), Error> {
    // The batch stays with the host and is passed on every call until the next request.
    let mut current: Option<(Pages<'_>, usize)> = None;
    let mut answer: Option<ResumeInput<'_>> = None;
    loop {
        let input = answer
            .take()
            .or_else(|| current.and_then(|(p, i)| p.input(i)));
        match run.resume(input, BUDGET, sink)? {
            Step::NeedPage(req) => {
                let pages = feed
                    .iter()
                    .find(|(c, _)| Some(*c) == req.collection)
                    .map(|(_, pages)| *pages)
                    .ok_or("run requested a collection the host does not serve")?;
                let at = req.cursor as usize;
                match pages.input(at) {
                    Some(_) => current = Some((pages, at)),
                    None => {
                        current = None;
                        answer = Some(ResumeInput::DecodedRows {
                            rows: Vec::new(),
                            eof: true,
                        });
                    }
                }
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
