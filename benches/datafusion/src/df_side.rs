//! DataFusion side: MemTable partitions over the shared pages, one fresh physical plan per
//! iteration (per request for the request rows), and output consumed into the shared checksum.

use std::sync::Arc;

use datafusion::arrow::array::{Array, AsArray, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Float64Type, Int64Type};
use datafusion::common::stats::Precision;
use datafusion::datasource::MemTable;
use datafusion::execution::SessionStateBuilder;
use datafusion::physical_expr_common::metrics::MetricValue;
use datafusion::physical_optimizer::optimizer::PhysicalOptimizer;
use datafusion::physical_plan::filter::FilterExec;
use datafusion::physical_plan::joins::HashJoinExec;
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream, displayable};
use datafusion::physical_plan::{StatisticsArgs, StatisticsContext};
use datafusion::prelude::{SessionConfig, SessionContext};
use futures::StreamExt;
use tokio::runtime::{Builder, Runtime};

use crate::Error;
use crate::checksum::{BatchHasher, Ordered, Outcome};
use crate::config::Query;
use crate::data::{Dataset, customers_schema, orders_schema, page_range};

/// DataFusion's default `batch_size`; sizes the checksum scratch once per consumer task.
const BATCH_ROWS: usize = 8192;

/// Engine label of the join row measured with DataFusion's defaults.
pub const DEFAULT_LABEL: &str = "datafusion";
/// Engine label of the join row measured with the direct array lookup switched off.
pub const HASH_TABLE_LABEL: &str = "datafusion (hash table)";

/// Metric a `HashJoinExec` counts when its build side became a direct array lookup.
const ARRAY_LOOKUP_METRIC: &str = "array_map_created_count";

/// Session settings that differ from DataFusion's defaults.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tuning {
    /// Probe a hash table even when the build keys are dense. The array lookup is skipped when
    /// the key range is at least `perfect_hash_join_small_build_threshold` and the density is at
    /// most `perfect_hash_join_min_key_density`; 0 and `f64::MAX` make both hold for any input.
    pub hash_table_join: bool,
    /// Drop the `join_selection` physical rule, which swaps join inputs by table statistics.
    pub no_join_selection: bool,
}

/// A session pinned to `threads` partitions on a runtime with the same number of workers.
pub struct DfSide {
    rt: Runtime,
    ctx: SessionContext,
}

impl DfSide {
    /// Register `orders` and `customers` as `threads` contiguous page partitions each.
    pub fn new(ds: &Dataset, threads: usize) -> Result<Self, Error> {
        Self::with_tuning(ds, threads, Tuning::default())
    }

    /// [`DfSide::new`] with the session settings of `tuning`.
    pub fn with_tuning(ds: &Dataset, threads: usize, tuning: Tuning) -> Result<Self, Error> {
        let rt = if threads == 1 {
            Builder::new_current_thread().build()?
        } else {
            Builder::new_multi_thread()
                .worker_threads(threads)
                .build()?
        };
        let mut config = SessionConfig::new().with_target_partitions(threads);
        if tuning.hash_table_join {
            let exec = &mut config.options_mut().execution;
            exec.perfect_hash_join_small_build_threshold = 0;
            exec.perfect_hash_join_min_key_density = f64::MAX;
        }
        let mut state = SessionStateBuilder::new()
            .with_config(config)
            .with_default_features();
        if tuning.no_join_selection {
            state = state.with_physical_optimizer_rules(
                PhysicalOptimizer::new()
                    .rules
                    .into_iter()
                    .filter(|r| r.name() != "join_selection")
                    .collect(),
            );
        }
        let ctx = SessionContext::new_with_state(state.build());
        for (name, schema, pages) in [
            ("orders", orders_schema(), &ds.orders),
            ("customers", customers_schema(), &ds.customers),
        ] {
            let parts = (0..threads)
                .map(|t| pages[page_range(pages.len(), t, threads)].to_vec())
                .collect();
            ctx.register_table(name, Arc::new(MemTable::try_new(schema, parts)?))?;
        }
        Ok(Self { rt, ctx })
    }

    async fn physical(&self, sql: &str) -> Result<Arc<dyn ExecutionPlan>, Error> {
        Ok(self.ctx.sql(sql).await?.create_physical_plan().await?)
    }

    /// Build a fresh physical plan so no operator state survives between iterations.
    pub fn plan(&self, q: Query) -> Result<Arc<dyn ExecutionPlan>, Error> {
        self.rt.block_on(self.physical(q.sql()))
    }

    /// One fresh physical plan per request of `keys`, with the checksum scratch their consumer
    /// reuses: the untimed setup of one sample of a request row.
    pub fn request_plans(&self, q: Query, keys: &[String]) -> Result<RequestPlans, Error> {
        let plans = self.rt.block_on(async {
            let mut plans = Vec::with_capacity(keys.len());
            for key in keys {
                plans.push(self.physical(&q.request_sql(key)).await?);
            }
            Ok::<_, Error>(plans)
        })?;
        Ok(RequestPlans {
            plans,
            hasher: BatchHasher::with_capacity(BATCH_ROWS),
        })
    }

    /// Execute the plans of one sample one after another inside a single runtime entry (one
    /// partition, so each stream is consumed directly with no task per request), folding every
    /// output row into the shared checksum. Each request is checked on its own, then added.
    pub fn run_requests(&self, q: Query, rp: &mut RequestPlans) -> Result<Outcome, Error> {
        let tc = self.ctx.task_ctx();
        let RequestPlans { plans, hasher } = rp;
        self.rt.block_on(async {
            let mut total = Outcome::default();
            for plan in plans.iter() {
                let parts = plan.properties().output_partitioning().partition_count();
                if parts != 1 {
                    return Err(Error::from(format!(
                        "request plan has {parts} output partitions, expected 1"
                    )));
                }
                let stream = plan.execute(0, Arc::clone(&tc))?;
                total.add(consume_with(hasher, stream, q.ordered()).await?);
            }
            Ok::<_, Error>(total)
        })
    }

    /// Execute `plan` and fold every output batch into the shared checksum.
    pub fn run(&self, q: Query, plan: &Arc<dyn ExecutionPlan>) -> Result<Outcome, Error> {
        let parts = plan.properties().output_partitioning().partition_count();
        let tc = self.ctx.task_ctx();
        self.rt.block_on(async {
            if q.ordered() {
                if parts != 1 {
                    return Err(
                        format!("ordered plan has {parts} output partitions, expected 1").into(),
                    );
                }
                return consume(plan.execute(0, tc)?, true).await;
            }
            let tasks = (0..parts)
                .map(|p| {
                    Ok(tokio::spawn(consume(
                        plan.execute(p, Arc::clone(&tc))?,
                        false,
                    )))
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let mut total = Outcome::default();
            for t in tasks {
                total.add(t.await??);
            }
            Ok(total)
        })
    }
}

/// Plans of one sample of a request row, see [`DfSide::request_plans`].
pub struct RequestPlans {
    /// One plan per request, each to be executed once.
    pub plans: Vec<Arc<dyn ExecutionPlan>>,
    hasher: BatchHasher,
}

/// Fail unless `plan` (executed once) reads the whole collection of `rows` rows: no node that
/// answers without reading (`PlaceholderRowExec`, `EmptyExec`), exactly one leaf and it is the
/// memory source, with no limit pushed into it and an exact row statistic equal to `rows`. The
/// memory source records no row metric, so the measured part is the input count of a `FilterExec`
/// parent (its `selectivity` ratio total) and top-k plans are checked structurally only.
pub fn check_full_scan(plan: &Arc<dyn ExecutionPlan>, rows: usize) -> Result<(), Error> {
    let mut leaves = 0;
    let mut stack = vec![(plan, None::<&Arc<dyn ExecutionPlan>>)];
    while let Some((p, parent)) = stack.pop() {
        if matches!(p.name(), "PlaceholderRowExec" | "EmptyExec") {
            return Err("DataFusion answered a request without reading the collection".into());
        }
        let children = p.children();
        if children.is_empty() {
            leaves += 1;
            check_source(p, parent, rows)?;
        }
        stack.extend(children.into_iter().map(|c| (c, Some(p))));
    }
    if leaves == 1 {
        Ok(())
    } else {
        Err(format!("a request plan has {leaves} sources, expected 1").into())
    }
}

fn check_source(
    leaf: &Arc<dyn ExecutionPlan>,
    parent: Option<&Arc<dyn ExecutionPlan>>,
    rows: usize,
) -> Result<(), Error> {
    if leaf.name() != "DataSourceExec" || leaf.fetch().is_some() {
        return Err("DataFusion's source is not an unlimited memory scan of the collection".into());
    }
    match StatisticsContext::new()
        .compute(leaf.as_ref(), &StatisticsArgs::new())?
        .num_rows
    {
        Precision::Exact(n) if n == rows => {}
        _ => {
            return Err(
                "DataFusion's source does not report the exact collection size, so a full scan cannot be confirmed"
                    .into(),
            );
        }
    }
    let Some(filter) = parent.filter(|p| p.downcast_ref::<FilterExec>().is_some()) else {
        return Ok(());
    };
    let input = filter.metrics().and_then(|m| {
        m.iter().find_map(|m| match m.value() {
            MetricValue::Ratio {
                name,
                ratio_metrics,
            } if name == "selectivity" => Some(ratio_metrics.total()),
            _ => None,
        })
    });
    match input {
        Some(n) if n == rows => Ok(()),
        Some(n) => Err(format!(
            "DataFusion's filter read {n} of {rows} rows in one request, so the request is not a full scan"
        )
        .into()),
        None => Err("DataFusion's filter reports no input row count, so a full scan cannot be confirmed".into()),
    }
}

/// Every `HashJoinExec` of `plan`, parents before children.
pub fn hash_joins(plan: &Arc<dyn ExecutionPlan>) -> Vec<&HashJoinExec> {
    let mut found = Vec::new();
    let mut stack = vec![plan];
    while let Some(p) = stack.pop() {
        found.extend(p.downcast_ref::<HashJoinExec>());
        stack.extend(p.children());
    }
    found
}

/// How many hash joins of an executed `plan` replaced their hash table by a direct array lookup.
pub fn array_lookups(plan: &Arc<dyn ExecutionPlan>) -> usize {
    hash_joins(plan)
        .into_iter()
        .filter_map(|j| j.metrics()?.sum_by_name(ARRAY_LOOKUP_METRIC))
        .map(|m| m.as_usize())
        .sum()
}

/// Indented physical plan text.
pub fn explain(plan: &Arc<dyn ExecutionPlan>) -> String {
    displayable(plan.as_ref()).indent(false).to_string()
}

async fn consume(s: SendableRecordBatchStream, ordered: bool) -> Result<Outcome, Error> {
    let mut hasher = BatchHasher::with_capacity(BATCH_ROWS);
    consume_with(&mut hasher, s, ordered).await
}

async fn consume_with(
    hasher: &mut BatchHasher,
    mut s: SendableRecordBatchStream,
    ordered: bool,
) -> Result<Outcome, Error> {
    let (mut unordered, mut ord) = (Outcome::default(), Ordered::default());
    while let Some(batch) = s.next().await {
        let batch = batch?;
        fold_batch(hasher, &batch)?;
        if ordered {
            let key = batch
                .column(Query::SORT_KEY_COL)
                .as_primitive_opt::<Float64Type>();
            let key = key.ok_or("sort_key column is not Float64")?;
            ord.add_batch(hasher, key.values().iter().copied());
        } else {
            unordered.add_unordered(hasher);
        }
    }
    Ok(if ordered { ord.outcome() } else { unordered })
}

fn fold_batch(h: &mut BatchHasher, batch: &RecordBatch) -> Result<(), Error> {
    h.begin(batch.num_rows());
    for col in batch.columns() {
        if col.null_count() != 0 {
            return Err("unexpected NULL in output".into());
        }
        match col.data_type() {
            DataType::Int64 => h.i64s(col.as_primitive::<Int64Type>().values().iter().copied()),
            DataType::Float64 => h.f64s(col.as_primitive::<Float64Type>().values().iter().copied()),
            DataType::Utf8 => {
                let a = col.as_string::<i32>();
                h.strs((0..a.len()).map(|i| a.value(i).as_bytes()));
            }
            DataType::Utf8View => {
                let a = col.as_string_view();
                h.strs((0..a.len()).map(|i| a.value(i).as_bytes()));
            }
            other => return Err(format!("unsupported output column type {other}").into()),
        }
    }
    Ok(())
}
