//! DataFusion side: MemTable partitions over the shared pages, one fresh physical plan per
//! iteration, and output consumed into the shared checksum.

use std::sync::Arc;

use datafusion::arrow::array::{Array, AsArray, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Float64Type, Int64Type};
use datafusion::datasource::MemTable;
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream, displayable};
use datafusion::prelude::{SessionConfig, SessionContext};
use futures::StreamExt;
use tokio::runtime::{Builder, Runtime};

use crate::Error;
use crate::checksum::{BatchHasher, Ordered, Outcome};
use crate::config::Query;
use crate::data::{Dataset, customers_schema, orders_schema, page_range};

/// DataFusion's default `batch_size`; sizes the checksum scratch once per consumer task.
const BATCH_ROWS: usize = 8192;

/// A session pinned to `threads` partitions on a runtime with the same number of workers.
pub struct DfSide {
    rt: Runtime,
    ctx: SessionContext,
}

impl DfSide {
    /// Register `orders` and `customers` as `threads` contiguous page partitions each.
    pub fn new(ds: &Dataset, threads: usize) -> Result<Self, Error> {
        let rt = if threads == 1 {
            Builder::new_current_thread().build()?
        } else {
            Builder::new_multi_thread()
                .worker_threads(threads)
                .build()?
        };
        let ctx =
            SessionContext::new_with_config(SessionConfig::new().with_target_partitions(threads));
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

    /// Build a fresh physical plan so no operator state survives between iterations.
    pub fn plan(&self, q: Query) -> Result<Arc<dyn ExecutionPlan>, Error> {
        Ok(self
            .rt
            .block_on(async { self.ctx.sql(q.sql()).await?.create_physical_plan().await })?)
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

/// Indented physical plan text.
pub fn explain(plan: &Arc<dyn ExecutionPlan>) -> String {
    displayable(plan.as_ref()).indent(false).to_string()
}

async fn consume(mut s: SendableRecordBatchStream, ordered: bool) -> Result<Outcome, Error> {
    let mut hasher = BatchHasher::with_capacity(BATCH_ROWS);
    let (mut unordered, mut ord) = (Outcome::default(), Ordered::default());
    while let Some(batch) = s.next().await {
        let batch = batch?;
        fold_batch(&mut hasher, &batch)?;
        if ordered {
            let key = batch
                .column(Query::SORT_KEY_COL)
                .as_primitive_opt::<Float64Type>();
            let key = key.ok_or("sort_key column is not Float64")?;
            ord.add_batch(&hasher, key.values().iter().copied());
        } else {
            unordered.add_unordered(&hasher);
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
