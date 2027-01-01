//! Per-program chunk pools: every chunk a pipeline works on lives in one slot for the whole run.
//!
//! Rule P1: a chunk is never moved out of its slot by a stage; stages borrow slot pairs.
//! Rule P2: a pooled column is only cleared, resized, swapped with another pooled column of the
//! same type, or written; never replaced by a freshly built one.
//! Rule P3: a stage that consumes rows (lookup join, hash join probe, unnest, host step) reads
//! the chunk and leaves it in its slot.

use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use sagax_core::{DataType, Ledger, Result, SagaxError};
use sagax_data::DataChunk;

use super::sinks::{schema_for_pipeline, visit_stage_output};
use crate::bytecode::BytecodeProgram;

/// Where the rows currently moving through a pipeline's stages live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    /// The pipeline's source chunk (decoded page, loaded batch or owned rows).
    Source,
    /// The output chunk of stage `n` (a projection, a compaction or an owned-row stage).
    Stage(usize),
    /// The cross-chunk packing chunk in front of a blocking sink.
    Pack,
}

/// Whether `schemas` (built by [`ChunkPools::for_program`]) still describe `program`. A program has
/// no id, so a program freed and replaced at the same address is caught here by comparing what
/// the pooled chunks depend on. Walks the same stage definition that builds the schemas
/// ([`visit_stage_output`]); allocation free, one pass over the stages per run.
pub(super) fn schemas_match(program: &BytecodeProgram, schemas: &[Vec<Arc<[DataType]>>]) -> bool {
    program.pipelines.len() == schemas.len()
        && program.pipelines.iter().zip(schemas).all(|(pipe, sch)| {
            sch.len() == pipe.stages.len() + 1
                && *sch[0] == *pipe.source.schema()
                && pipe.stages.iter().enumerate().all(|(i, st)| {
                    let (prev, next) = (&sch[i], &sch[i + 1]);
                    let mut k = 0;
                    visit_stage_output(st, prev, &mut |t| {
                        let ok = next.get(k) == Some(&*t);
                        k += 1;
                        ok
                    }) && k == next.len()
                })
        })
}

/// Chunks of one program, indexed by pipeline (and stage). Sized lazily on first use and kept.
#[derive(Default)]
pub(super) struct ChunkPools {
    source: Vec<DataChunk>,
    stage: Vec<Vec<DataChunk>>,
    pack: Vec<DataChunk>,
    bound_ledger: Option<Arc<dyn Ledger>>,
    arena_grew: Arc<AtomicBool>,
}

impl fmt::Debug for ChunkPools {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChunkPools")
            .field("source", &self.source.len())
            .field("stage", &self.stage.len())
            .field("pack", &self.pack.len())
            .finish()
    }
}

impl ChunkPools {
    /// Slots for every pipeline and stage of `program`, plus the per-stage input schemas:
    /// `schemas[p][i]` is the schema of the chunks entering stage `i` of pipeline `p`, and the
    /// entry past the last stage is the schema of the chunks reaching the sink.
    pub(super) fn for_program(program: &BytecodeProgram) -> (Self, Vec<Vec<Arc<[DataType]>>>) {
        let mut pools = Self::default();
        let mut schemas = Vec::with_capacity(program.pipelines.len());
        let flag = Arc::clone(&pools.arena_grew);
        for pipe in &program.pipelines {
            let mut src = DataChunk::empty();
            src.arena.set_retain(usize::MAX);
            src.arena.set_grow_flag(Arc::clone(&flag));
            pools.source.push(src);
            pools.stage.push(
                (0..pipe.stages.len())
                    .map(|_| {
                        let mut c = DataChunk::empty();
                        c.arena.set_retain(usize::MAX);
                        c.arena.set_grow_flag(Arc::clone(&flag));
                        c
                    })
                    .collect(),
            );
            let mut pack = DataChunk::empty();
            pack.arena.set_retain(usize::MAX);
            pack.arena.set_grow_flag(Arc::clone(&flag));
            pools.pack.push(pack);
            schemas.push(
                (0..=pipe.stages.len())
                    .map(|i| Arc::from(schema_for_pipeline(pipe, i)))
                    .collect(),
            );
        }
        (pools, schemas)
    }

    /// Clear the source and stage chunks of every pipeline, so no column points into host memory
    /// (a lent column or a view into a page or batch) once the input it was bound from is gone.
    pub(super) fn release_lent(&mut self) {
        let chunks = self
            .source
            .iter_mut()
            .chain(self.stage.iter_mut().flatten());
        chunks.for_each(DataChunk::reset);
    }

    /// Clear the packing chunk of every pipeline (a new run starts with nothing packed).
    pub(super) fn reset_packs(&mut self) {
        for chunk in &mut self.pack {
            chunk.reset();
        }
    }

    /// Bind every pooled chunk arena's backing `PagePool` to `ledger`. On later runs against the
    /// same ledger this is a single pointer comparison.
    #[inline]
    pub(super) fn bind(&mut self, ledger: &Arc<dyn Ledger>) -> Result<()> {
        if self
            .bound_ledger
            .as_ref()
            .is_some_and(|l| std::ptr::addr_eq(Arc::as_ptr(l), Arc::as_ptr(ledger)))
        {
            return Ok(());
        }
        self.bind_slow(ledger)
    }

    #[cold]
    #[inline(never)]
    fn bind_slow(&mut self, ledger: &Arc<dyn Ledger>) -> Result<()> {
        let chunks = self
            .source
            .iter_mut()
            .chain(self.stage.iter_mut().flatten())
            .chain(self.pack.iter_mut());
        for chunk in chunks {
            chunk.arena.rebind_ledger(ledger)?;
        }
        self.bound_ledger = Some(Arc::clone(ledger));
        Ok(())
    }

    /// Trim idle arena blocks across all pooled chunks to an aggregate `retain` byte cap between
    /// runs, skipping the walk entirely when no arena took a block during the run.
    #[inline]
    pub(super) fn end_run(&mut self, retain: usize) {
        if !self.arena_grew.load(Ordering::Relaxed) {
            return;
        }
        self.end_run_slow(retain);
    }

    #[cold]
    #[inline(never)]
    fn end_run_slow(&mut self, retain: usize) {
        let mut remaining = retain;
        let chunks = self
            .source
            .iter_mut()
            .chain(self.stage.iter_mut().flatten())
            .chain(self.pack.iter_mut());
        for chunk in chunks {
            let kept = chunk.arena.trim_to(remaining);
            remaining = remaining.saturating_sub(kept);
        }
        self.arena_grew.store(false, Ordering::Relaxed);
    }

    /// Shared reference to the chunk in `slot` of pipeline `pipe`.
    #[inline]
    pub(super) fn chunk_ref(&self, pipe: usize, slot: Slot) -> &DataChunk {
        match slot {
            Slot::Source => &self.source[pipe],
            Slot::Stage(n) => &self.stage[pipe][n],
            Slot::Pack => &self.pack[pipe],
        }
    }

    /// Whether the source chunk or a stage chunk of pipeline `pipe` holds arena bytes, so a view
    /// of a chunk of this pipeline may point into an arena that the next chunk resets. When it
    /// does not, every long view points into the input the host holds.
    pub(super) fn arenas_hold_bytes(&self, pipe: usize) -> bool {
        self.source.get(pipe).is_some_and(|c| c.arena.holds_bytes())
            || self
                .stage
                .get(pipe)
                .is_some_and(|s| s.iter().any(|c| c.arena.holds_bytes()))
    }

    /// Borrow the chunk in `slot` of pipeline `pipe`.
    pub(super) fn chunk(&mut self, pipe: usize, slot: Slot) -> &mut DataChunk {
        match slot {
            Slot::Source => &mut self.source[pipe],
            Slot::Stage(n) => &mut self.stage[pipe][n],
            Slot::Pack => &mut self.pack[pipe],
        }
    }

    /// Borrow the chunk in `from` and a different, later slot `to` at once.
    pub(super) fn pair(
        &mut self,
        pipe: usize,
        from: Slot,
        to: Slot,
    ) -> Result<(&mut DataChunk, &mut DataChunk)> {
        match (from, to) {
            (Slot::Source, Slot::Stage(t)) => {
                Ok((&mut self.source[pipe], &mut self.stage[pipe][t]))
            }
            (Slot::Source, Slot::Pack) => Ok((&mut self.source[pipe], &mut self.pack[pipe])),
            (Slot::Stage(f), Slot::Pack) => Ok((&mut self.stage[pipe][f], &mut self.pack[pipe])),
            (Slot::Stage(f), Slot::Stage(t)) if f < t => {
                let (head, tail) = self.stage[pipe].split_at_mut(t);
                Ok((&mut head[f], &mut tail[0]))
            }
            _ => Err(SagaxError::Execution(
                "chunk slots must differ and move forward".to_owned(),
            )),
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    use sagax_plan::{SinkMode, UnnestMode};

    use super::*;
    use crate::bytecode::{PipelineCode, PipelineSink, PipelineSource, StageOp};

    pub(in crate::driver) fn program(mode: UnnestMode) -> BytecodeProgram {
        let schema = vec![DataType::Int64, DataType::List(Box::new(DataType::Int64))];
        BytecodeProgram {
            version: 0,
            param_types: Vec::new(),
            pipelines: vec![PipelineCode::new(
                PipelineSource::Scan {
                    collection: sagax_core::CollectionId(1),
                    projection: Vec::new(),
                    schema: schema.clone(),
                    pred_cols: Vec::new(),
                    out_cols: Vec::new(),
                    reverse: false,
                    include_meta: false,
                    limit_param: None,
                },
                vec![StageOp::Unnest {
                    op_index: 0,
                    col_idx: 1,
                    mode,
                }],
                PipelineSink::Emit {
                    mode: SinkMode::Rows,
                },
                schema,
            )],
            num_buffers: 0,
            num_join_tables: 0,
            num_nest_states: 0,
            num_set_states: 0,
            num_rf_states: 0,
            num_ops: 1,
            final_schema: Vec::new(),
            has_access_gate: false,
        }
    }

    #[test]
    fn unnest_mode_change_is_a_schema_mismatch() {
        let (_, schemas) = ChunkPools::for_program(&program(UnnestMode::List));
        assert!(schemas_match(&program(UnnestMode::List), &schemas));
        // Same shape and column counts, but the exploded column keeps its list type.
        assert!(!schemas_match(&program(UnnestMode::JsonLeaves), &schemas));
    }
}
