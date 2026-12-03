//! Per-program chunk pools: every chunk a pipeline works on lives in one slot for the whole run.
//!
//! Rule P1: a chunk is never moved out of its slot by a stage; stages borrow slot pairs.
//! Rule P2: a pooled column is only cleared, resized, swapped with another pooled column of the
//! same type, or written; never replaced by a freshly built one.
//! Rule P3: a stage that consumes rows (lookup join, hash join probe, unnest, host step) reads
//! the chunk and leaves it in its slot.

use std::sync::Arc;

use sagax_core::{DataType, Result, SagaxError};
use sagax_data::DataChunk;

use super::sinks::schema_for_pipeline;
use crate::bytecode::BytecodeProgram;

/// Where the rows currently moving through a pipeline's stages live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Slot {
    /// The pipeline's source chunk (decoded page, loaded batch or owned rows).
    Source,
    /// The output chunk of stage `n` (a projection, a compaction or an owned-row stage).
    Stage(usize),
    /// The cross-chunk packing chunk in front of a blocking sink.
    Pack,
}

/// Chunks of one program, indexed by pipeline (and stage). Sized lazily on first use and kept.
#[derive(Debug, Default)]
pub(super) struct ChunkPools {
    source: Vec<DataChunk>,
    stage: Vec<Vec<DataChunk>>,
    pack: Vec<DataChunk>,
}

impl ChunkPools {
    /// Slots for every pipeline and stage of `program`, plus the per-stage input schemas:
    /// `schemas[p][i]` is the schema of the chunks entering stage `i` of pipeline `p`, and the
    /// entry past the last stage is the schema of the chunks reaching the sink.
    pub(super) fn for_program(program: &BytecodeProgram) -> (Self, Vec<Vec<Arc<[DataType]>>>) {
        let mut pools = Self::default();
        let mut schemas = Vec::with_capacity(program.pipelines.len());
        for pipe in &program.pipelines {
            pools.source.push(DataChunk::empty());
            pools
                .stage
                .push((0..pipe.stages.len()).map(|_| DataChunk::empty()).collect());
            pools.pack.push(DataChunk::empty());
            schemas.push(
                (0..=pipe.stages.len())
                    .map(|i| Arc::from(schema_for_pipeline(pipe, i)))
                    .collect(),
            );
        }
        (pools, schemas)
    }

    /// Clear the packing chunk of every pipeline (a new run starts with nothing packed).
    pub(super) fn reset_packs(&mut self) {
        for chunk in &mut self.pack {
            chunk.reset();
        }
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
