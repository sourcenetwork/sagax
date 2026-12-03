//! Worker-reusable execution buffers for zero-allocation hot pipeline hits.

use std::sync::Arc;

use sagax_core::{DataType, FieldId, ParamValue, Result, SagaxError, ScalarValue};
use sagax_data::{DataChunk, DecodeScratch};

use crate::bytecode::{BytecodeProgram, PipelineSource};
use crate::interpreter::{FilterScratch, PreparedParamTables};
use crate::state::{ExecutionKnobs, NativeHooks, PipelineState};

/// Reusable scratch state carried across queries via `Workspace` to avoid per-hit heap allocations.
#[derive(Debug)]
pub struct DriverScratch {
    pub(super) chunk: DataChunk,
    pub(super) proj_chunk: DataChunk,
    pub(super) pack_chunk: DataChunk,
    pub(super) pack_active: bool,
    pub(super) batch_pred_chunk: DataChunk,
    pub(super) batch_out_chunk: DataChunk,
    pub(super) state: PipelineState,
    pub(super) decode_scratch: DecodeScratch,
    pub(super) filter_scratch: FilterScratch,
    pub(super) param_tables: PreparedParamTables,
    pub(super) params: Vec<ScalarValue>,
    pub(super) buffers: Vec<Vec<Vec<ScalarValue>>>,
    pub(super) emit_row_buf: Vec<ScalarValue>,
    pub(super) staged_pred_cols: Vec<u16>,
    pub(super) staged_out_cols: Vec<u16>,
    pub(super) pred_fids: Vec<FieldId>,
    pub(super) out_fids: Vec<FieldId>,
    pub(super) pred_fid_schema: Vec<DataType>,
    pub(super) out_fid_schema: Vec<DataType>,
    pub(super) schema_buf: Vec<DataType>,
    pub(super) native_decode_i64: Vec<i64>,
    pub(super) native_decode_valid: Vec<u8>,
    pub(super) proj_moved_from: Vec<bool>,
    pub(super) proj_forward: Vec<bool>,
    pub(super) sort_key_buf: Vec<u8>,
    pub(super) sort_tie_buf: Vec<u8>,
    pub(super) sort_pfx_buf: Vec<u8>,
    pub(super) sort_kvals: Vec<ScalarValue>,
    pub(super) agg_inputs: Vec<Option<ScalarValue>>,
    pub(super) pre_hashes: Vec<u64>,
    pub(super) last_program_ptr: usize,
    pub(super) last_single_prog_ptr: usize,
    pub(super) proj_arcs: Vec<Arc<[FieldId]>>,
    pub(super) empty_proj: Arc<[FieldId]>,
}

impl Default for DriverScratch {
    fn default() -> Self {
        Self {
            chunk: DataChunk::empty(),
            proj_chunk: DataChunk::empty(),
            pack_chunk: DataChunk::empty(),
            pack_active: false,
            batch_pred_chunk: DataChunk::empty(),
            batch_out_chunk: DataChunk::empty(),
            state: PipelineState::new(0, ExecutionKnobs::default(), NativeHooks::default()),
            decode_scratch: DecodeScratch::default(),
            filter_scratch: FilterScratch::default(),
            param_tables: PreparedParamTables::default(),
            params: Vec::new(),
            buffers: Vec::new(),
            emit_row_buf: Vec::new(),
            staged_pred_cols: Vec::new(),
            staged_out_cols: Vec::new(),
            pred_fids: Vec::new(),
            out_fids: Vec::new(),
            pred_fid_schema: Vec::new(),
            out_fid_schema: Vec::new(),
            schema_buf: Vec::new(),
            native_decode_i64: Vec::new(),
            native_decode_valid: Vec::new(),
            proj_moved_from: Vec::new(),
            proj_forward: Vec::new(),
            sort_key_buf: Vec::new(),
            sort_tie_buf: Vec::new(),
            sort_pfx_buf: Vec::new(),
            sort_kvals: Vec::new(),
            agg_inputs: Vec::new(),
            pre_hashes: Vec::new(),
            last_program_ptr: 0,
            last_single_prog_ptr: 0,
            proj_arcs: Vec::new(),
            empty_proj: Arc::from([]),
        }
    }
}

impl DriverScratch {
    /// Reset and validate parameters/buffers for executing `program` in place without freeing buffers.
    pub(super) fn prepare_for_run(
        &mut self,
        program: &BytecodeProgram,
        params: &[ParamValue<'_>],
        knobs: ExecutionKnobs,
        native: NativeHooks,
    ) -> Result<()> {
        if params.len() != program.param_types.len() {
            return Err(SagaxError::ParamMismatch {
                slot: 0,
                reason: format!(
                    "expected {} parameters, got {}",
                    program.param_types.len(),
                    params.len()
                ),
            });
        }
        self.params.clear();
        for (i, (p, expected)) in params.iter().zip(program.param_types.iter()).enumerate() {
            if !p.matches_type(expected) {
                return Err(SagaxError::ParamMismatch {
                    slot: i as u16,
                    reason: format!("expected {expected:?}"),
                });
            }
            self.params.push(p.to_owned());
        }

        self.state.reset_for_program(program.num_ops, knobs, native);
        self.param_tables.clear();
        self.filter_scratch.clear();
        self.pack_active = false;
        self.pack_chunk.reset();
        self.emit_row_buf.clear();
        self.sort_key_buf.clear();
        self.sort_tie_buf.clear();
        self.sort_pfx_buf.clear();
        self.sort_kvals.clear();
        self.agg_inputs.clear();
        self.pre_hashes.clear();

        let nbuf = program.num_buffers as usize;
        if self.buffers.len() > nbuf {
            self.buffers.truncate(nbuf);
        }
        for b in &mut self.buffers {
            b.clear();
        }
        while self.buffers.len() < nbuf {
            self.buffers.push(Vec::new());
        }

        self.last_single_prog_ptr = 0;
        let prog_ptr = (program as *const BytecodeProgram) as usize;
        if self.last_program_ptr != prog_ptr {
            self.last_program_ptr = prog_ptr;
            self.proj_arcs.clear();
            for pipe in &program.pipelines {
                let arc = match &pipe.source {
                    PipelineSource::Scan { projection, .. }
                    | PipelineSource::KeyLookup { projection, .. } => {
                        Arc::from(projection.as_slice())
                    }
                    PipelineSource::IndexScan { key_fields, .. } => {
                        Arc::from(key_fields.as_slice())
                    }
                    PipelineSource::BlockingBuffer { .. }
                    | PipelineSource::HostSource { .. }
                    | PipelineSource::KeptInput { .. } => Arc::clone(&self.empty_proj),
                };
                self.proj_arcs.push(arc);
            }
        }
        Ok(())
    }
}
