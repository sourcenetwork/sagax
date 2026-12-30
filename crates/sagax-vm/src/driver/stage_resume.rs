//! Pause and resume handlers for async/host-interactive stages (`AccessGate`, `LookupJoin`,
//! `HostStep`, and `IndexScan` document fetch).

use rapidhash::RapidHashMap;
use sagax_core::{Result, SagaxError, ScalarValue};
use sagax_data::ColumnData;
use sagax_plan::JoinKind;

use super::pools::Slot;
use super::{
    AccessGateMode, AccessMaskRequest, DriverCore, PipeStageWait, ResumeInput, RowSink, Step,
};
use crate::blocking::HashableKey;
use crate::bytecode::BytecodeProgram;

pub(super) struct AccessGateCall {
    pub(super) pipe_idx: usize,
    pub(super) cur: Slot,
    pub(super) stage_idx: usize,
    pub(super) op_index: u16,
    pub(super) id_col: u16,
    pub(super) skip_gate_stage: Option<usize>,
}

impl DriverCore<'_> {
    /// Execute a [`crate::bytecode::StageOp::AccessGate`] stage against the chunk in `call.cur`.
    /// Returns `Ok(None)` when zero rows survive or `Ok(Some(Step::NeedAccessMask(..)))` when
    /// execution pauses for the host bitmask.
    pub(super) fn run_access_gate_stage(
        scratch: &mut super::DriverScratch<'_>,
        access_mode: AccessGateMode,
        call: AccessGateCall,
    ) -> Result<Option<Step>> {
        let AccessGateCall {
            pipe_idx,
            cur,
            stage_idx: idx,
            op_index,
            id_col,
            skip_gate_stage,
        } = call;
        if access_mode == AccessGateMode::DenyAll {
            let chunk = scratch.pools.chunk(pipe_idx, cur);
            let rows_in = chunk.selection.len();
            scratch.state.record_op(op_index, rows_in, 0);
            chunk.reset();
            return Ok(None);
        }

        let (rows_in, is_flat, all_valid_flat) = {
            let chunk = scratch.pools.chunk_ref(pipe_idx, cur);
            let rows_in = chunk.selection.len();
            if rows_in == 0 {
                return Ok(None);
            }
            let col = chunk.columns.get(id_col as usize).ok_or_else(|| {
                SagaxError::Execution(format!("AccessGate id_col {id_col} out of range"))
            })?;
            let ColumnData::Int64(vals) = &col.data else {
                return Err(SagaxError::Execution(format!(
                    "AccessGate id_col {id_col} is not Int64"
                )));
            };
            let is_flat = chunk.selection.is_flat();
            let all_valid_flat = is_flat
                && col.validity.is_all_valid()
                && col.validity.len() >= rows_in
                && vals.len() >= rows_in;
            (rows_in, is_flat, all_valid_flat)
        };

        let (borrowed_id_col, candidate_count) = if all_valid_flat {
            // Fast path: flat selection and non-null Int64 column. Lend the column slice directly
            // from `pending_access_ids()` without copying any IDs or building an index list.
            scratch.access_ids.clear();
            (Some(id_col), rows_in)
        } else {
            Self::collect_access_ids(scratch, pipe_idx, cur, id_col, rows_in, is_flat)?;
            let count = scratch.access_ids.len();
            if count == 0 {
                scratch.state.record_op(op_index, rows_in, 0);
                scratch.pools.chunk(pipe_idx, cur).reset();
                return Ok(None);
            }
            (None, count)
        };

        // Contract P: if the chunk holds any lent buffers or non-inline views into the host's
        // page/batch, compact active rows into an owned stage slot before pausing. Fully owned
        // chunks (e.g. COUNT(*), fixed-width columns, inline strings) pause in place with zero
        // copying.
        let wait_slot = if scratch.pools.chunk_ref(pipe_idx, cur).has_lent_data() {
            let (src, dst) = scratch.pools.pair(pipe_idx, cur, Slot::Stage(idx))?;
            dst.reset_for_schema(&scratch.stage_schema[pipe_idx][idx], src.active_len());
            src.compact_into(dst, true)?;
            Slot::Stage(idx)
        } else {
            cur
        };

        scratch.wait = PipeStageWait::WaitingAccessMask {
            op_index,
            slot: wait_slot,
            stage_idx: idx,
            skip_gate_stage,
            rows_in,
            borrowed_id_col,
            candidate_count,
        };
        scratch.state.stats.steps_requested += 1;
        Ok(Some(Step::NeedAccessMask(AccessMaskRequest {
            pipeline_idx: pipe_idx,
            op_index,
            id_col,
            row_count: candidate_count,
        })))
    }

    /// Gather non-null `Int64` row IDs into `scratch.access_ids` for non-flat or nullable
    /// chunks without materializing an index list unless a NULL is actually encountered.
    fn collect_access_ids(
        scratch: &mut super::DriverScratch<'_>,
        pipe_idx: usize,
        cur: Slot,
        id_col: u16,
        rows_in: usize,
        is_flat: bool,
    ) -> Result<()> {
        scratch.access_ids.clear();
        scratch.access_ids.reserve_total(rows_in)?;

        let mut dropped_null = false;
        let mut kept_before_null = 0usize;
        let chunk = scratch.pools.chunk(pipe_idx, cur);
        let col = &chunk.columns[id_col as usize];
        let ColumnData::Int64(vals) = &col.data else {
            return Err(SagaxError::Execution(format!(
                "AccessGate id_col {id_col} is not Int64"
            )));
        };
        let col_all_valid = col.validity.is_all_valid() && col.validity.len() >= chunk.row_count;

        if is_flat {
            for r in 0..rows_in {
                if col.validity.is_valid(r) {
                    scratch.access_ids.push(vals[r] as u64)?;
                    if dropped_null {
                        scratch.filter_scratch.indices.push(r as u16);
                    } else {
                        kept_before_null += 1;
                    }
                } else if !dropped_null {
                    dropped_null = true;
                    scratch.filter_scratch.indices.clear();
                    scratch.filter_scratch.indices.reserve(rows_in);
                    for prev in 0..kept_before_null {
                        scratch.filter_scratch.indices.push(prev as u16);
                    }
                }
            }
        } else if let Some(words) = chunk.selection.bitmap_words() {
            if col_all_valid {
                for (wi, &word) in words.iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let r = wi * 64 + w.trailing_zeros() as usize;
                        scratch.access_ids.push(vals[r] as u64)?;
                        w &= w - 1;
                    }
                }
            } else {
                for (wi, &word) in words.iter().enumerate() {
                    let mut w = word;
                    while w != 0 {
                        let r = wi * 64 + w.trailing_zeros() as usize;
                        if col.validity.is_valid(r) {
                            scratch.access_ids.push(vals[r] as u64)?;
                            if dropped_null {
                                scratch.filter_scratch.indices.push(r as u16);
                            } else {
                                kept_before_null += 1;
                            }
                        } else if !dropped_null {
                            dropped_null = true;
                            scratch.filter_scratch.indices.clear();
                            scratch.filter_scratch.indices.reserve(rows_in);
                            let mut copied = 0usize;
                            'backfill: for (pwi, &pword) in words.iter().enumerate() {
                                let mut pw = pword;
                                while pw != 0 {
                                    if copied >= kept_before_null {
                                        break 'backfill;
                                    }
                                    let pr = pwi * 64 + pw.trailing_zeros() as usize;
                                    scratch.filter_scratch.indices.push(pr as u16);
                                    copied += 1;
                                    pw &= pw - 1;
                                }
                            }
                        }
                        w &= w - 1;
                    }
                }
            }
        } else if let Some(indices) = chunk.selection.indices() {
            if col_all_valid {
                for &idx in indices {
                    scratch.access_ids.push(vals[idx as usize] as u64)?;
                }
            } else {
                for (pos, &idx) in indices.iter().enumerate() {
                    let r = idx as usize;
                    if col.validity.is_valid(r) {
                        scratch.access_ids.push(vals[r] as u64)?;
                        if dropped_null {
                            scratch.filter_scratch.indices.push(idx);
                        }
                    } else if !dropped_null {
                        dropped_null = true;
                        scratch.filter_scratch.indices.clear();
                        scratch
                            .filter_scratch
                            .indices
                            .extend_from_slice(&indices[..pos]);
                    }
                }
            }
        }

        if dropped_null {
            chunk.selection.set_indices(&scratch.filter_scratch.indices);
        }
        Ok(())
    }

    /// Resume a pipeline paused at [`PipeStageWait::WaitingIndexDocs`] once the host answers.
    pub(super) fn resume_index_docs(
        &mut self,
        prog: &BytecodeProgram,
        input: &mut Option<ResumeInput<'_>>,
        requested_keys: Vec<ScalarValue>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let Some(ResumeInput::Keys(pairs)) = input.take() else {
            return Err(SagaxError::Protocol(
                "expected ResumeInput::Keys for IndexScan fetch_docs".to_owned(),
            ));
        };
        let mut by_key: RapidHashMap<HashableKey, Vec<Vec<ScalarValue>>> = RapidHashMap::default();
        for (k, r) in pairs {
            by_key.entry(HashableKey(vec![k])).or_default().push(r);
        }
        let mut rows = Vec::with_capacity(requested_keys.len());
        for k in requested_keys {
            if let Some(found) = by_key.get(&HashableKey(vec![k])) {
                rows.extend(found.iter().cloned());
            }
        }
        self.admit_owned_rows(prog, rows, budget_left, sink)
    }

    /// Resume a pipeline paused at [`PipeStageWait::WaitingKeysLookup`] once the host answers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resume_keys_lookup(
        &mut self,
        prog: &BytecodeProgram,
        input: &mut Option<ResumeInput<'_>>,
        left_rows: Vec<Vec<ScalarValue>>,
        left_key_col: u16,
        kind: JoinKind,
        stage_idx: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let left_in = left_rows.len();
        let Some(ResumeInput::Keys(pairs)) = input.take() else {
            return Err(SagaxError::Protocol(
                "expected ResumeInput::Keys after NeedKeys".to_owned(),
            ));
        };
        let mut map: RapidHashMap<HashableKey, Vec<Vec<ScalarValue>>> = RapidHashMap::default();
        for (k, rrow) in pairs {
            map.entry(HashableKey(vec![k])).or_default().push(rrow);
        }
        let mut out_rows = Vec::new();
        let right_width = self.stage_lookup_right_width(prog, stage_idx);
        let mut hits = 0usize;
        let mut misses = 0usize;
        for lrow in left_rows {
            let lk = &lrow[left_key_col as usize];
            let matched = if lk.is_null() {
                None
            } else {
                map.get(&HashableKey(vec![lk.clone()]))
            };
            match (kind, matched) {
                (JoinKind::Inner | JoinKind::Right, Some(rrows)) => {
                    hits += 1;
                    for rr in rrows {
                        let mut combined = lrow.clone();
                        combined.extend(rr.iter().cloned());
                        out_rows.push(combined);
                    }
                }
                (JoinKind::Inner | JoinKind::Right, None) => misses += 1,
                (JoinKind::Left | JoinKind::Full, Some(rrows)) => {
                    hits += 1;
                    for rr in rrows {
                        let mut combined = lrow.clone();
                        combined.extend(rr.iter().cloned());
                        out_rows.push(combined);
                    }
                }
                (JoinKind::Left | JoinKind::Full, None) => {
                    misses += 1;
                    let mut combined = lrow;
                    combined.resize(combined.len() + right_width, ScalarValue::Null);
                    out_rows.push(combined);
                }
                (JoinKind::Semi, Some(_)) => {
                    hits += 1;
                    out_rows.push(lrow);
                }
                (JoinKind::Semi, None) => misses += 1,
                (JoinKind::Anti, None) => {
                    misses += 1;
                    out_rows.push(lrow);
                }
                (JoinKind::Anti, Some(_)) => hits += 1,
            }
        }
        let op_idx = self.stage_op_index(prog, stage_idx);
        self.scratch.state.record_probe(op_idx, hits, misses);
        self.scratch
            .state
            .record_op(op_idx, left_in, out_rows.len());
        self.run_stage_rows(prog, stage_idx, out_rows.into_iter(), sink)
    }

    /// Resume a pipeline paused at [`PipeStageWait::WaitingHostStep`] once the host answers.
    pub(super) fn resume_host_step(
        &mut self,
        prog: &BytecodeProgram,
        input: &mut Option<ResumeInput<'_>>,
        op_index: u16,
        base_rows: Vec<Vec<ScalarValue>>,
        stage_idx: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let rows_in = base_rows.len();
        let Some(ResumeInput::HostColumns(extra)) = input.take() else {
            return Err(SagaxError::Protocol(
                "expected ResumeInput::HostColumns after Step::Host".to_owned(),
            ));
        };
        if extra.len() != rows_in {
            return Err(SagaxError::Protocol(
                "HostColumns row count mismatch".to_owned(),
            ));
        }
        let combined: Vec<Vec<ScalarValue>> = base_rows
            .into_iter()
            .zip(extra)
            .map(|(mut b, e)| {
                b.extend(e);
                b
            })
            .collect();
        self.scratch
            .state
            .record_op(op_index, rows_in, combined.len());
        self.run_stage_rows(prog, stage_idx, combined.into_iter(), sink)
    }

    /// Resume a pipeline paused at [`PipeStageWait::WaitingAccessMask`] once the host answers.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn resume_access_mask(
        &mut self,
        prog: &BytecodeProgram,
        input: &mut Option<ResumeInput<'_>>,
        op_index: u16,
        slot: Slot,
        stage_idx: usize,
        skip_gate_stage: Option<usize>,
        rows_in: usize,
        candidate_count: usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let Some(ResumeInput::AccessMask(mask)) = input.take() else {
            return Err(SagaxError::Protocol(
                "expected ResumeInput::AccessMask after Step::NeedAccessMask".to_owned(),
            ));
        };
        let need_words = candidate_count.div_ceil(64);
        if mask.len() < need_words {
            return Err(SagaxError::Protocol(format!(
                "AccessMask too short: got {} words for {} candidate rows",
                mask.len(),
                candidate_count
            )));
        }
        let pipe_idx = self.scratch.state.pipeline_idx;
        self.scratch.access_ids.clear();
        let rows_out = {
            let chunk = self.scratch.pools.chunk(pipe_idx, slot);
            chunk.selection.filter_active_bitmap(mask);
            let out = chunk.selection.len();
            if out == 0 {
                chunk.reset();
            }
            out
        };
        self.scratch.state.record_op(op_index, rows_in, rows_out);
        if rows_out > 0 {
            return self.run_chunk_through_stages(
                prog,
                slot,
                stage_idx + 1,
                false,
                skip_gate_stage,
                sink,
            );
        }
        Ok(None)
    }
}
