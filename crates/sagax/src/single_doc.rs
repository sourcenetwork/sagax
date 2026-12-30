//! Fast zero-allocation single-document evaluation on a prepared or kept plan.

use std::sync::Arc;

use sagax_cache::PlanRecord;
use sagax_core::{ParamValue, Result, SampleCounts, ScalarValue};
use sagax_data::{DataChunk, FallbackDecoder, RowEntry, RowPage};
use sagax_vm::gate::finish as sample_finish;
use sagax_vm::{
    AccessGateMode, AccessMaskRequest, ResumeInput, RowSink, SinkStatus, Step,
    eval_single_row_filter_with, eval_single_row_filter_with_access,
};

use crate::engine::{EngineInner, Workspace, begin_run, fill_single_stages, run_record};
use crate::run::{finish_run, one_row_is_wide};
use crate::settled::SetOnce;

struct AnyMatchSink {
    matched: bool,
}

impl RowSink for AnyMatchSink {
    fn emit_chunk(&mut self, chunk: &DataChunk) -> Result<Option<usize>> {
        if !chunk.selection.is_empty() {
            self.matched = true;
        }
        Ok(Some(chunk.selection.len()))
    }

    fn emit_row(&mut self, _row: &[ScalarValue]) -> Result<SinkStatus> {
        self.matched = true;
        Ok(SinkStatus::Ok)
    }
}

/// The body of `eval_single_doc` for the plan's engine and record.
pub(crate) fn eval_single_doc<'a>(
    engine: &'a EngineInner,
    record: &'a Arc<PlanRecord>,
    settled: &'a SetOnce<PlanRecord>,
    workspace: &mut Workspace,
    params: &'a [ParamValue<'a>],
    entry: &RowEntry<'_>,
) -> Result<bool> {
    let record = run_record(engine, record, settled);
    let rec = record.get();
    if rec.program.has_access_gate {
        return Err(sagax_core::SagaxError::Protocol(
            "plan contains an AccessGate; call eval_single_doc_with_access to supply an AccessGateMode and gate decision"
                .to_owned(),
        ));
    }

    let (fast_res, call_start, interpreted) = {
        let scratch = workspace.scratch.get_or_insert_with(Box::default);
        // The code is read under a guard held for this call only, as a resume holds it. A plan
        // with no native entry has none, so it reads no slot and fills no stage table that is
        // already clear.
        let has_entry = rec.has_native_plan();
        let kernel = if has_entry {
            rec.native_slot.load()
        } else {
            None
        };
        // A call that runs no native entry is one interpreted kernel call, timed when the
        // sampler says so; a native one is not counted, as in a resume.
        let interpreted = kernel.is_none();
        let call_start = if interpreted {
            scratch.sampler().start()
        } else {
            None
        };
        let pins = rec.pins();
        let fallback: Option<&dyn FallbackDecoder> = engine.fallback.as_deref();
        let mut fill = |table: &mut sagax_vm::state::StageTable| {
            if has_entry || !table.is_clear() {
                fill_single_stages(engine, table, rec.native_plan(), kernel.as_deref());
            }
            Ok(())
        };
        let res = eval_single_row_filter_with(
            &rec.program,
            params,
            entry,
            &*pins.dialect,
            &pins.layouts,
            fallback,
            &engine.simd,
            engine.knobs,
            scratch,
            &mut fill,
        )?;
        (res, call_start, interpreted)
    };

    if let Some(matched) = fast_res {
        // One call over one row, ended as a `QueryRun` ends: the same counts and the same request.
        finish_run(
            engine,
            &record,
            1,
            if interpreted {
                sample_finish(call_start)
            } else {
                SampleCounts::default()
            },
            one_row_is_wide(rec.native_plan()),
        );
        return Ok(matched);
    }

    let mut sink = AnyMatchSink { matched: false };
    let scratch = workspace.scratch.take().unwrap_or_default();
    let mut run = begin_run(engine, record, params, scratch, &workspace.shadow_seq)?;
    let mut pages = 0u64;
    let exec_res = (|| -> Result<()> {
        // The page stays with the host until the next request, and is passed on every call.
        let mut current: Option<RowPage<'_>> = None;
        loop {
            match run.resume(current.map(ResumeInput::Page), 1_000_000, &mut sink)? {
                Step::NeedPage(_) => {
                    let entries: &[RowEntry<'_>] = if pages == 0 {
                        core::slice::from_ref(entry)
                    } else {
                        &[]
                    };
                    pages += 1;
                    current = Some(RowPage {
                        page_id: pages,
                        entries,
                    });
                }
                Step::Yield => {}
                Step::Done => break,
                Step::NeedKeys(_) | Step::Host(_) | Step::NeedAccessMask(_) | _ => {
                    return Err(sagax_core::SagaxError::Protocol(
                        "unexpected NeedKeys/Host/NeedAccessMask step in single-doc evaluation"
                            .to_owned(),
                    ));
                }
            }
        }
        Ok(())
    })();
    run.recycle_into(workspace);
    exec_res?;
    Ok(sink.matched)
}

/// Evaluate a prepared or kept plan against a single [`RowEntry`] with an explicit
/// [`AccessGateMode`] and per-gate callback for [`sagax_plan::PlanNode::AccessGate`] stages.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_single_doc_with_access<'a, F>(
    engine: &'a EngineInner,
    record: &'a Arc<PlanRecord>,
    settled: &'a SetOnce<PlanRecord>,
    workspace: &mut Workspace,
    params: &'a [ParamValue<'a>],
    entry: &RowEntry<'_>,
    mode: AccessGateMode,
    mut allow: F,
) -> Result<bool>
where
    F: FnMut(AccessMaskRequest, u64) -> Result<bool>,
{
    engine.cache.ensure_open()?;
    let run_rec = run_record(engine, record, settled);
    let rec = run_rec.get();
    if mode != AccessGateMode::DenyAll && !rec.program.has_access_gate {
        return eval_single_doc(engine, record, settled, workspace, params, entry);
    }

    let (fast_res, call_start, interpreted) = {
        let scratch = workspace.scratch.get_or_insert_with(Box::default);
        let has_entry = rec.has_native_plan();
        let kernel = if has_entry && mode != AccessGateMode::DenyAll {
            rec.native_slot.load()
        } else {
            None
        };
        let interpreted = kernel.is_none();
        let call_start = if interpreted && mode != AccessGateMode::DenyAll {
            scratch.sampler().start()
        } else {
            None
        };
        let pins = rec.pins();
        let fallback: Option<&dyn FallbackDecoder> = engine.fallback.as_deref();
        let mut fill = |table: &mut sagax_vm::state::StageTable| {
            if has_entry || !table.is_clear() {
                fill_single_stages(engine, table, rec.native_plan(), kernel.as_deref());
            }
            Ok(())
        };
        let res = eval_single_row_filter_with_access(
            &rec.program,
            params,
            entry,
            mode,
            &mut allow,
            &*pins.dialect,
            &pins.layouts,
            fallback,
            &engine.simd,
            engine.knobs,
            scratch,
            &mut fill,
        )?;
        (res, call_start, interpreted)
    };

    if let Some(matched) = fast_res {
        finish_run(
            engine,
            &run_rec,
            1,
            if interpreted {
                sample_finish(call_start)
            } else {
                SampleCounts::default()
            },
            one_row_is_wide(rec.native_plan()),
        );
        return Ok(matched);
    }

    let mut sink = AnyMatchSink { matched: false };
    let scratch = workspace.scratch.take().unwrap_or_default();
    let mut run = begin_run(engine, run_rec, params, scratch, &workspace.shadow_seq)?;
    run.set_access_mode(mode)?;
    let mut pages = 0u64;
    let exec_res = (|| -> Result<()> {
        let mut current: Option<RowPage<'_>> = None;
        let mut inline_mask = [0u64; 1];
        let mut heap_mask: Vec<u64> = Vec::new();
        let mut pending_mask: Option<bool> = None; // Some(true) => inline_mask, Some(false) => heap_mask
        loop {
            let input = match pending_mask.take() {
                Some(true) => Some(ResumeInput::AccessMask(&inline_mask)),
                Some(false) => Some(ResumeInput::AccessMask(&heap_mask)),
                None => current.map(ResumeInput::Page),
            };
            match run.resume(input, 1_000_000, &mut sink)? {
                Step::NeedPage(_) => {
                    let entries: &[RowEntry<'_>] = if pages == 0 {
                        core::slice::from_ref(entry)
                    } else {
                        &[]
                    };
                    pages += 1;
                    current = Some(RowPage {
                        page_id: pages,
                        entries,
                    });
                }
                Step::NeedAccessMask(req) => {
                    let ids = run.pending_access_ids();
                    if ids.len() <= 64 {
                        inline_mask[0] = 0;
                        for (i, &id) in ids.iter().enumerate() {
                            if allow(req, id)? {
                                inline_mask[0] |= 1u64 << i;
                            }
                        }
                        pending_mask = Some(true);
                    } else {
                        heap_mask.clear();
                        heap_mask.resize(ids.len().div_ceil(64), 0);
                        for (i, &id) in ids.iter().enumerate() {
                            if allow(req, id)? {
                                heap_mask[i / 64] |= 1u64 << (i % 64);
                            }
                        }
                        pending_mask = Some(false);
                    }
                }
                Step::Yield => {}
                Step::Done => break,
                Step::NeedKeys(_) | Step::Host(_) | _ => {
                    return Err(sagax_core::SagaxError::Protocol(
                        "unexpected NeedKeys/Host step in single-doc evaluation".to_owned(),
                    ));
                }
            }
        }
        Ok(())
    })();
    run.recycle_into(workspace);
    exec_res?;
    Ok(sink.matched)
}
