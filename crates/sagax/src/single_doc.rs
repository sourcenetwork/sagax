//! Fast zero-allocation single-document evaluation on a prepared or kept plan.

use std::sync::Arc;

use sagax_cache::PlanRecord;
use sagax_core::{ParamValue, Result, SampleCounts, ScalarValue};
use sagax_data::{DataChunk, FallbackDecoder, RowEntry, RowPage};
use sagax_vm::gate::finish as sample_finish;
use sagax_vm::{ResumeInput, RowSink, SinkStatus, Step, eval_single_row_filter_with};

use crate::engine::{EngineInner, Workspace, begin_run, fill_single_stages, run_record};
use crate::run::{finish_run, one_row_is_wide};
use crate::settled::SetOnce;

/// The body of `eval_single_doc` for the plan's engine and record.
pub(crate) fn eval_single_doc<'a>(
    engine: &'a EngineInner,
    record: &'a Arc<PlanRecord>,
    settled: &'a SetOnce<PlanRecord>,
    workspace: &mut Workspace,
    params: &'a [ParamValue<'a>],
    entry: &RowEntry<'_>,
) -> Result<bool> {
    engine.cache.ensure_open()?;
    let record = run_record(engine, record, settled);
    let rec = record.get();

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
                Step::NeedKeys(_) | Step::Host(_) | Step::NeedAccessMask(_) => {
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
