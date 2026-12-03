//! Fast zero-allocation single-document evaluation on [`PreparedPlan`].

use core::sync::atomic::Ordering;
use std::sync::Arc;

use sagax_core::{ParamValue, Result, ScalarValue};
use sagax_data::{DataChunk, FallbackDecoder, RowEntry, RowPage};
use sagax_vm::{DriverScratch, ResumeInput, RowSink, SinkStatus, Step, eval_single_row_filter};

use crate::engine::{PreparedPlan, Workspace};

impl PreparedPlan {
    /// Evaluate this prepared plan against a single [`RowEntry`] and return `true` if at least
    /// one output row is produced.
    ///
    /// Uses a zero-allocation worker-scratch fast path for `Scan -> Filter* -> Project* -> Emit`
    /// plans (reusing [`Workspace`] buffers without constructing a [`crate::QueryRun`] or cloning
    /// shared `Arc` handles) and falls back cleanly to [`PreparedPlan::start_in_workspace`] for
    /// complex or multi-pipeline plans.
    pub fn eval_single_doc(
        &mut self,
        workspace: &mut Workspace,
        params: &[ParamValue<'_>],
        entry: &RowEntry<'_>,
    ) -> Result<bool> {
        if !self.record.in_index.load(Ordering::Acquire) {
            if let Some(shared) = self.engine.cache.lookup(self.record.key.as_bytes()) {
                self.record = shared;
            } else {
                self.engine.cache.submit_add(Arc::clone(&self.record));
            }
        }

        let fast_res = {
            let scratch = workspace.scratch.get_or_insert_with(DriverScratch::default);
            let dia_guard = self.engine.dialect.load();
            let lay_guard = self.engine.layouts.load();
            let fb_guard = self.engine.fallback.load();
            let fallback: Option<&dyn FallbackDecoder> = fb_guard.as_deref().map(|arc| &**arc);
            eval_single_row_filter(
                &self.record.program,
                params,
                entry,
                &**dia_guard,
                &lay_guard,
                fallback,
                &self.engine.simd,
                self.engine.knobs,
                scratch,
            )?
        };

        if let Some(matched) = fast_res {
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
        let mut run = self.start_in_workspace(workspace, params)?;
        let mut fed = false;
        let exec_res = (|| -> Result<()> {
            let mut input: Option<ResumeInput<'_>> = None;
            loop {
                match run.resume(input.take(), 1_000_000, &mut sink)? {
                    Step::NeedPage(_) => {
                        let entries: &[RowEntry<'_>] = if !fed {
                            fed = true;
                            core::slice::from_ref(entry)
                        } else {
                            &[]
                        };
                        input = Some(ResumeInput::Page(RowPage {
                            page_id: 1,
                            entries,
                        }));
                    }
                    Step::Yield => {}
                    Step::Done => break,
                    Step::NeedKeys(_) | Step::Host(_) => {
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
}
