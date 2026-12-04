//! Continuation inside one input: the cursor a driver keeps over the page or batch it is working
//! through, and the entry rules that tie each call to that input.
//!
//! The host keeps the page or batch it delivered and passes it again on every call until the
//! driver asks for the next one, except on a call that answers a keyed lookup or a host step. The
//! cursor records which input that is (by identity, never by content), how far it was admitted and
//! the one chunk, if any, whose rows were only partly emitted. Plain fields: no allocation, no
//! hashing, a handful of compares per call.

use sagax_core::{Result, SagaxError};
use sagax_data::{ColumnBatch, RowPage};

use super::pools::Slot;
use super::{DriverCore, PipeStageWait, ResumeInput};

/// Identity of a delivered page or batch: where it lives and how long it is, never what it holds.
/// Addresses are kept as integers: they are compared and never dereferenced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InputId {
    Page {
        page_id: u64,
        entries: usize,
        len: usize,
    },
    Batch {
        columns: usize,
        ncols: usize,
        len: usize,
    },
}

impl InputId {
    /// The identity of a row page.
    pub(super) fn page(p: &RowPage<'_>) -> Self {
        Self::Page {
            page_id: p.page_id,
            entries: p.entries.as_ptr() as usize,
            len: p.entries.len(),
        }
    }

    /// The identity of a column batch.
    pub(super) fn batch(b: &ColumnBatch<'_>) -> Self {
        Self::Batch {
            columns: b.columns.as_ptr() as usize,
            ncols: b.columns.len(),
            len: b.len,
        }
    }

    /// The identity of `input`, or `None` for an input the host owns outright.
    pub(super) fn of(input: &ResumeInput<'_>) -> Option<Self> {
        match input {
            ResumeInput::Page(p) => Some(Self::page(p)),
            ResumeInput::Batch(b) => Some(Self::batch(b)),
            _ => None,
        }
    }
}

/// A chunk of the current input whose rows were only partly emitted. It stays in its pool slot.
#[derive(Clone, Copy, Debug)]
pub(super) struct HeldChunk {
    /// First row of the chunk in the input.
    pub(super) start: usize,
    /// One past the last row of the chunk in the input.
    pub(super) end: usize,
    /// Pool slot that holds the chunk.
    pub(super) slot: Slot,
    /// Stage the chunk resumes at: the number of stages, as only emission stops inside a chunk.
    pub(super) next_stage: usize,
    /// Position, in selection order, of the next row to emit.
    pub(super) emit_pos: usize,
}

/// Progress through the page or batch the driver is working on.
#[derive(Clone, Copy, Debug)]
pub(super) struct InputCursor {
    pub(super) id: InputId,
    /// One past the last row to admit: the input length cut at the scan stop bound.
    pub(super) end: usize,
    /// First row not admitted yet.
    pub(super) next_row: usize,
    pub(super) held: Option<HeldChunk>,
}

impl InputCursor {
    /// Whether rows of the input are still to be admitted or emitted.
    pub(super) fn rows_left(&self) -> bool {
        self.next_row < self.end || self.held.is_some()
    }
}

/// A stop inside a chunk's emission, set by the sink feed and turned into a [`HeldChunk`] by the
/// admission loop that knows the chunk's rows in the input.
#[derive(Clone, Copy, Debug)]
pub(super) struct PendingHold {
    pub(super) slot: Slot,
    pub(super) emit_pos: usize,
}

impl DriverCore<'_> {
    /// Apply the entry rules to `input`. Returns whether it opens a new cursor.
    ///
    /// With a page request outstanding a page or batch opens a new cursor and the old one is
    /// dropped. Otherwise a page or batch must be the cursor's input (a different one is a
    /// protocol error) and is dropped from the call when the cursor has nothing left, and no input
    /// is an error while the cursor has rows. Answers and owned inputs keep their own paths.
    pub(super) fn enter_input(&mut self, input: &mut Option<ResumeInput<'_>>) -> Result<bool> {
        match &self.scratch.wait {
            PipeStageWait::WaitingKeysLookup { .. }
            | PipeStageWait::WaitingIndexDocs { .. }
            | PipeStageWait::WaitingHostStep { .. } => return Ok(false),
            PipeStageWait::WaitingPage => {
                if input.is_some() {
                    self.cursor = None;
                }
                return Ok(input.as_ref().is_some_and(|i| InputId::of(i).is_some()));
            }
            _ => {}
        }
        match input.as_ref().map(InputId::of) {
            Some(Some(id)) => match &self.cursor {
                Some(c) if c.id == id => {
                    if !c.rows_left() {
                        *input = None;
                    }
                }
                _ => {
                    return Err(SagaxError::Protocol(
                        "resume was given a different page before the current one was finished"
                            .to_owned(),
                    ));
                }
            },
            Some(None) => {}
            None => {
                if self.input_open() {
                    return Err(SagaxError::Protocol(
                        "pass the current page again".to_owned(),
                    ));
                }
            }
        }
        Ok(false)
    }

    /// Whether the current input still has rows to admit or emit.
    pub(super) fn input_open(&self) -> bool {
        self.cursor.as_ref().is_some_and(InputCursor::rows_left)
    }

    /// Whether the current pipeline's source is exhausted and all of its rows were taken.
    pub(super) fn can_finish(&self) -> bool {
        self.source_eof && self.pending_chunks.is_empty() && !self.input_open()
    }

    /// Admit the next chunk of at most `cap` rows of the current input: returns its row range and
    /// counts it as seen by the scan.
    pub(super) fn admit_next(
        &mut self,
        cap: usize,
        stop_after: Option<usize>,
    ) -> Option<(usize, usize)> {
        let cursor = self.cursor.as_mut()?;
        if cursor.next_row >= cursor.end {
            return None;
        }
        let start = cursor.next_row;
        let end = start.saturating_add(cap).min(cursor.end);
        cursor.next_row = end;
        self.note_admitted(end - start, stop_after);
        Some((start, end))
    }

    /// Count `rows` admitted rows against the scan stop bound.
    pub(super) fn note_admitted(&mut self, rows: usize, stop_after: Option<usize>) {
        self.scan_rows_seen += rows;
        if stop_after.is_some_and(|s| self.scan_rows_seen >= s) {
            self.source_eof = true;
        }
    }

    /// Record the chunk `start..end` as held when its emission stopped inside it.
    pub(super) fn hold_stopped_chunk(&mut self, start: usize, end: usize, stages: usize) {
        if let Some(p) = self.pending_hold.take()
            && let Some(c) = self.cursor.as_mut()
        {
            c.held = Some(HeldChunk {
                start,
                end,
                slot: p.slot,
                next_stage: stages,
                emit_pos: p.emit_pos,
            });
        }
    }
}
