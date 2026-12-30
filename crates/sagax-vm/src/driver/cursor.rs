//! Continuation inside one input: the cursor a driver keeps over the page or batch it is working
//! through, and the entry rules that tie each call to that input.
//!
//! The host keeps the page or batch it delivered and passes it again on every call until the
//! driver asks for the next one, except on a call that answers a keyed lookup or a host step. The
//! cursor records which input that is (by identity, never by content), how far it was admitted and
//! the one chunk, if any, whose rows were only partly emitted. Plain fields: no hashing and no
//! allocation on a warm run. A run that never stops inside an input pays a handful of compares per
//! call; a held chunk adds one exact compare of the addresses and lengths its views point into
//! (the held entries of a page, the column buffers of a batch), recorded once per stop.

use sagax_core::{Result, SagaxError};
use sagax_data::{ColumnBatch, ColumnBufferRef, RowEntry, RowPage};

use super::pools::Slot;
use super::{DriverCore, PipeStageWait, ResumeInput, Step};

/// Identity of a delivered page or batch: where it lives and how long it is, never what it holds.
/// Addresses are kept as integers: they are compared and never dereferenced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InputId {
    Page {
        page_id: u64,
        entries: usize,
        len: usize,
        mask: Option<(usize, usize)>,
    },
    Batch {
        columns: usize,
        ncols: usize,
        len: usize,
    },
}

impl InputId {
    /// The identity of a row page (and optional pre-mask slice).
    pub(super) fn page(p: &RowPage<'_>, mask: Option<&[u64]>) -> Self {
        Self::Page {
            page_id: p.page_id,
            entries: p.entries.as_ptr() as usize,
            len: p.entries.len(),
            mask: mask.map(|m| (m.as_ptr() as usize, m.len())),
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
            ResumeInput::Page(p) => Some(Self::page(p, None)),
            ResumeInput::MaskedPage { page: p, mask } => Some(Self::page(p, Some(mask))),
            other => other.lent_batch().map(|(b, _)| Self::batch(b)),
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
    /// Stage the chunk resumes at: the number of stages for an emission stop, or the probe stage
    /// of a join that stopped inside the chunk (see `join.rs`).
    pub(super) next_stage: usize,
    /// Position, in selection order, of the next row to emit.
    pub(super) emit_pos: usize,
}

/// The input a held chunk's views point into, seen through the addresses and lengths of the bytes
/// behind them.
#[derive(Clone, Copy)]
pub(super) enum HeldSource<'a, 'b> {
    /// The entries of the held chunk's rows.
    Page(&'a [RowEntry<'b>]),
    /// The whole batch: its columns are bound by buffer, not by row.
    Batch(&'a ColumnBatch<'b>),
}

fn slice_words<T>(s: &[T], f: &mut impl FnMut(usize)) {
    f(s.as_ptr() as usize);
    f(s.len());
}

fn buffer_words(col: &ColumnBufferRef<'_>, f: &mut impl FnMut(usize)) {
    match col {
        ColumnBufferRef::Bool { bits, validity } => {
            slice_words(bits, f);
            slice_words(validity, f);
        }
        ColumnBufferRef::Int64 { values, validity }
        | ColumnBufferRef::Timestamp { values, validity } => {
            slice_words(values, f);
            slice_words(validity, f);
        }
        ColumnBufferRef::Float64 { values, validity } => {
            slice_words(values, f);
            slice_words(validity, f);
        }
        ColumnBufferRef::Utf8 {
            offsets,
            data,
            validity,
        }
        | ColumnBufferRef::Binary {
            offsets,
            data,
            validity,
        } => {
            slice_words(offsets, f);
            slice_words(data, f);
            slice_words(validity, f);
        }
        ColumnBufferRef::FixedVector { data, validity, .. } => {
            slice_words(data, f);
            slice_words(validity, f);
        }
        ColumnBufferRef::Json { values, validity } => {
            slice_words(values, f);
            slice_words(validity, f);
        }
        ColumnBufferRef::Null { len } => f(*len),
        ColumnBufferRef::List {
            offsets,
            child,
            validity,
        } => {
            slice_words(offsets, f);
            buffer_words(child, f);
            slice_words(validity, f);
        }
    }
}

impl HeldSource<'_, '_> {
    /// Feed `f` the address and length words that identify the bytes the held chunk points into.
    pub(super) fn words(self, f: &mut impl FnMut(usize)) {
        match self {
            Self::Page(entries) => {
                for e in entries {
                    slice_words(e.key, f);
                    slice_words(e.value, f);
                }
            }
            Self::Batch(b) => {
                for (_, col) in b.columns {
                    buffer_words(col, f);
                }
            }
        }
    }

    /// Whether these words equal `stored`, exactly.
    fn equals(self, stored: &[usize]) -> bool {
        let mut i = 0;
        let mut same = true;
        self.words(&mut |w| {
            same &= stored.get(i) == Some(&w);
            i += 1;
        });
        same && i == stored.len()
    }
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
    /// The probe stage a join stopped in, for a hold that resumes the probe; `None` for an
    /// emission stop.
    pub(super) stage: Option<usize>,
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
            PipeStageWait::Failed(err) => return Err(SagaxError::clone(err)),
            PipeStageWait::WaitingKeysLookup { .. }
            | PipeStageWait::WaitingIndexDocs { .. }
            | PipeStageWait::WaitingHostStep { .. }
            | PipeStageWait::WaitingAccessMask { .. } => return Ok(false),
            PipeStageWait::WaitingPage => {
                if input.is_some() {
                    self.scratch.release_lent();
                    self.scratch.cursor = None;
                }
                return Ok(input.as_ref().is_some_and(|i| InputId::of(i).is_some()));
            }
            _ => {}
        }
        match input.as_ref().map(InputId::of) {
            Some(Some(id)) => match &self.scratch.cursor {
                None if self.at_run_start() => return Ok(true),
                Some(c) if c.id == id => {
                    if !c.rows_left() {
                        *input = None;
                    } else if let Some(inp) = input.as_ref() {
                        let same = match (inp, &c.held) {
                            (
                                ResumeInput::Page(p) | ResumeInput::MaskedPage { page: p, .. },
                                Some(h),
                            ) => p.entries.get(h.start..h.end).is_some_and(|e| {
                                HeldSource::Page(e).equals(&self.scratch.held_ident)
                            }),
                            // Every call that continues a batch verifies its buffers, held chunk
                            // or not: the bind reads them again.
                            (other, _) => other.lent_batch().is_none_or(|(b, _)| {
                                HeldSource::Batch(b).equals(&self.scratch.batch_ident)
                            }),
                        };
                        if !same {
                            return Err(SagaxError::Protocol(
                                "resume was given a different page before the current one was finished"
                                    .to_owned(),
                            ));
                        }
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

    /// Whether no page was requested or delivered yet in this run, so the first input opens the
    /// cursor as if a page request were outstanding.
    fn at_run_start(&self) -> bool {
        self.scratch.state.pipeline_idx == 0
            && self.page_cursor == 0
            && self.scratch.cursor.is_none()
    }

    /// Whether the current input still has rows to admit or emit.
    pub(super) fn input_open(&self) -> bool {
        self.scratch
            .cursor
            .as_ref()
            .is_some_and(InputCursor::rows_left)
    }

    /// Whether the current pipeline's source is exhausted and all of its rows were taken.
    pub(super) fn can_finish(&self) -> bool {
        self.source_eof
            && self.pending_chunks.is_empty()
            && !self.input_open()
            && self.scratch.join.holds.is_empty()
    }

    /// Admit the next chunk of at most `cap` rows of the current input: returns its row range and
    /// counts it as seen by the scan.
    pub(super) fn admit_next(
        &mut self,
        cap: usize,
        stop_after: Option<usize>,
    ) -> Option<(usize, usize)> {
        if self.source_eof {
            return None;
        }
        let cursor = self.scratch.cursor.as_mut()?;
        if cursor.next_row >= cursor.end {
            return None;
        }
        let start = cursor.next_row;
        let end = start.saturating_add(cap).min(cursor.end);
        cursor.next_row = end;
        self.note_admitted(end - start, stop_after);
        Some((start, end))
    }

    /// Admit the next chunk like [`Self::admit_next`], only while the call has budget, and charge
    /// the chunk's rows to it: one subtraction per chunk, so a call admits at most
    /// `budget + cap - 1` rows.
    pub(super) fn admit_chunk(
        &mut self,
        cap: usize,
        stop_after: Option<usize>,
        budget_left: &mut usize,
    ) -> Option<(usize, usize)> {
        if *budget_left == 0 {
            return None;
        }
        let (start, end) = self.admit_next(cap, stop_after)?;
        *budget_left = budget_left.saturating_sub(end - start);
        Some((start, end))
    }

    /// Admit the next chunk of at most `cap` rows while the call has budget without incrementing
    /// `scan_rows_seen`: used for pre-masked pages where only allowed rows count toward scan limits.
    pub(super) fn admit_chunk_uncounted(
        &mut self,
        cap: usize,
        budget_left: &mut usize,
    ) -> Option<(usize, usize)> {
        if *budget_left == 0 || self.source_eof {
            return None;
        }
        let cursor = self.scratch.cursor.as_mut()?;
        if cursor.next_row >= cursor.end {
            return None;
        }
        let start = cursor.next_row;
        let end = start.saturating_add(cap).min(cursor.end);
        cursor.next_row = end;
        *budget_left = budget_left.saturating_sub(end - start);
        Some((start, end))
    }

    /// The step that ends a call whose budget ran out before the current input did.
    pub(super) fn yield_if_open(&self) -> Option<Step> {
        self.input_open().then_some(Step::Yield)
    }

    /// Count `rows` admitted rows against the scan stop bound.
    pub(super) fn note_admitted(&mut self, rows: usize, stop_after: Option<usize>) {
        self.scan_rows_seen += rows;
        if stop_after.is_some_and(|s| self.scan_rows_seen >= s) {
            self.source_eof = true;
        }
    }

    /// Record the chunk `start..end` as held when its emission stopped inside it, with the
    /// identity of the bytes its views point into so the next call can verify the host passed the
    /// same input.
    pub(super) fn hold_stopped_chunk(
        &mut self,
        start: usize,
        end: usize,
        stages: usize,
        source: HeldSource<'_, '_>,
    ) {
        if let Some(p) = self.scratch.pending_hold.take()
            && let Some(c) = self.scratch.cursor.as_mut()
        {
            // vertexia: the pooled words are not charged to the ledger (4 words per held page row,
            // a few per batch column); charge them with the other pooled scratch if that matters.
            // A batch is verified on every call against `batch_ident`, recorded at open.
            if let HeldSource::Page(_) = source {
                let words = &mut self.scratch.held_ident;
                words.clear();
                source.words(&mut |w| words.push(w));
            }
            c.held = Some(HeldChunk {
                start,
                end,
                slot: p.slot,
                next_stage: p.stage.unwrap_or(stages),
                emit_pos: p.emit_pos,
            });
        }
    }
}
