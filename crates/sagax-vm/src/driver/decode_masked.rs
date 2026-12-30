//! Row-page and pre-masked page (`ResumeInput::MaskedPage`) admission and decoding.

use sagax_core::{Result, SagaxError, ScalarValue};
use sagax_data::{RowPage, SelectionVector};

use super::cursor::{HeldSource, InputId};
use super::pools::Slot;
use super::scratch::LedgerBuf;
use super::sinks::chunk_to_rows;
use super::{AccessGateMode, DriverCore, KeysRequest, PipeStageWait, RowSink, Step};
use crate::bytecode::{BytecodeProgram, PipelineSource};

/// Pre-mask source for one decoded chunk.
#[derive(Clone, Copy)]
pub(super) enum ChunkMask<'a> {
    /// No mask applies (plain page, or a masked chunk whose bits are all ones).
    None,
    /// Word-aligned slice borrowed directly from the host's page mask with zero copying.
    Borrowed(&'a [u64]),
    /// Shifted bit range extracted into `DriverScratch::pre_mask_words`.
    Scratch,
}

/// Count set bits in `0..len` of a word-aligned `words` slice.
#[inline]
fn count_aligned_ones(words: &[u64], len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let full = len / 64;
    let mut ones = 0usize;
    for &w in &words[..full] {
        ones += w.count_ones() as usize;
    }
    let rem = len % 64;
    if rem > 0 {
        let mask = (1u64 << rem) - 1;
        ones += (words.get(full).copied().unwrap_or(0) & mask).count_ones() as usize;
    }
    ones
}

/// Extract `len` LSB-first bits starting at `bit_start` from `src` into ledger-charged `dst`.
/// Returns the number of set bits extracted.
fn extract_bit_range(
    src: &[u64],
    bit_start: usize,
    len: usize,
    dst: &mut LedgerBuf<u64>,
) -> Result<usize> {
    let wc = len.div_ceil(64);
    dst.clear();
    dst.resize(wc, 0)?;
    if len == 0 {
        return Ok(0);
    }
    let word_off = bit_start / 64;
    let bit_off = bit_start % 64;
    let mut ones = 0usize;
    for (i, out_w) in dst.as_mut_slice().iter_mut().enumerate() {
        let lo = src.get(word_off + i).copied().unwrap_or(0);
        let mut w = if bit_off == 0 {
            lo
        } else {
            let hi = src.get(word_off + i + 1).copied().unwrap_or(0);
            (lo >> bit_off) | (hi << (64 - bit_off))
        };
        if i + 1 == wc {
            let rem = len % 64;
            if rem > 0 {
                w &= (1u64 << rem) - 1;
            }
        }
        *out_w = w;
        ones += w.count_ones() as usize;
    }
    Ok(ones)
}

#[cfg(debug_assertions)]
fn debug_assert_selection_subset_of_mask(sel: &SelectionVector, mask: &[u64], len: usize) {
    for pos in 0..sel.len() {
        let r = sel.get(pos) as usize;
        debug_assert!(
            r < len && ((mask.get(r / 64).copied().unwrap_or(0) >> (r % 64)) & 1) != 0,
            "decoded selection row {r} was denied by MaskedPage pre-mask"
        );
    }
}

impl DriverCore<'_> {
    /// Prepare the chunk mask for `start..start+len` of a `MaskedPage`, returning `(allowed, mask)`.
    /// Word-aligned chunks borrow directly from `page_mask` without copying; chunks where every
    /// bit is 1 return `ChunkMask::None` so they take the plain decode path.
    fn prepare_chunk_mask<'m>(
        &mut self,
        page_mask: &'m [u64],
        start: usize,
        len: usize,
    ) -> Result<(usize, ChunkMask<'m>)> {
        if start.is_multiple_of(64) {
            let wc = len.div_ceil(64);
            let wstart = start / 64;
            let words = &page_mask[wstart..wstart + wc];
            if SelectionVector::bitmap_all_ones(words, len) {
                return Ok((len, ChunkMask::None));
            }
            let allowed = count_aligned_ones(words, len);
            return Ok((allowed, ChunkMask::Borrowed(words)));
        }
        let allowed = extract_bit_range(page_mask, start, len, &mut self.scratch.pre_mask_words)?;
        if allowed == len {
            Ok((len, ChunkMask::None))
        } else {
            Ok((allowed, ChunkMask::Scratch))
        }
    }

    pub(super) fn process_page(
        &mut self,
        prog: &BytecodeProgram,
        (page, pre_mask): (RowPage<'_>, Option<&[u64]>),
        fresh: bool,
        stop_after: Option<usize>,
        budget_left: &mut usize,
        sink: &mut dyn RowSink,
    ) -> Result<Option<Step>> {
        let pipe_idx = self.scratch.state.pipeline_idx;
        let pipe = &prog.pipelines[pipe_idx];
        let source = &pipe.source;
        let stages = pipe.stages.len();
        let cap = self.chunk_cap();

        // A mask supplied by the host is always binding at decode. Precomputed `pre_mask_skip_gate`
        // decides only whether a scan-level `_version` gate can be skipped in `Filter` mode.
        let apply_mask = if let Some(mask) = pre_mask {
            let need_words = page.entries.len().div_ceil(64);
            if mask.len() < need_words {
                return Err(SagaxError::Protocol(format!(
                    "MaskedPage bitmask too short: got {} words for {} entries",
                    mask.len(),
                    page.entries.len()
                )));
            }
            true
        } else {
            false
        };
        let skip_gate_stage = if apply_mask && self.access_mode == AccessGateMode::Filter {
            pipe.pre_mask_skip_gate
        } else {
            None
        };

        let effective_stop_after = if apply_mask {
            if stop_after.is_some_and(|s| self.scan_rows_seen >= s) {
                Some(self.scan_rows_seen)
            } else {
                None
            }
        } else {
            stop_after
        };
        if fresh {
            self.open_cursor(
                InputId::page(&page, pre_mask),
                page.entries.len(),
                effective_stop_after,
            );
        }
        self.scratch.pending_hold = None;
        if let Some(step) = self.emit_held(prog, sink)? {
            return Ok(Some(step));
        }
        let mismatch = || {
            SagaxError::Protocol(
                "resume was given a different page before the current one was finished".to_owned(),
            )
        };
        if let PipelineSource::IndexScan {
            fetch_docs: true,
            collection,
            key_fields,
            ..
        } = source
        {
            // The documents are fetched for the whole page at once: it is one chunk.
            let admitted = if apply_mask {
                self.admit_chunk_uncounted(usize::MAX, budget_left)
            } else {
                self.admit_chunk(usize::MAX, stop_after, budget_left)
            };
            let Some((start, end)) = admitted else {
                return Ok(self.yield_if_open());
            };
            let entries = page.entries.get(start..end).ok_or_else(mismatch)?;
            let chunk_mask = if let Some(mask) = pre_mask {
                let (allowed, cm) = self.prepare_chunk_mask(mask, start, entries.len())?;
                if allowed == 0 {
                    return Ok(self.yield_if_open());
                }
                self.note_admitted(allowed, stop_after);
                cm
            } else {
                ChunkMask::None
            };
            let _ = self.decode_row_chunk_into_scratch(prog, source, entries, chunk_mask)?;
            let chunk = self.scratch.pools.chunk(pipe_idx, Slot::Source);
            if chunk.selection.is_empty() {
                chunk.reset();
                return Ok(self.yield_if_open());
            }
            let rows = chunk_to_rows(chunk);
            let keys: Vec<ScalarValue> = rows
                .iter()
                .map(|r| r.first().cloned().unwrap_or(ScalarValue::Null))
                .collect();
            self.scratch.wait = PipeStageWait::WaitingIndexDocs {
                requested_keys: keys.clone(),
            };
            self.scratch.state.stats.steps_requested += 1;
            return Ok(Some(Step::NeedKeys(KeysRequest {
                collection: *collection,
                keys,
                projection: key_fields.clone(),
            })));
        }

        loop {
            let admitted = if apply_mask {
                self.admit_chunk_uncounted(cap, budget_left)
            } else {
                self.admit_chunk(cap, stop_after, budget_left)
            };
            let Some((start, end)) = admitted else {
                break;
            };
            let slice = page.entries.get(start..end).ok_or_else(mismatch)?;
            let chunk_mask = if let Some(mask) = pre_mask {
                let (allowed, cm) = self.prepare_chunk_mask(mask, start, slice.len())?;
                if allowed == 0 {
                    continue;
                }
                self.note_admitted(allowed, stop_after);
                cm
            } else {
                ChunkMask::None
            };
            let next_stage_idx =
                self.decode_row_chunk_into_scratch(prog, source, slice, chunk_mask)?;
            #[cfg(debug_assertions)]
            match chunk_mask {
                ChunkMask::None => {}
                ChunkMask::Borrowed(words) => {
                    let sel = &self
                        .scratch
                        .pools
                        .chunk_ref(pipe_idx, Slot::Source)
                        .selection;
                    debug_assert_selection_subset_of_mask(sel, words, slice.len());
                }
                ChunkMask::Scratch => {
                    let sel = &self
                        .scratch
                        .pools
                        .chunk_ref(pipe_idx, Slot::Source)
                        .selection;
                    debug_assert_selection_subset_of_mask(
                        sel,
                        self.scratch.pre_mask_words.as_slice(),
                        slice.len(),
                    );
                }
            }
            if self
                .scratch
                .pools
                .chunk_ref(pipe_idx, Slot::Source)
                .selection
                .is_empty()
            {
                self.scratch.pools.chunk(pipe_idx, Slot::Source).reset();
                continue;
            }
            if let Some(step) = self.run_chunk_through_stages(
                prog,
                Slot::Source,
                next_stage_idx,
                true,
                skip_gate_stage,
                sink,
            )? {
                self.hold_stopped_chunk(start, end, stages, HeldSource::Page(slice));
                return Ok(Some(step));
            }
            if self.source_eof {
                if let Some(c) = self.scratch.cursor.as_mut() {
                    c.next_row = c.end;
                }
                break;
            }
        }
        Ok(self.yield_if_open())
    }
}
