//! The places a nested value is serialized to: a charged scratch that keeps only values that
//! fit a page, a page buffer, and a spill slot written in blocks. Each takes the stored form
//! piece by piece, so a value is never held whole outside the buffer it is destined for.

use sagax_core::{Result, SagaxError, SpillHandle, SpillStore};

use super::codec::Sink;
use super::layout::LARGE_MIN;
use super::pool::{ChargedVec, PAGE_MIN, PageBuf, RunMemory};

pub(super) fn no_fit() -> SagaxError {
    SagaxError::Execution("a value does not fit the memory page it was given".to_owned())
}

/// Serializes one value, measuring it whole but keeping its bytes in the scratch only while it is
/// no longer than [`LARGE_MIN`]: a longer value leaves the scratch as it was and is written again
/// straight to its destination.
pub(super) struct Probe<'a> {
    scratch: &'a mut ChargedVec<u8>,
    mem: &'a mut RunMemory,
    start: usize,
    len: u64,
}

impl<'a> Probe<'a> {
    /// A probe appending to `scratch`, which grows through `mem`.
    pub(super) fn new(scratch: &'a mut ChargedVec<u8>, mem: &'a mut RunMemory) -> Self {
        let start = scratch.len();
        Self {
            scratch,
            mem,
            start,
            len: 0,
        }
    }

    /// The length of the value written, kept or not.
    pub(super) fn finish(self) -> u64 {
        self.len
    }
}

impl Sink for Probe<'_> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        let kept = self.len <= LARGE_MIN as u64;
        self.len += bytes.len() as u64;
        if !kept {
            return Ok(());
        }
        if self.len > LARGE_MIN as u64 {
            self.scratch.truncate(self.start);
            return Ok(());
        }
        if !self.scratch.extend_within(bytes) {
            let extra = bytes.len().max(self.scratch.len()).max(PAGE_MIN);
            self.mem.reserve_vec(self.scratch, extra)?;
            if !self.scratch.extend_within(bytes) {
                return Err(no_fit());
            }
        }
        Ok(())
    }
}

/// Serializes one value straight into a fresh exact buffer.
pub(super) struct PageSink {
    buf: PageBuf,
    at: usize,
}

impl PageSink {
    /// A sink writing from the start of `buf`.
    pub(super) fn new(buf: PageBuf) -> Self {
        Self { buf, at: 0 }
    }

    /// Check exactly `len` bytes were written, so the rounding tail is the buffer's own zeros.
    pub(super) fn check(&self, len: usize) -> Result<()> {
        if self.at == len {
            Ok(())
        } else {
            Err(no_fit())
        }
    }

    /// The buffer, written or not.
    pub(super) fn into_buf(self) -> PageBuf {
        self.buf
    }
}

impl Sink for PageSink {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        self.buf.write_at(self.at, bytes)?;
        self.at += bytes.len();
        Ok(())
    }
}

const BLOCK: usize = 4096;

/// Serializes one value into a spill slot, in blocks of [`BLOCK`] bytes (a longer piece goes
/// through whole), so a value larger than the budget is written without being held.
pub(super) struct SpillSink<'a> {
    spill: &'a dyn SpillStore,
    handle: SpillHandle,
    buf: [u8; BLOCK],
    n: usize,
    written: u64,
}

impl<'a> SpillSink<'a> {
    /// A sink appending to `handle`.
    pub(super) fn new(spill: &'a dyn SpillStore, handle: SpillHandle) -> Self {
        Self {
            spill,
            handle,
            buf: [0; BLOCK],
            n: 0,
            written: 0,
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.n > 0 {
            let b = self.buf.get(..self.n).ok_or_else(no_fit)?;
            self.spill.write_spill(self.handle, b)?;
            self.written += self.n as u64;
            self.n = 0;
        }
        Ok(())
    }

    /// Write what is buffered and return the bytes written in all.
    pub(super) fn finish(mut self) -> Result<u64> {
        self.flush()?;
        Ok(self.written)
    }
}

impl Sink for SpillSink<'_> {
    fn put(&mut self, mut bytes: &[u8]) -> Result<()> {
        while !bytes.is_empty() {
            if self.n == 0 && bytes.len() >= BLOCK {
                self.spill.write_spill(self.handle, bytes)?;
                self.written += bytes.len() as u64;
                return Ok(());
            }
            let take = (BLOCK - self.n).min(bytes.len());
            let (head, rest) = bytes.split_at(take);
            self.buf
                .get_mut(self.n..self.n + take)
                .ok_or_else(no_fit)?
                .copy_from_slice(head);
            self.n += take;
            bytes = rest;
            if self.n == BLOCK {
                self.flush()?;
            }
        }
        Ok(())
    }
}
