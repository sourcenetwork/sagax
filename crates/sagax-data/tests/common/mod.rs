//! Shared helpers of the kept store tests: a spill store that can patch what it reads, a counting
//! ledger, and a chunk builder.
#![allow(dead_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use sagax_core::{DataType, Ledger, Result, SagaxError, ScalarValue, SpillHandle, SpillStore};
use sagax_data::DataChunk;

/// Counts live bytes and calls; refuses past `limit` when set.
#[derive(Default)]
pub struct Live {
    pub used: AtomicUsize,
    pub calls: AtomicUsize,
    pub limit: Option<usize>,
}

impl Ledger for Live {
    fn try_reserve(&self, bytes: usize) -> Result<()> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let used = self.used.load(Ordering::Relaxed);
        if self.limit.is_some_and(|l| used + bytes > l) {
            return Err(SagaxError::MemoryBudgetExceeded {
                requested: bytes,
                available: self.limit.map_or(0, |l| l.saturating_sub(used)),
            });
        }
        self.used.fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }
    fn release(&self, bytes: usize) {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.used.fetch_sub(bytes, Ordering::Relaxed);
    }
    fn used_bytes(&self) -> usize {
        self.used.load(Ordering::Relaxed)
    }
}

/// The read length a patch applies to, and the (offset, bytes) rewrites.
pub type Patch = (usize, Vec<(usize, Vec<u8>)>);

/// Spill slots as plain vectors. `patch` rewrites bytes of a read that starts at offset 0 and
/// asks for exactly `len` bytes: (len, [(at, bytes)]).
#[derive(Default)]
pub struct Plain {
    slots: Mutex<Vec<Option<Vec<u8>>>>,
    pub patch: Mutex<Option<Patch>>,
}

impl SpillStore for Plain {
    fn create_spill(&self) -> Result<SpillHandle> {
        let mut v = self.slots.lock().unwrap();
        v.push(Some(Vec::new()));
        Ok(SpillHandle(v.len() as u64))
    }
    fn write_spill(&self, h: SpillHandle, bytes: &[u8]) -> Result<()> {
        let mut v = self.slots.lock().unwrap();
        let slot = v
            .get_mut(h.0 as usize - 1)
            .and_then(Option::as_mut)
            .ok_or_else(|| SagaxError::Spill("unknown handle".to_owned()))?;
        slot.extend_from_slice(bytes);
        Ok(())
    }
    fn read_spill(&self, h: SpillHandle, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        let v = self.slots.lock().unwrap();
        let slot = v
            .get(h.0 as usize - 1)
            .and_then(Option::as_ref)
            .ok_or_else(|| SagaxError::Spill("unknown handle".to_owned()))?;
        let at = (offset as usize).min(slot.len());
        let mut out = slot[at..(at + max_len).min(slot.len())].to_vec();
        if let Some((len, patches)) = &*self.patch.lock().unwrap()
            && offset == 0
            && max_len == *len
        {
            for (p, b) in patches {
                out[*p..*p + b.len()].copy_from_slice(b);
            }
        }
        Ok(out)
    }
    fn drop_spill(&self, h: SpillHandle) {
        if let Some(s) = self.slots.lock().unwrap().get_mut(h.0 as usize - 1) {
            *s = None;
        }
    }
}

/// A chunk of `rows` over `schema`, its long strings in the chunk's own arena.
pub fn build(schema: &[DataType], rows: &[Vec<ScalarValue>]) -> DataChunk {
    let mut c = DataChunk::with_schema(schema, rows.len().max(1));
    let DataChunk { columns, arena, .. } = &mut c;
    for r in rows {
        for (col, v) in columns.iter_mut().zip(r) {
            col.push_scalar(v, arena).unwrap();
        }
    }
    c.row_count = rows.len();
    c.selection.reset_flat(rows.len());
    c
}
