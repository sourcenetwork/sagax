//! A spilled page read back with its String slot naming a Bytes column's large value must be
//! refused: the large value is not in memory, so only the page's own record can say that a string
//! column wrote it, and without that a damaged page would hand out a `&str` that is not UTF-8.
mod common;

use std::sync::Arc;

use common::{Plain, build};
use sagax_core::{DataType, Ledger, ScalarValue, UnlimitedLedger};
use sagax_data::kept::{AppendSrc, KeptConfig, KeptStore, RowAddr, RunMemory};

const LARGE_BIT: u32 = 1 << 31;

fn find_slot(page: &[u8], len: u32, idx: u32) -> usize {
    let want_len = len.to_le_bytes();
    let want_loc = (LARGE_BIT | idx).to_le_bytes();
    let hits: Vec<usize> = (0..page.len().saturating_sub(12))
        .step_by(8)
        .filter(|&p| page[p..p + 4] == want_len && page[p + 8..p + 12] == want_loc)
        .collect();
    assert_eq!(hits.len(), 1, "slot of len {len} idx {idx}: {hits:?}");
    hits[0]
}

#[test]
fn a_string_slot_naming_a_bytes_large_value_is_refused_when_the_page_is_read_back() {
    let ledger: Arc<dyn Ledger> = Arc::new(UnlimitedLedger::new());
    let mut mem = RunMemory::default();
    mem.bind(&ledger).unwrap();
    let spill = Plain::default();
    // A budget below the values: both go straight to the spill store, never into memory.
    let mut store = KeptStore::new(
        &[DataType::String, DataType::Bytes],
        KeptConfig {
            rows_per_page: 8,
            budget: 64 * 1024,
            key_bound: 0,
        },
    )
    .unwrap();
    let (s_len, b_len) = (300_001usize, 300_017usize);
    let text = "s".repeat(s_len);
    let bytes = vec![0xFFu8; b_len];
    let src = build(
        &[DataType::String, DataType::Bytes],
        &[vec![ScalarValue::String(text), ScalarValue::Bytes(bytes)]],
    );
    let mut addrs = [RowAddr::new(0, 0); 1];
    // SAFETY: the chunk is alive and its one string is UTF-8.
    let n = unsafe {
        store.append_selected(
            &AppendSrc {
                chunk: &src,
                from: 0,
                cols: &[0, 1],
                keys: None,
            },
            &mut mem,
            &spill,
            &mut addrs,
        )
    }
    .unwrap();
    assert_eq!(n, 1);
    let a = addrs[0];

    let page = store.page_bytes(a.page()).unwrap().to_vec();
    let s_at = find_slot(&page, s_len as u32, 0);
    let b_at = find_slot(&page, b_len as u32, 1);
    store.spill_page(a.page(), &mut mem, &spill).unwrap();

    // The spill store gives the page back with the String slot a copy of the Bytes slot.
    *spill.patch.lock().unwrap() = Some((page.len(), vec![(s_at, page[b_at..b_at + 16].to_vec())]));
    assert!(store.read_page(a.page(), &mut mem, &spill).is_err());
    assert!(store.is_spilled(a.page()), "a refused page stays in spill");
}
