//! `RunMemory` and `PagePool` accounting through the public API: a lent arena dropped while a
//! buffer is out.
mod common;

use std::sync::Arc;

use common::Live;
use sagax_core::Ledger;
use sagax_data::kept::RunMemory;

/// A lent arena dropped while a buffer is out releases its own charge only: the buffer stays
/// charged, can be returned, and the ledger is balanced after it.
#[test]
fn a_dropped_lent_arena_leaves_a_live_buffer_charged() {
    let live = Arc::new(Live {
        limit: Some(4 << 20),
        ..Live::default()
    });
    let ledger: Arc<dyn Ledger> = Arc::clone(&live) as Arc<dyn Ledger>;
    let mut mem = RunMemory::default();
    mem.bind(&ledger).unwrap();
    let held = mem.take_exact(2 << 20).unwrap();
    drop(mem.lend_arena().unwrap());
    assert_eq!(live.used_bytes(), held.len_bytes());
    mem.bind(&ledger).unwrap();
    assert_eq!(live.used_bytes(), held.len_bytes());
    mem.give_page(held).unwrap();
    assert_eq!(live.used_bytes(), 0);
    mem.end_run(usize::MAX);
    assert_eq!(live.used_bytes(), 0);
}
