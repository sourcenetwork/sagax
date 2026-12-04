//! `RunMemory` and `PagePool` accounting through the public API: a lent arena dropped while a
//! buffer is out, and a page returned to a pool that did not create it.
mod common;

use std::sync::Arc;

use common::Live;
use sagax_core::Ledger;
use sagax_data::kept::{PAGE_MIN, PagePool, RunMemory};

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

/// A pooled page of another pool is refused while a page of this pool is out, and the own page
/// is still accepted afterwards.
#[test]
fn a_foreign_pooled_page_is_refused_and_the_own_page_is_accepted() {
    let live = Arc::new(Live::default());
    let ledger: Arc<dyn Ledger> = Arc::clone(&live) as Arc<dyn Ledger>;
    let mut mem = RunMemory::default();
    mem.bind(&ledger).unwrap();
    let own = mem.take_page(PAGE_MIN).unwrap();
    let foreign = PagePool::default().take_page(PAGE_MIN).unwrap();
    assert!(mem.give_page(foreign).is_err());
    mem.give_page(own).unwrap();
    mem.end_run(0);
    assert_eq!(live.used_bytes(), 0);
}
