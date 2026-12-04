//! Run-owned memory: the page pool every run-lifetime byte comes from.
//!
//! Every buffer is charged to the engine ledger before it exists and released through the same
//! seam. The ledger is written only on a pool miss, per large value, once at the end of a run and
//! once at drop, so a warm run makes no ledger call per row or per chunk.

mod pool;

pub use pool::{ChargedVec, PAGE_MAX, PAGE_MIN, PageBuf, PagePool, RunMemory};
