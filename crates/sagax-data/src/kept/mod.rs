//! Run-owned memory: the page pool every run-lifetime byte comes from.
//!
//! Every buffer is charged to the engine ledger before it exists and released through the same
//! seam. The ledger is written only on a pool miss, per large value, once at the end of a run and
//! once at drop, so a warm run makes no ledger call per row or per chunk.
//!
//! [`KeptStore`] keeps rows in charged, columnar pages built on that pool: append, gather,
//! spill, read back and release. See its module for the page layout and invariants.

mod append;
mod codec;
mod extreme;
mod gather;
mod layout;
mod place;
mod pool;
mod region;
mod sink;
mod spill;
mod store;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_extreme;
#[cfg(test)]
mod tests_more;
#[cfg(test)]
mod tests_region;

pub use append::{AppendSrc, KeyCol, KeySpec};
pub use extreme::EXTREME_WIDTH;
pub use layout::{NO_CUT, RowAddr};
pub use pool::{ChargedVec, PAGE_MAX, PAGE_MIN, PageBuf, PagePool, RunMemory, page_size_for};
pub use store::{KeptConfig, KeptStore};
