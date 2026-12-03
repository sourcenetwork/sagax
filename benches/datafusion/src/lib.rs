//! SAGAX vs Apache DataFusion at scale: one copy of the data, both engines, one checksum.
//!
//! Modules: [`data`] generates the shared pages, [`sagax_side`] and [`df_side`] run the five
//! queries, [`checksum`] validates results, [`harness`] measures, and [`report`] prints.

pub mod checksum;
pub mod config;
pub mod data;
pub mod df_side;
pub mod harness;
pub mod merge;
pub mod report;
pub mod sagax_side;

/// Error type shared by the harness.
pub type Error = Box<dyn std::error::Error + Send + Sync>;
