//! Vectorized data structures, zero-copy views, row layouts, lent column batches,
//! and normalized byte sort keys for `sagax`.
//!
//! Both row-store pages and Arrow-compatible column batches materialize into
//! [`DataChunk`]s of up to [`DEFAULT_CHUNK_CAP`] (1,024) rows using 16-byte
//! [`StringView`] values, LSB-first [`ValidityBitmap`]s, and [`SelectionVector`]s.

pub mod bitmap;
pub mod buf;
pub mod cell;
pub mod input;
pub mod kept;
pub mod layout;
pub mod native;
pub mod sort_key;
pub mod string_view;
pub mod vector;

pub use bitmap::{SelectionMode, SelectionVector, ValidityBitmap};
pub use buf::Buf;
pub use cell::{CellRef, RowRef, Rows};
pub use input::{CheckedBatch, ColumnBatch, ColumnBufferRef, RowEntry, RowPage};
pub use layout::{
    DecodeMiss, DecodeScratch, DecodeTarget, FallbackDecoder, FallbackRow, FieldEncoding,
    LayoutDecoder, LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutRegistry,
    LayoutSpec, NativeWalk, TaggedPartHeader,
};
pub use sort_key::SortKeyEncoder;
pub use string_view::{ChunkArena, StringView};
pub use vector::{ColumnData, ColumnVector, DataChunk};

/// Default chunk size in rows, keeping working vectors inside L1/L2 CPU cache.
pub const DEFAULT_CHUNK_CAP: usize = 1024;
