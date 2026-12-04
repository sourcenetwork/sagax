//! Zero-copy SAGAX column views over the shared Arrow pages, plus the catalog describing them.

use std::sync::Arc;

use datafusion::arrow::array::{Array, AsArray, RecordBatch};
use datafusion::arrow::datatypes::{DataType as ArrowType, Float64Type, Int64Type};
use sagax::{
    CheckedBatch, CollectionId, CollectionSchema, ColumnBatch, ColumnBufferRef, DataType, FieldId,
    FieldSchema, MemoryCatalog,
};

use crate::Error;

/// `orders`: id, cust_id, dept, amount, sort_key, country.
pub const ORDERS: CollectionId = CollectionId(1);
/// `customers`: cust_id, tier.
pub const CUSTOMERS: CollectionId = CollectionId(2);
/// Host-side partial aggregates: dept, cnt, sum.
pub const PARTIALS: CollectionId = CollectionId(3);

fn collection(id: CollectionId, name: &str, fields: &[(&str, DataType)]) -> CollectionSchema {
    CollectionSchema {
        id,
        name: name.to_owned(),
        fields: fields
            .iter()
            .enumerate()
            .map(|(i, (n, t))| FieldSchema {
                id: FieldId(i as u32),
                name: (*n).to_owned(),
                data_type: t.clone(),
                nullable: false,
            })
            .collect(),
    }
}

/// Catalog with `orders`, `customers` and `partials`, all non-nullable.
pub fn catalog() -> Arc<MemoryCatalog> {
    let mut cat = MemoryCatalog::new(1);
    cat.insert_collection(collection(
        ORDERS,
        "orders",
        &[
            ("id", DataType::String),
            ("cust_id", DataType::Int64),
            ("dept", DataType::Int64),
            ("amount", DataType::Float64),
            ("sort_key", DataType::Float64),
            ("country", DataType::String),
        ],
    ));
    cat.insert_collection(collection(
        CUSTOMERS,
        "customers",
        &[("cust_id", DataType::Int64), ("tier", DataType::Int64)],
    ));
    cat.insert_collection(collection(
        PARTIALS,
        "partials",
        &[
            ("dept", DataType::Int64),
            ("cnt", DataType::Int64),
            ("sum", DataType::Float64),
        ],
    ));
    Arc::new(cat)
}

/// One page as lent column buffers, precomputed outside any timed region.
pub struct PageView<'a> {
    cols: [(FieldId, ColumnBufferRef<'a>); MAX_COLS],
    n: usize,
    len: usize,
}

const MAX_COLS: usize = 6;

const FILLER: (FieldId, ColumnBufferRef<'static>) = (FieldId(0), ColumnBufferRef::Null { len: 0 });

impl<'a> PageView<'a> {
    /// The page as a `ColumnBatch` for `ResumeInput::Batch`.
    pub fn batch(&self) -> ColumnBatch<'_> {
        ColumnBatch {
            columns: &self.cols[..self.n],
            len: self.len,
        }
    }

    /// The page checked once, as the proof `ResumeInput::CheckedBatch` takes.
    pub fn checked(&self) -> Result<CheckedBatch<'_>, Error> {
        Ok(self.batch().checked()?)
    }

    /// View over host-owned columns (partial aggregates, top-k rows) with field ids
    /// `first_field..`; `len` rows each. Never allocates.
    pub fn from_columns(
        first_field: u32,
        cols: impl IntoIterator<Item = ColumnBufferRef<'a>>,
        len: usize,
    ) -> Self {
        let mut out = Self {
            cols: [FILLER; MAX_COLS],
            n: 0,
            len,
        };
        for (i, c) in cols.into_iter().take(MAX_COLS).enumerate() {
            out.cols[i] = (FieldId(first_field + i as u32), c);
            out.n += 1;
        }
        out
    }

    fn of(batch: &'a RecordBatch) -> Result<Self, Error> {
        if batch.num_columns() > MAX_COLS {
            return Err("page has more columns than a PageView holds".into());
        }
        let mut bufs = Vec::with_capacity(batch.num_columns());
        for a in batch.columns() {
            if a.null_count() != 0 {
                return Err("shared pages must not contain NULLs".into());
            }
            // Every buffer belongs to this page alone. Empty validity means all valid.
            bufs.push(match a.data_type() {
                ArrowType::Int64 => ColumnBufferRef::Int64 {
                    values: a.as_primitive::<Int64Type>().values(),
                    validity: &[],
                },
                ArrowType::Float64 => ColumnBufferRef::Float64 {
                    values: a.as_primitive::<Float64Type>().values(),
                    validity: &[],
                },
                ArrowType::Utf8 => {
                    let s = a.as_string::<i32>();
                    ColumnBufferRef::Utf8 {
                        offsets: s.value_offsets(),
                        data: s.value_data(),
                        validity: &[],
                    }
                }
                other => return Err(format!("unsupported column type {other}").into()),
            });
        }
        Ok(Self::from_columns(0, bufs, batch.num_rows()))
    }
}

/// Views of every page, in page order.
pub fn views(pages: &[RecordBatch]) -> Result<Vec<PageView<'_>>, Error> {
    pages.iter().map(PageView::of).collect()
}
