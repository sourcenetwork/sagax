//! Key hashing and key equality of the join table: the chunk hash is `hash_key_columns`, and two
//! keys are equal when every column is `total_cmp` equal, as in the reference. Equality crosses
//! types only between Int64 and Float64; a NULL never matches.

use core::cmp::Ordering;

use sagax_core::types::{canon_f64_bits, cmp_i64_f64};
use sagax_core::{DataType, Result, SagaxError, ScalarValue};
use sagax_data::kept::{KeptStore, RowAddr};
use sagax_data::{CellRef, ColumnVector, DataChunk};
use sagax_simd::SimdTable;

use super::{MAX_KEYS, corrupt};
use crate::hash_key::hash_key_columns;

fn missing_key() -> SagaxError {
    SagaxError::Execution("a join key is not a column of the chunk".to_owned())
}

/// The key columns of a chunk, held in an array so no chunk allocates.
pub(super) struct KeyCols<'a> {
    cols: [&'a ColumnVector; MAX_KEYS],
    n: usize,
}

impl<'a> KeyCols<'a> {
    /// The columns `keys` of `chunk`; between 1 and [`MAX_KEYS`] of them.
    pub(super) fn new(chunk: &'a DataChunk, keys: &[usize]) -> Result<Self> {
        if keys.is_empty() || keys.len() > MAX_KEYS {
            return Err(SagaxError::Execution(
                "a join has between 1 and 16 key columns".to_owned(),
            ));
        }
        let first = keys
            .first()
            .and_then(|&k| chunk.columns.get(k))
            .ok_or_else(missing_key)?;
        let mut cols = [first; MAX_KEYS];
        for (slot, &k) in cols.iter_mut().zip(keys) {
            *slot = chunk.columns.get(k).ok_or_else(missing_key)?;
        }
        Ok(Self {
            cols,
            n: keys.len(),
        })
    }

    pub(super) fn as_slice(&self) -> &[&'a ColumnVector] {
        self.cols.get(..self.n).unwrap_or(&[])
    }
}

/// Hash the key columns `keys` of the selected rows of `chunk` into `h`, which is indexed by
/// physical row: `selection.len()` long for a flat selection, `row_count` long otherwise.
pub(super) fn hash_chunk(
    simd: &SimdTable,
    chunk: &DataChunk,
    keys: &[usize],
    h: &mut [u64],
) -> Result<()> {
    let cols = KeyCols::new(chunk, keys)?;
    hash_key_columns(simd, cols.as_slice(), chunk.selection.indices(), h)
}

/// The stored hash of a build row.
pub(super) fn stored_hash(store: &KeptStore, hash_col: usize, addr: RowAddr) -> Result<u64> {
    match store.cell(addr, hash_col)? {
        CellRef::Int64(v) => Ok(v as u64),
        _ => Err(corrupt()),
    }
}

/// Whether a stored column has no borrowed form (JSON, list, tuple) and is read as an owned value.
fn is_nested(store: &KeptStore, col: usize) -> bool {
    matches!(
        store.col_type(col),
        Some(DataType::Json | DataType::List(_) | DataType::Tuple(_))
    )
}

fn f32_key_eq(a: f32, b: f32) -> bool {
    let canon = |v: f32| {
        if v == 0.0 {
            0.0
        } else if v.is_nan() {
            f32::NAN
        } else {
            v
        }
    };
    canon(a).total_cmp(&canon(b)) == Ordering::Equal
}

/// `total_cmp` equality of two borrowed cells that are not NULL. Int64 and Float64 compare
/// exactly, -0.0 equals 0.0 and every NaN equals every NaN; other type pairs are never equal.
pub(super) fn cells_eq(a: &CellRef<'_>, b: &CellRef<'_>) -> bool {
    match (a, b) {
        (CellRef::Int64(x), CellRef::Int64(y)) | (CellRef::Timestamp(x), CellRef::Timestamp(y)) => {
            x == y
        }
        (CellRef::Bool(x), CellRef::Bool(y)) => x == y,
        (CellRef::Float64(x), CellRef::Float64(y)) => canon_f64_bits(*x) == canon_f64_bits(*y),
        (CellRef::Int64(x), CellRef::Float64(y)) | (CellRef::Float64(y), CellRef::Int64(x)) => {
            cmp_i64_f64(*x, *y) == Ordering::Equal
        }
        (CellRef::Str(x), CellRef::Str(y)) => x == y,
        (CellRef::Bytes(x), CellRef::Bytes(y)) => x == y,
        (CellRef::FixedVector(x), CellRef::FixedVector(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| f32_key_eq(*p, *q))
        }
        _ => false,
    }
}

// vertexia: a candidate is compared one cell per key column through `KeptStore::cell` and
// `ColumnVector::cell` (a string is checked as UTF-8 at each read, and a nested key is read as an
// owned value); a typed compare of the candidates' gathered key columns replaces it where measured
// faster.
/// Whether the probe row `row` of `cols` has the key of the build row `build`, column by column.
pub(super) fn probe_key_eq(
    store: &KeptStore,
    store_keys: &[usize],
    build: RowAddr,
    cols: &[&ColumnVector],
    row: usize,
) -> Result<bool> {
    for (&sc, col) in store_keys.iter().zip(cols) {
        let equal = if is_nested(store, sc) {
            let a = store.owned(build, sc)?;
            // SAFETY: the probe chunk's long views are live (the probe's contract).
            let b = unsafe { col.get_scalar(row) };
            a.total_cmp(&b) == Ordering::Equal
        } else {
            let a = store.cell(build, sc)?;
            // SAFETY: as above.
            let b = unsafe { col.cell(row)? };
            cells_eq(&a, &b)
        };
        if !equal {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether two build rows have the same key, column by column.
pub(super) fn stored_key_eq(
    store: &KeptStore,
    store_keys: &[usize],
    a: RowAddr,
    b: RowAddr,
) -> Result<bool> {
    for &c in store_keys {
        let equal = if is_nested(store, c) {
            store.owned(a, c)?.total_cmp(&store.owned(b, c)?) == Ordering::Equal
        } else {
            cells_eq(&store.cell(a, c)?, &store.cell(b, c)?)
        };
        if !equal {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Whether a key column of the build row `addr` is NULL.
pub(super) fn stored_key_is_null(
    store: &KeptStore,
    store_keys: &[usize],
    addr: RowAddr,
) -> Result<bool> {
    for &c in store_keys {
        let null = if is_nested(store, c) {
            matches!(store.owned(addr, c)?, ScalarValue::Null)
        } else {
            matches!(store.cell(addr, c)?, CellRef::Null)
        };
        if null {
            return Ok(true);
        }
    }
    Ok(false)
}
