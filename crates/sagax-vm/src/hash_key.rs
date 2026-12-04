//! The one hash of a row's key columns, for build, probe, group update, partitioning and settle:
//! [`hash_key_columns`] seeds each selected row's hash and mixes the key columns in, one
//! `sagax-simd` hash primitive per column (`key_hash` per cell for the nested types). Callers
//! that must agree call this function, so they cannot disagree; every tier of every primitive
//! equals the scalar `ScalarValue::key_hash` (pbt `primitives.rs`).

use sagax_core::hash::{HASH_START, NULL_WORD, hash_word};
use sagax_core::{Result, SagaxError};
use sagax_data::{ColumnData, ColumnVector, StringView, ValidityBitmap};
use sagax_simd::SimdTable;
use sagax_simd::hash::{RawView, ValidBits};

const _: () = assert!(
    core::mem::size_of::<StringView>() == core::mem::size_of::<RawView>()
        && core::mem::align_of::<StringView>() == core::mem::align_of::<RawView>()
);

/// The validity of `n` rows as the primitives read it; `None` when every row is valid. `n` must
/// not exceed the bitmap's length.
pub(crate) fn valid_bits(v: &ValidityBitmap, n: usize) -> Option<ValidBits<'_>> {
    if v.is_all_valid() {
        return None;
    }
    let (ptr, bit_offset) = v.abi();
    let bit_offset = bit_offset as usize;
    // SAFETY: `abi` reports bytes that cover `bit_offset + len` bits for a bitmap of `len` rows,
    // and `hash_key_columns` has checked `n <= len`; the bytes live as long as `v`.
    let bytes = unsafe { core::slice::from_raw_parts(ptr, (bit_offset + n).div_ceil(8)) };
    Some(ValidBits { bytes, bit_offset })
}

/// Reinterpret a column of views for the primitives.
fn raw_views(views: &[StringView]) -> &[RawView] {
    // SAFETY: both are 16 bytes, 8-aligned, plain bytes (asserted above); the layouts agree on
    // the length word and on the inline bytes or prefix and pointer (see `RawView`).
    unsafe { core::slice::from_raw_parts(views.as_ptr().cast::<RawView>(), views.len()) }
}

/// Seed `h[row]` with the start hash and mix in every key column, for each selected row (`sel`
/// lists distinct row indices; `None` selects rows `0..h.len()`). Rows not selected keep their
/// value. A NULL cell mixes the NULL word; `total_cmp` equal keys, an Int64 3 and a Float64 3.0
/// included, hash equal.
///
/// Every column must hold at least `h.len()` rows, and every long string or bytes view must point
/// at live memory (the page or arena it came from is still held), as for any read of the column.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn hash_key_columns(
    simd: &SimdTable,
    cols: &[&ColumnVector],
    sel: Option<&[u16]>,
    h: &mut [u64],
) -> Result<()> {
    let n = h.len();
    if cols.iter().any(|c| c.len() < n) {
        return Err(SagaxError::Execution(
            "a key column has fewer rows than the chunk".to_owned(),
        ));
    }
    match sel {
        None => h.fill(HASH_START),
        Some(sel) => {
            for &i in sel {
                if let Some(slot) = h.get_mut(usize::from(i)) {
                    *slot = HASH_START;
                }
            }
        }
    }
    for col in cols {
        mix_column(simd, col, sel, h);
    }
    Ok(())
}

/// Mix one key column into the running hash of each selected row of `h` (the body of
/// [`hash_key_columns`] for one column; a pair of a group's hash and a value calls it with `h`
/// holding the group's hash). The contract of [`hash_key_columns`] holds: the column holds at
/// least `h.len()` rows and its long views point at live memory.
pub(crate) fn mix_column(simd: &SimdTable, col: &ColumnVector, sel: Option<&[u16]>, h: &mut [u64]) {
    let valid = valid_bits(&col.validity, h.len());
    match &col.data {
        ColumnData::Int64(v) => (simd.hash_i64)(v, valid, sel, h),
        ColumnData::Timestamp(v) => (simd.hash_ts)(v, valid, sel, h),
        ColumnData::Float64(v) => (simd.hash_f64)(v, valid, sel, h),
        ColumnData::Bool(v) => (simd.hash_bool)(v, valid, sel, h),
        // SAFETY: the views' backing memory is live (this function's contract).
        ColumnData::String(v) | ColumnData::Bytes(v) => unsafe {
            (simd.hash_view)(raw_views(v), valid, sel, h);
        },
        ColumnData::Null => each_selected(sel, h, |_, hh| hash_word(hh, NULL_WORD)),
        ColumnData::Json(_)
        | ColumnData::List { .. }
        | ColumnData::FixedVector { .. }
        | ColumnData::Tuple { .. } => each_selected(sel, h, |row, hh| {
            // SAFETY: the views' backing memory is live (this function's contract).
            unsafe { col.get_scalar(row) }.key_hash(hh)
        }),
    }
}

/// Apply `f(row, running hash)` to each selected row and store the result.
fn each_selected(sel: Option<&[u16]>, h: &mut [u64], mut f: impl FnMut(usize, u64) -> u64) {
    let mut step = |row: usize, h: &mut [u64]| {
        if let Some(slot) = h.get_mut(row) {
            *slot = f(row, *slot);
        }
    };
    match sel {
        None => (0..h.len()).for_each(|row| step(row, h)),
        Some(sel) => sel.iter().for_each(|&i| step(usize::from(i), h)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sagax_core::{DataType, ScalarValue};
    use sagax_data::ChunkArena;

    fn column(ty: DataType, cells: &[ScalarValue], arena: &mut ChunkArena) -> ColumnVector {
        let mut c = ColumnVector::with_capacity(ty, cells.len());
        for v in cells {
            c.push_scalar(v, arena).expect("push");
        }
        c
    }

    fn tables() -> Vec<SimdTable> {
        use sagax_core::SimdTier;
        [
            SimdTier::Scalar,
            SimdTier::Sse2,
            SimdTier::Avx2,
            SimdTier::Avx512,
            SimdTier::Neon,
            SimdTier::Simd128,
        ]
        .into_iter()
        .filter_map(SimdTable::for_tier)
        .collect()
    }

    /// The fold of `key_hash` over the cells of each row, the oracle.
    fn fold(cols: &[&ColumnVector], row: usize) -> u64 {
        cols.iter().fold(HASH_START, |h, c| {
            // SAFETY: the test columns' long views point into arenas that outlive the call.
            unsafe { c.get_scalar(row) }.key_hash(h)
        })
    }

    fn check(cols: &[&ColumnVector], n: usize) {
        for t in tables() {
            let mut h = vec![0u64; n];
            hash_key_columns(&t, cols, None, &mut h).expect("hash");
            for (row, &got) in h.iter().enumerate() {
                assert_eq!(got, fold(cols, row), "{:?} row {row}", t.tier);
            }
            // A selection hashes its rows and leaves the others alone.
            let sel: Vec<u16> = (0..n as u16).filter(|i| i % 3 != 1).collect();
            let mut h = vec![7u64; n];
            hash_key_columns(&t, cols, Some(&sel), &mut h).expect("hash");
            for (row, &got) in h.iter().enumerate() {
                let want = if sel.contains(&(row as u16)) {
                    fold(cols, row)
                } else {
                    7
                };
                assert_eq!(got, want, "{:?} sel row {row}", t.tier);
            }
        }
    }

    fn ints(n: i64) -> Vec<ScalarValue> {
        (0..n)
            .map(|i| {
                if i % 7 == 3 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Int64(i * 31 - 50)
                }
            })
            .collect()
    }

    fn strings(n: i64) -> Vec<ScalarValue> {
        (0..n)
            .map(|i| match i % 9 {
                4 => ScalarValue::Null,
                k => ScalarValue::String(format!(
                    "customer-segment-{:0>w$}",
                    i % 13,
                    w = 2 * k as usize
                )),
            })
            .collect()
    }

    #[test]
    fn equals_the_fold_of_key_hash_for_every_key_shape_with_nulls() {
        let n = 150;
        let mut a = ChunkArena::default();
        let int_col = column(DataType::Int64, &ints(n as i64), &mut a);
        let str_col = column(DataType::String, &strings(n as i64), &mut a);
        let bytes_col = column(
            DataType::Bytes,
            &strings(n as i64)
                .into_iter()
                .map(|v| match v {
                    ScalarValue::String(s) => ScalarValue::Bytes(s.into_bytes()),
                    other => other,
                })
                .collect::<Vec<_>>(),
            &mut a,
        );
        let flt_col = column(
            DataType::Float64,
            &(0..n)
                .map(|i| match i % 5 {
                    0 => ScalarValue::Null,
                    1 => ScalarValue::Float64(f64::from(i as i32)),
                    _ => ScalarValue::Float64(f64::from(i as i32) * 0.5),
                })
                .collect::<Vec<_>>(),
            &mut a,
        );
        let bool_col = column(
            DataType::Bool,
            &(0..n)
                .map(|i| {
                    if i % 4 == 0 {
                        ScalarValue::Null
                    } else {
                        ScalarValue::Bool(i % 2 == 0)
                    }
                })
                .collect::<Vec<_>>(),
            &mut a,
        );
        let ts_col = column(
            DataType::Timestamp,
            &(0..n)
                .map(|i| ScalarValue::Timestamp(i as i64 * 1000))
                .collect::<Vec<_>>(),
            &mut a,
        );
        let json_col = column(
            DataType::Json,
            &(0..n)
                .map(|i| {
                    ScalarValue::Json(sagax_core::JsonValue::Array(vec![
                        sagax_core::JsonValue::String(format!("v{}", i % 5)),
                    ]))
                })
                .collect::<Vec<_>>(),
            &mut a,
        );
        let list_col = column(
            DataType::List(Box::new(DataType::Int64)),
            &(0..n)
                .map(|i| ScalarValue::List(vec![ScalarValue::Int64(i as i64 % 4)]))
                .collect::<Vec<_>>(),
            &mut a,
        );
        for cols in [
            vec![&int_col],
            vec![&str_col],
            vec![&bytes_col],
            vec![&int_col, &str_col],
            vec![&flt_col, &bool_col, &ts_col],
            vec![&int_col, &str_col, &flt_col],
            vec![&json_col, &int_col],
            vec![&list_col, &str_col],
        ] {
            check(&cols, n);
        }
    }

    #[test]
    fn int64_and_float64_keys_that_are_total_cmp_equal_hash_equal() {
        let mut a = ChunkArena::default();
        let ints = column(
            DataType::Int64,
            &[3, 0, 0, -7, 1 << 53].map(ScalarValue::Int64),
            &mut a,
        );
        let floats = column(
            DataType::Float64,
            &[3.0, 0.0, -0.0, -7.0, (1u64 << 53) as f64].map(ScalarValue::Float64),
            &mut a,
        );
        for t in tables() {
            let (mut hi, mut hf) = (vec![0u64; 5], vec![0u64; 5]);
            hash_key_columns(&t, &[&ints], None, &mut hi).expect("hash");
            hash_key_columns(&t, &[&floats], None, &mut hf).expect("hash");
            assert_eq!(hi, hf, "{:?}", t.tier);
        }
        // -0.0 and 0.0, and every NaN, are one key.
        let nans = column(
            DataType::Float64,
            &[f64::NAN, -f64::NAN, f64::from_bits(0x7ff8_0000_0000_0001)].map(ScalarValue::Float64),
            &mut a,
        );
        let zeros = column(
            DataType::Float64,
            &[0.0, -0.0, 0.0].map(ScalarValue::Float64),
            &mut a,
        );
        for t in tables() {
            let (mut hn, mut hz) = (vec![0u64; 3], vec![0u64; 3]);
            hash_key_columns(&t, &[&nans], None, &mut hn).expect("hash");
            hash_key_columns(&t, &[&zeros], None, &mut hz).expect("hash");
            assert!(hn.iter().all(|&x| x == hn[0]), "{:?}", t.tier);
            assert!(hz.iter().all(|&x| x == hz[0]), "{:?}", t.tier);
        }
    }

    #[test]
    fn strings_sharing_their_first_4_12_and_16_bytes_hash_equal_only_when_equal() {
        let base = "0123456789abcdefXYZ-tail-of-the-string";
        let cells: Vec<ScalarValue> = [4usize, 12, 16]
            .into_iter()
            .flat_map(|keep| {
                let same = base.to_owned();
                let mut other = base.as_bytes().to_vec();
                other[keep] ^= 1;
                [
                    ScalarValue::String(same),
                    ScalarValue::String(String::from_utf8(other).expect("ascii")),
                ]
            })
            .collect();
        let mut a = ChunkArena::default();
        let col = column(DataType::String, &cells, &mut a);
        for t in tables() {
            let mut h = vec![0u64; cells.len()];
            hash_key_columns(&t, &[&col], None, &mut h).expect("hash");
            for i in 0..cells.len() {
                for j in 0..cells.len() {
                    assert_eq!(h[i] == h[j], cells[i] == cells[j], "{:?} {i} {j}", t.tier);
                }
            }
        }
    }

    #[test]
    fn a_column_shorter_than_the_hash_buffer_is_refused() {
        let mut a = ChunkArena::default();
        let col = column(DataType::Int64, &ints(4), &mut a);
        let mut h = vec![0u64; 5];
        assert!(hash_key_columns(&SimdTable::scalar(), &[&col], None, &mut h).is_err());
    }
}
