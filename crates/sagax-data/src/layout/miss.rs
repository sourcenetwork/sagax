//! Why a fast-path row decode gave up, as a small `Copy` value.
//!
//! A miss is the normal way a row reaches the host fallback, so it must cost nothing: no
//! allocation, no formatting. The text of the error is built by `From<DecodeMiss> for
//! SagaxError`, which runs only when the miss is final (no fallback, or the fallback failed).

use sagax_core::{DataType, SagaxError, ScalarValue};

use super::FieldEncoding;
use crate::vector::{ColumnVector, FlatMiss, OUTSIDE_CHUNK, try_put_at};

/// Reason a row could not be decoded by the declared layout. Carries only `Copy` data: a column
/// is named by its index among the wanted fields, and its type is read when the error is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeMiss {
    /// A fixed reason (truncated frame, trailing bytes, bad count, invalid UTF-8, out of range).
    Msg(&'static str),
    /// A `SelfDescribingScalar` field framed with a tag that is not defined.
    UnknownScalarTag(u8),
    /// A `SelfDescribingScalar` payload with a tag the decoder does not read.
    UnsupportedScalarTag(u8),
    /// A JSON payload with a tag that is not defined.
    UnknownJsonTag(u8),
    /// The field encoding cannot fill a column of this type.
    Incompatible {
        /// Declared wire encoding.
        enc: FieldEncoding,
        /// Index of the destination column among the wanted fields.
        col: u32,
    },
    /// A CBOR item (`uint`, `nint`, `bytes`, `text`, `bool`, `f32`, `f64`) cannot fill a column of this type.
    CborIncompatible {
        /// Kind of CBOR item.
        item: &'static str,
        /// Index of the destination column among the wanted fields.
        col: u32,
    },
    /// A CBOR major type the fast path does not read.
    CborMajor(u8),
    /// A `DFV\x01` part kind that needs the host fallback.
    DfvKind(u8),
    /// The decoded value does not fit the destination column type.
    Column {
        /// Index of the destination column among the wanted fields.
        col: u32,
        /// Whether the value was bound for the element column of a `List`.
        child: bool,
    },
}

/// Result of a fast-path decode step.
pub(super) type Miss<T> = Result<T, DecodeMiss>;

impl DecodeMiss {
    /// Name the destination column, which the code that decodes one field does not know.
    pub(super) fn in_column(self, i: usize) -> Self {
        // vertexia: a wanted list past u32::MAX fields would name no column; the page cannot hold one.
        let at = u32::try_from(i).unwrap_or(u32::MAX);
        match self {
            Self::Incompatible { enc, .. } => Self::Incompatible { enc, col: at },
            Self::CborIncompatible { item, .. } => Self::CborIncompatible { item, col: at },
            Self::Column { child, .. } => Self::Column { col: at, child },
            other => other,
        }
    }

    /// Mark a value mismatch as bound for the element column of a `List`.
    pub(super) fn in_list_element(self) -> Self {
        match self {
            Self::Column { col, .. } => Self::Column { col, child: true },
            other => other,
        }
    }

    /// Build the error for a miss that is final, naming column types from `dst`.
    pub(super) fn into_error(self, dst: &[ColumnVector]) -> SagaxError {
        let ty = |col: u32, child: bool| match dst.get(col as usize).map(|c| &c.data_type) {
            Some(DataType::List(inner)) if child => format!("{:?}", **inner),
            Some(t) => format!("{t:?}"),
            None => "unknown".to_owned(),
        };
        SagaxError::Layout(match self {
            Self::Msg(m) => m.to_owned(),
            Self::UnknownScalarTag(t) => format!("unknown scalar tag {t}"),
            Self::UnsupportedScalarTag(t) => format!("unsupported SelfDescribingScalar tag {t}"),
            Self::UnknownJsonTag(t) => format!("unknown json tag {t}"),
            Self::Incompatible { enc, col } => {
                format!(
                    "encoding {enc:?} incompatible with column {}",
                    ty(col, false)
                )
            }
            Self::CborIncompatible { item, col } => {
                format!("CBOR {item} incompatible with column {}", ty(col, false))
            }
            Self::CborMajor(m) => format!("unsupported CBOR major type {m} for fast path"),
            Self::DfvKind(k) => format!("DFV01 part kind {k} requires host fallback"),
            Self::Column { col, child } => {
                return SagaxError::Execution(format!(
                    "type mismatch pushing a value into {}",
                    ty(col, child)
                ));
            }
        })
    }
}

/// Write one value at `at` (or append); the only way it fails is a row outside its chunk.
#[inline]
pub(super) fn put_miss<T>(
    vals: &mut Vec<T>,
    validity: &mut crate::bitmap::ValidityBitmap,
    at: Option<usize>,
    x: T,
) -> Miss<()> {
    try_put_at(vals, validity, at, x).map_err(|_| DecodeMiss::Msg(OUTSIDE_CHUNK))
}

/// Push a scalar into `col`, reporting a type mismatch as a miss. The caller names the column.
#[inline]
pub(super) fn push_value(
    col: &mut ColumnVector,
    at: Option<usize>,
    val: &ScalarValue,
    arena: &mut crate::ChunkArena,
) -> Miss<()> {
    let mismatch = DecodeMiss::Column {
        col: 0,
        child: false,
    };
    if val.is_null() {
        col.push_null_at(at);
        return Ok(());
    }
    if col.is_flat() {
        return col
            .try_put_flat_scalar(at, val, arena)
            .map_err(|m| match m {
                FlatMiss::Mismatch => mismatch,
                FlatMiss::OutsideChunk => DecodeMiss::Msg(OUTSIDE_CHUNK),
                FlatMiss::TooLong => DecodeMiss::Msg("value is longer than 4 GiB"),
            });
    }
    match val {
        // Only these can fill a nested column; the layout decoder never builds them.
        ScalarValue::Json(_) | ScalarValue::List(_) | ScalarValue::FixedVector(_) => {
            col.push_scalar(val, arena).map_err(|_| mismatch)
        }
        _ => Err(mismatch),
    }
}

/// Rows longer than `u32::MAX` bytes go to the fallback: a string view holds a `u32` length.
// vertexia: the ceiling is a 4 GiB row; lifting it needs a 64-bit length in the string view.
#[inline]
pub(super) fn check_row_len(len: usize) -> Miss<()> {
    if u32::try_from(len).is_err() {
        return Err(DecodeMiss::Msg("row is longer than 4 GiB"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(miss: DecodeMiss) -> String {
        let dst = [ColumnVector::with_capacity(DataType::Int64, 0)];
        miss.into_error(&dst).to_string()
    }

    #[test]
    fn every_miss_reason_builds_its_message_on_demand() {
        let col = 0;
        assert!(text(DecodeMiss::Msg("truncated scalar")).contains("truncated scalar"));
        assert!(text(DecodeMiss::UnknownScalarTag(9)).contains("unknown scalar tag 9"));
        assert!(text(DecodeMiss::UnsupportedScalarTag(9)).contains("SelfDescribingScalar tag 9"));
        assert!(text(DecodeMiss::UnknownJsonTag(9)).contains("unknown json tag 9"));
        assert!(
            text(DecodeMiss::Incompatible {
                enc: FieldEncoding::BoolByte,
                col
            })
            .contains("BoolByte incompatible with column Int64")
        );
        assert!(
            text(DecodeMiss::CborIncompatible { item: "text", col })
                .contains("CBOR text incompatible with column Int64")
        );
        assert!(text(DecodeMiss::CborMajor(4)).contains("major type 4"));
        assert!(text(DecodeMiss::DfvKind(7)).contains("part kind 7"));
        let column = DecodeMiss::Column { col, child: false };
        assert!(text(column).contains("type mismatch pushing a value into Int64"));
    }

    #[test]
    fn a_miss_names_the_full_type_of_its_column() {
        let list = DataType::List(Box::new(DataType::Int64));
        let dst = [ColumnVector::with_capacity(list, 0)];
        let whole = DecodeMiss::Column {
            col: 0,
            child: false,
        };
        assert!(whole.into_error(&dst).to_string().contains("List(Int64)"));
        let element = whole.in_list_element();
        let err = element.into_error(&dst);
        assert!(matches!(err, SagaxError::Execution(_)), "{err}");
        assert!(err.to_string().ends_with("into Int64"), "{err}");
    }

    #[test]
    fn a_value_miss_allocates_nothing_until_it_is_final() {
        let mut col = ColumnVector::with_capacity(DataType::Int64, 0);
        let mut arena = crate::ChunkArena::default();
        assert_eq!(
            push_value(&mut col, None, &ScalarValue::Bool(true), &mut arena),
            Err(DecodeMiss::Column {
                col: 0,
                child: false
            })
        );
        assert_eq!(col.len(), 0);
    }

    #[test]
    fn a_row_over_four_gib_is_a_miss() {
        assert!(check_row_len(0).is_ok());
        assert!(check_row_len(u32::MAX as usize).is_ok());
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            check_row_len(u32::MAX as usize + 1),
            Err(DecodeMiss::Msg("row is longer than 4 GiB"))
        );
    }
}
