//! Why a fast-path row decode gave up, as a small `Copy` value.
//!
//! A miss is the normal way a row reaches the host fallback, so it must cost nothing: no
//! allocation, no formatting. The text of the error is built by `From<DecodeMiss> for
//! SagaxError`, which runs only when the miss is final (no fallback, or the fallback failed).

use sagax_core::{DataType, SagaxError, ScalarValue};

use super::FieldEncoding;
use crate::vector::{ColumnVector, put_at};

/// Reason a row could not be decoded by the declared layout; carries only `Copy` data.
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
        /// Destination column type.
        ty: &'static str,
    },
    /// A CBOR item (`uint`, `nint`, `bytes`, `text`, `bool`, `f32`, `f64`) cannot fill a column of this type.
    CborIncompatible {
        /// Kind of CBOR item.
        item: &'static str,
        /// Destination column type.
        ty: &'static str,
    },
    /// A CBOR major type the fast path does not read.
    CborMajor(u8),
    /// A `DFV\x01` part kind that needs the host fallback.
    DfvKind(u8),
    /// The decoded value does not fit the destination column type.
    Column(&'static str),
}

/// Result of a fast-path decode step.
pub(super) type Miss<T> = Result<T, DecodeMiss>;

impl From<DecodeMiss> for SagaxError {
    fn from(miss: DecodeMiss) -> Self {
        SagaxError::Layout(match miss {
            DecodeMiss::Msg(m) => m.to_owned(),
            DecodeMiss::UnknownScalarTag(t) => format!("unknown scalar tag {t}"),
            DecodeMiss::UnsupportedScalarTag(t) => {
                format!("unsupported SelfDescribingScalar tag {t}")
            }
            DecodeMiss::UnknownJsonTag(t) => format!("unknown json tag {t}"),
            DecodeMiss::Incompatible { enc, ty } => {
                format!("encoding {enc:?} incompatible with column {ty}")
            }
            DecodeMiss::CborIncompatible { item, ty } => {
                format!("CBOR {item} incompatible with column {ty}")
            }
            DecodeMiss::CborMajor(m) => format!("unsupported CBOR major type {m} for fast path"),
            DecodeMiss::DfvKind(k) => format!("DFV01 part kind {k} requires host fallback"),
            DecodeMiss::Column(ty) => {
                return SagaxError::Execution(format!("type mismatch pushing a value into {ty}"));
            }
        })
    }
}

/// Name of a column type for an error message. Nested types print their family only, so the
/// miss stays `Copy`.
pub(super) fn ty_name(ty: &DataType) -> &'static str {
    match ty {
        DataType::Null => "Null",
        DataType::Bool => "Bool",
        DataType::Int64 => "Int64",
        DataType::Float64 => "Float64",
        DataType::Timestamp => "Timestamp",
        DataType::String => "String",
        DataType::Bytes => "Bytes",
        DataType::Json => "Json",
        DataType::List(_) => "List",
        DataType::FixedVector(_) => "FixedVector",
        DataType::Tuple(_) => "Tuple",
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
    put_at(vals, validity, at, x).map_err(|_| DecodeMiss::Msg("decode row is outside its chunk"))
}

/// Push a scalar into `col`, reporting a type mismatch as a miss.
#[inline]
pub(super) fn push_value(
    col: &mut ColumnVector,
    at: Option<usize>,
    val: &ScalarValue,
    arena: &mut crate::ChunkArena,
) -> Miss<()> {
    col.push_scalar_at(at, val, arena)
        .map_err(|_| DecodeMiss::Column(ty_name(&col.data_type)))
}

/// Rows longer than `u32::MAX` bytes go to the fallback: part offsets and string views are `u32`.
// vertexia: the ceiling is a 4 GiB row; lifting it needs 64-bit offsets in the row walk.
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
        SagaxError::from(miss).to_string()
    }

    #[test]
    fn every_miss_reason_builds_its_message_on_demand() {
        let t = "Int64";
        assert!(text(DecodeMiss::Msg("truncated scalar")).contains("truncated scalar"));
        assert!(text(DecodeMiss::UnknownScalarTag(9)).contains("unknown scalar tag 9"));
        assert!(text(DecodeMiss::UnsupportedScalarTag(9)).contains("SelfDescribingScalar tag 9"));
        assert!(text(DecodeMiss::UnknownJsonTag(9)).contains("unknown json tag 9"));
        assert!(
            text(DecodeMiss::Incompatible {
                enc: FieldEncoding::BoolByte,
                ty: t
            })
            .contains("BoolByte incompatible with column Int64")
        );
        assert!(
            text(DecodeMiss::CborIncompatible {
                item: "text",
                ty: t
            })
            .contains("CBOR text incompatible with column Int64")
        );
        assert!(text(DecodeMiss::CborMajor(4)).contains("major type 4"));
        assert!(text(DecodeMiss::DfvKind(7)).contains("part kind 7"));
        assert!(text(DecodeMiss::Column(t)).contains("type mismatch pushing a value into Int64"));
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
