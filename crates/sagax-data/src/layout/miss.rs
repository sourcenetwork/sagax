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
    /// The memory ledger refused a block for a long value.
    Budget {
        /// Bytes asked of the ledger.
        requested: usize,
        /// Bytes the ledger still had.
        available: usize,
    },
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
            Self::Budget {
                requested,
                available,
            } => {
                return SagaxError::MemoryBudgetExceeded {
                    requested,
                    available,
                };
            }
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
                FlatMiss::Budget {
                    requested,
                    available,
                } => DecodeMiss::Budget {
                    requested,
                    available,
                },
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

/// One-byte framing miss reasons written by generated code, and their static text (the upgrade
/// of a miss to a one-byte reason: the driver maps the byte back to a [`DecodeMiss`] only when a
/// message is built). Code 0 means "no native reason"; code `n` has the text `WALK_MISSES[n - 1]`,
/// except [`walk_miss::UNKNOWN_SCALAR_TAG`], whose argument byte is the tag.
pub mod walk_miss {
    macro_rules! reasons {
        ($($name:ident = $code:literal => $text:literal),+ $(,)?) => {
            $(
                #[doc = $text]
                pub const $name: u8 = $code;
            )+
            /// Text of reason `code`, `None` for code 0 and for the unknown scalar tag, whose text
            /// carries its argument.
            pub const fn text(code: u8) -> Option<&'static str> {
                match code {
                    $($code => Some($text),)+
                    _ => None,
                }
            }
            /// Number of codes with a fixed text.
            pub const COUNT: usize = [$($code),+].len();
        };
    }
    reasons! {
        ROW_LEN = 1 => "row is longer than 4 GiB",
        UNEXPECTED_EOF = 2 => "unexpected EOF",
        VARINT_LONG = 3 => "varint exceeds 10 bytes",
        DFV_MAGIC = 4 => "not a DFV\\x01 blob",
        DFV_COUNT = 5 => "DFV01 part count exceeds bounds",
        DFV_TRUNC_ID = 6 => "DFV01 truncated id",
        DFV_CUSTOM_LEN = 7 => "DFV01 truncated custom len",
        DFV_CUSTOM_NAME = 8 => "DFV01 truncated custom name",
        DFV_PRIORITY = 9 => "DFV01 truncated priority",
        DFV_U32 = 10 => "DFV01 truncated u32",
        DFV_NAME = 11 => "DFV01 truncated name",
        DFV_VALUE = 12 => "DFV01 truncated value",
        DFV_TRAILING = 13 => "trailing bytes in DFV01 row",
        TAG_MAGIC = 14 => "bad TaggedPartList magic",
        TAG_COUNT = 15 => "unreasonable part count",
        TAG_NAME_OVERFLOW = 16 => "part name overflow",
        TAG_NAME_TRUNC = 17 => "truncated part name",
        TAG_NAME_UTF8 = 18 => "invalid UTF-8 part name",
        TAG_LEN_OVERFLOW = 19 => "part length overflow",
        TAG_PAYLOAD = 20 => "truncated part payload in TaggedPartList",
        TAG_TRAILING = 21 => "trailing bytes in TaggedPartList row",
        FIXED_BITMAP = 22 => "FixedTuple truncated before presence bitmap",
        TRUNC_8 = 23 => "truncated 8-byte field",
        TRUNC_LP = 24 => "truncated length-prefixed field",
        LEN_OVERFLOW = 25 => "length overflow",
        TRUNC_VEC = 26 => "truncated FixedVector field",
        TRUNC_SCALAR = 27 => "truncated scalar",
        TRUNC_SCALAR_STR = 28 => "truncated scalar string",
        SCALAR_STR_OVERFLOW = 29 => "scalar string length overflow",
        CBOR_ONLY = 30 => "DefraCborScalar is only valid inside DefraDfv1",
        FIXED_TAIL = 31 => "trailing bytes in FixedTuple row",
        KEY_TAIL = 32 => "trailing bytes in KeyTuple row",
    }
    /// A `SelfDescribingScalar` framed with an undefined tag; the tag is the argument byte.
    pub const UNKNOWN_SCALAR_TAG: u8 = 33;
}

/// The [`DecodeMiss`] of a one-byte framing reason written by generated code.
pub(super) fn miss_from_walk_reason(code: u8, arg: u8) -> Option<DecodeMiss> {
    if code == walk_miss::UNKNOWN_SCALAR_TAG {
        return Some(DecodeMiss::UnknownScalarTag(arg));
    }
    walk_miss::text(code).map(DecodeMiss::Msg)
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
    fn every_framing_reason_has_its_own_text_and_maps_back_to_a_miss() {
        let mut seen = std::collections::HashSet::new();
        for code in 1..=walk_miss::COUNT as u8 {
            let text = walk_miss::text(code).expect("a code below the count has a text");
            assert!(seen.insert(text), "duplicate text {text}");
            assert_eq!(miss_from_walk_reason(code, 0), Some(DecodeMiss::Msg(text)));
        }
        assert_eq!(walk_miss::text(0), None);
        assert_eq!(miss_from_walk_reason(0, 0), None);
        assert_eq!(
            miss_from_walk_reason(walk_miss::UNKNOWN_SCALAR_TAG, 9),
            Some(DecodeMiss::UnknownScalarTag(9))
        );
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
