//! Row layout encoder and stream helpers.

use sagax_core::{FieldId, JsonValue, Result, SagaxError, ScalarValue};

use super::{
    FieldEncoding, LayoutEncoding, LayoutSpec, decode_cbor_scalar_into, encode_defra_dfv1,
    encoding_tag,
};
use crate::bitmap::SelectionVector;
use crate::string_view::StringView;
use crate::vector::{ColumnData, ColumnVector, DataChunk, put_at};

const MAX_JSON_DEPTH: usize = 64;
const MAX_LIST_ELEMENTS: usize = 65_536;

pub(super) fn read_byte(raw: &[u8], pos: &mut usize) -> Result<u8> {
    let b = *raw
        .get(*pos)
        .ok_or_else(|| SagaxError::Layout("unexpected EOF".to_owned()))?;
    *pos += 1;
    Ok(b)
}

/// Read one LEB128 varint. The one-byte case is inlined into the per-part decode loops so a
/// row's tags and lengths cost no call; longer varints take the out-of-line loop.
#[inline]
pub(super) fn read_uvarint(raw: &[u8], pos: &mut usize) -> Result<u64> {
    if let Some(&b) = raw.get(*pos)
        && b < 0x80
    {
        *pos += 1;
        return Ok(u64::from(b));
    }
    read_uvarint_multi(raw, pos)
}

#[inline(never)]
fn read_uvarint_multi(raw: &[u8], pos: &mut usize) -> Result<u64> {
    let mut out = 0u64;
    let mut shift = 0u32;
    for _ in 0..10 {
        let b = read_byte(raw, pos)?;
        out |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(out);
        }
        shift += 7;
    }
    Err(SagaxError::Layout("varint exceeds 10 bytes".to_owned()))
}

pub(super) fn zigzag_decode(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

fn zigzag_encode(i: i64) -> u64 {
    ((i << 1) ^ (i >> 63)) as u64
}

fn write_uvarint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let byte = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(byte);
            break;
        } else {
            out.push(byte | 0x80);
        }
    }
}

pub(super) fn read_field_range_from_stream(
    enc: FieldEncoding,
    raw: &[u8],
    pos: &mut usize,
) -> Result<(usize, usize)> {
    let start = *pos;
    match enc {
        FieldEncoding::BoolByte => {
            let _ = read_byte(raw, pos)?;
            Ok((start, *pos))
        }
        FieldEncoding::FixedI64Le
        | FieldEncoding::FixedI64Be
        | FieldEncoding::FixedF64Le
        | FieldEncoding::FixedF64Be => {
            let end = start
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("offset overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout("truncated 8-byte field".to_owned()));
            }
            *pos = end;
            Ok((start, end))
        }
        FieldEncoding::VarIntUnsigned | FieldEncoding::VarIntSigned => {
            let _ = read_uvarint(raw, pos)?;
            Ok((start, *pos))
        }
        FieldEncoding::LengthPrefixedString
        | FieldEncoding::LengthPrefixedBytes
        | FieldEncoding::JsonBytes
        | FieldEncoding::OpaqueHostStep(_)
        | FieldEncoding::List => {
            let len = read_uvarint(raw, pos)? as usize;
            let body_start = *pos;
            let end = body_start
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("length overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout(
                    "truncated length-prefixed field".to_owned(),
                ));
            }
            *pos = end;
            Ok((body_start, end))
        }
        FieldEncoding::FixedFloat32Vec(dim) => {
            let byte_len = (dim as usize)
                .checked_mul(4)
                .ok_or_else(|| SagaxError::Layout("vec length overflow".to_owned()))?;
            let end = start
                .checked_add(byte_len)
                .ok_or_else(|| SagaxError::Layout("vec length overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout("truncated FixedVector field".to_owned()));
            }
            *pos = end;
            Ok((start, end))
        }
        FieldEncoding::SelfDescribingScalar => {
            let tag = read_byte(raw, pos)?;
            match tag {
                0 => {}
                1 | 2 => {
                    let _ = read_byte(raw, pos)?;
                }
                3..=6 => {
                    let end = (*pos)
                        .checked_add(8)
                        .ok_or_else(|| SagaxError::Layout("scalar offset overflow".to_owned()))?;
                    if end > raw.len() {
                        return Err(SagaxError::Layout("truncated scalar".to_owned()));
                    }
                    *pos = end;
                }
                7 | 8 => {
                    let len = read_uvarint(raw, pos)? as usize;
                    let end = (*pos).checked_add(len).ok_or_else(|| {
                        SagaxError::Layout("scalar string length overflow".to_owned())
                    })?;
                    if end > raw.len() {
                        return Err(SagaxError::Layout("truncated scalar string".to_owned()));
                    }
                    *pos = end;
                }
                _ => return Err(SagaxError::Layout(format!("unknown scalar tag {tag}"))),
            }
            Ok((start, *pos))
        }
        FieldEncoding::DefraCborScalar => Err(SagaxError::Layout(
            "DefraCborScalar is only valid inside DefraDfv1".to_owned(),
        )),
    }
}

/// Decode a pre-framed part payload (used by `TaggedPartList` where part len already bounded the slice).
pub(super) fn decode_field_payload(
    enc: FieldEncoding,
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    arena: &mut crate::ChunkArena,
) -> Result<()> {
    match enc {
        FieldEncoding::LengthPrefixedString => decode_string_slice(payload, col, at, arena),
        FieldEncoding::LengthPrefixedBytes | FieldEncoding::OpaqueHostStep(_) => {
            decode_bytes_slice(payload, col, at, arena)
        }
        FieldEncoding::JsonBytes => decode_json_slice(payload, col),
        _ => decode_field_value_raw(enc, payload, col, at, arena),
    }
}

pub(super) fn decode_field_value_raw(
    enc: FieldEncoding,
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    arena: &mut crate::ChunkArena,
) -> Result<()> {
    match (enc, &mut col.data) {
        (FieldEncoding::BoolByte, ColumnData::Bool(dst)) => {
            if payload.len() != 1 {
                return Err(SagaxError::Layout("invalid BoolByte len".to_owned()));
            }
            put_at(dst, &mut col.validity, at, u8::from(payload[0] != 0))?;
        }
        (FieldEncoding::FixedI64Le, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedI64Le len".to_owned()));
            }
            put_at(
                dst,
                &mut col.validity,
                at,
                i64::from_le_bytes(
                    payload
                        .try_into()
                        .map_err(|_| SagaxError::Layout("slice conversion failed".to_owned()))?,
                ),
            )?;
        }
        (FieldEncoding::FixedI64Be, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedI64Be len".to_owned()));
            }
            put_at(
                dst,
                &mut col.validity,
                at,
                i64::from_be_bytes(
                    payload
                        .try_into()
                        .map_err(|_| SagaxError::Layout("slice conversion failed".to_owned()))?,
                ),
            )?;
        }
        (FieldEncoding::FixedF64Le, ColumnData::Float64(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedF64Le len".to_owned()));
            }
            put_at(
                dst,
                &mut col.validity,
                at,
                f64::from_le_bytes(
                    payload
                        .try_into()
                        .map_err(|_| SagaxError::Layout("slice conversion failed".to_owned()))?,
                ),
            )?;
        }
        (FieldEncoding::FixedF64Be, ColumnData::Float64(dst)) => {
            if payload.len() != 8 {
                return Err(SagaxError::Layout("invalid FixedF64Be len".to_owned()));
            }
            put_at(
                dst,
                &mut col.validity,
                at,
                f64::from_be_bytes(
                    payload
                        .try_into()
                        .map_err(|_| SagaxError::Layout("slice conversion failed".to_owned()))?,
                ),
            )?;
        }
        (FieldEncoding::VarIntUnsigned, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            let mut pos = 0usize;
            let v = read_uvarint(payload, &mut pos)?;
            if pos != payload.len() {
                return Err(SagaxError::Layout(
                    "trailing bytes in VarIntUnsigned payload".to_owned(),
                ));
            }
            let i = i64::try_from(v)
                .map_err(|_| SagaxError::Layout("unsigned varint exceeds i64::MAX".to_owned()))?;
            put_at(dst, &mut col.validity, at, i)?;
        }
        (FieldEncoding::VarIntSigned, ColumnData::Int64(dst) | ColumnData::Timestamp(dst)) => {
            let mut pos = 0usize;
            let v = read_uvarint(payload, &mut pos)?;
            if pos != payload.len() {
                return Err(SagaxError::Layout(
                    "trailing bytes in VarIntSigned payload".to_owned(),
                ));
            }
            put_at(dst, &mut col.validity, at, zigzag_decode(v))?;
        }
        (FieldEncoding::LengthPrefixedString, _) => decode_string_slice(payload, col, at, arena)?,
        (FieldEncoding::LengthPrefixedBytes | FieldEncoding::OpaqueHostStep(_), _) => {
            decode_bytes_slice(payload, col, at, arena)?;
        }
        (FieldEncoding::JsonBytes, _) => decode_json_slice(payload, col)?,
        (FieldEncoding::FixedFloat32Vec(dim), ColumnData::FixedVector { dim: vdim, data })
            if dim == *vdim =>
        {
            let expected = (dim as usize)
                .checked_mul(4)
                .ok_or_else(|| SagaxError::Layout("vector byte len overflow".to_owned()))?;
            if payload.len() != expected {
                return Err(SagaxError::Layout(
                    "invalid FixedVector byte len".to_owned(),
                ));
            }
            let (chunks, _) = payload.as_chunks::<4>();
            for chunk in chunks {
                data.push(f32::from_le_bytes(*chunk));
            }
            col.validity.push(true);
        }
        (FieldEncoding::List, ColumnData::List { offsets, child, .. }) => {
            let mut pos = 0usize;
            let count = read_uvarint(payload, &mut pos)? as usize;
            if count > MAX_LIST_ELEMENTS {
                return Err(SagaxError::Layout(
                    "list element count exceeds limit".to_owned(),
                ));
            }
            for _ in 0..count {
                let (s, e) = read_field_range_from_stream(
                    FieldEncoding::SelfDescribingScalar,
                    payload,
                    &mut pos,
                )?;
                decode_self_describing_scalar(&payload[s..e], child, None, arena)?;
            }
            if pos != payload.len() {
                return Err(SagaxError::Layout(
                    "trailing bytes in List field".to_owned(),
                ));
            }
            offsets.push(child.len() as u32);
            col.validity.push(true);
        }
        (FieldEncoding::SelfDescribingScalar, _) => {
            decode_self_describing_scalar(payload, col, at, arena)?;
        }
        (FieldEncoding::DefraCborScalar, _) => {
            decode_cbor_scalar_into(payload, col, at, arena)?;
        }
        _ => {
            return Err(SagaxError::Layout(format!(
                "encoding {:?} incompatible with column {:?}",
                enc, col.data_type
            )));
        }
    }
    Ok(())
}

fn decode_self_describing_scalar(
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    arena: &mut crate::ChunkArena,
) -> Result<()> {
    let mut pos = 0usize;
    let tag = read_byte(payload, &mut pos)?;
    match tag {
        0 => col.push_null_at(at),
        1 => {
            let b = read_byte(payload, &mut pos)? != 0;
            col.push_scalar_at(at, &ScalarValue::Bool(b), arena)?;
        }
        2 => {
            let b = read_byte(payload, &mut pos)? as i8;
            col.push_scalar_at(at, &ScalarValue::Int64(i64::from(b)), arena)?;
        }
        3 => {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("i64 offset overflow".to_owned()))?;
            let b = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated i64".to_owned()))?;
            pos = end;
            let v = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            col.push_scalar_at(at, &ScalarValue::Int64(v), arena)?;
        }
        4 => {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("f64 offset overflow".to_owned()))?;
            let b = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated f64".to_owned()))?;
            pos = end;
            let v = f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            col.push_scalar_at(at, &ScalarValue::Float64(v), arena)?;
        }
        5 => {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("timestamp offset overflow".to_owned()))?;
            let b = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated timestamp".to_owned()))?;
            pos = end;
            let v = i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            col.push_scalar_at(at, &ScalarValue::Timestamp(v), arena)?;
        }
        6 => {
            let end = pos
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("i64be offset overflow".to_owned()))?;
            let b = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated i64be".to_owned()))?;
            pos = end;
            let v = i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]);
            col.push_scalar_at(at, &ScalarValue::Int64(v), arena)?;
        }
        7 => {
            let len = read_uvarint(payload, &mut pos)? as usize;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("string length overflow".to_owned()))?;
            let s_bytes = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated string".to_owned()))?;
            pos = end;
            decode_string_slice(s_bytes, col, at, arena)?;
        }
        8 => {
            let len = read_uvarint(payload, &mut pos)? as usize;
            let end = pos
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("bytes length overflow".to_owned()))?;
            let b_bytes = payload
                .get(pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated bytes".to_owned()))?;
            pos = end;
            decode_bytes_slice(b_bytes, col, at, arena)?;
        }
        other => {
            return Err(SagaxError::Layout(format!(
                "unsupported SelfDescribingScalar tag {other}"
            )));
        }
    }
    if pos != payload.len() {
        return Err(SagaxError::Layout(
            "trailing bytes in SelfDescribingScalar payload".to_owned(),
        ));
    }
    Ok(())
}

fn decode_string_slice(
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    _arena: &mut crate::ChunkArena,
) -> Result<()> {
    if core::str::from_utf8(payload).is_err() {
        return Err(SagaxError::Layout("invalid UTF-8 in row string".to_owned()));
    }
    match &mut col.data {
        ColumnData::String(dst) => {
            // SAFETY: payload borrows from the host RowPage which outlives the chunk step;
            // long views are interned into dst.arena on compaction or pipeline handoff.
            put_at(dst, &mut col.validity, at, unsafe {
                StringView::from_borrowed(payload)
            })?;
            Ok(())
        }
        _ => Err(SagaxError::Layout(
            "expected String column for LengthPrefixedString".to_owned(),
        )),
    }
}

fn decode_bytes_slice(
    payload: &[u8],
    col: &mut ColumnVector,
    at: Option<usize>,
    _arena: &mut crate::ChunkArena,
) -> Result<()> {
    match &mut col.data {
        ColumnData::Bytes(dst) => {
            put_at(dst, &mut col.validity, at, unsafe {
                StringView::from_borrowed(payload)
            })?;
            Ok(())
        }
        _ => Err(SagaxError::Layout(
            "expected Bytes column for LengthPrefixedBytes".to_owned(),
        )),
    }
}

fn decode_json_slice(payload: &[u8], col: &mut ColumnVector) -> Result<()> {
    let mut pos = 0usize;
    let val = decode_json_value(payload, &mut pos, 0)?;
    if pos != payload.len() {
        return Err(SagaxError::Layout(
            "trailing bytes in JsonBytes payload".to_owned(),
        ));
    }
    match &mut col.data {
        ColumnData::Json(dst) => {
            dst.push(val);
            col.validity.push(true);
            Ok(())
        }
        _ => Err(SagaxError::Layout(
            "expected Json column for JsonBytes".to_owned(),
        )),
    }
}

fn decode_json_value(raw: &[u8], pos: &mut usize, depth: usize) -> Result<JsonValue> {
    if depth > MAX_JSON_DEPTH {
        return Err(SagaxError::Layout(
            "json nesting depth exceeds limit".to_owned(),
        ));
    }
    match read_byte(raw, pos)? {
        0 => Ok(JsonValue::Null),
        1 => Ok(JsonValue::Bool(read_byte(raw, pos)? != 0)),
        2 => Ok(JsonValue::Int(zigzag_decode(read_uvarint(raw, pos)?))),
        3 => {
            let end = (*pos)
                .checked_add(8)
                .ok_or_else(|| SagaxError::Layout("json float overflow".to_owned()))?;
            if end > raw.len() {
                return Err(SagaxError::Layout("truncated json float".to_owned()));
            }
            let b = &raw[*pos..end];
            *pos = end;
            Ok(JsonValue::Float(f64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ])))
        }
        4 => {
            let len = read_uvarint(raw, pos)? as usize;
            let end = (*pos)
                .checked_add(len)
                .ok_or_else(|| SagaxError::Layout("json string overflow".to_owned()))?;
            let bytes = raw
                .get(*pos..end)
                .ok_or_else(|| SagaxError::Layout("truncated json string".to_owned()))?;
            *pos = end;
            let s = core::str::from_utf8(bytes)
                .map_err(|_| SagaxError::Layout("invalid UTF-8 in json string".to_owned()))?;
            Ok(JsonValue::String(s.to_owned()))
        }
        5 => {
            let len = read_uvarint(raw, pos)? as usize;
            if len > MAX_LIST_ELEMENTS {
                return Err(SagaxError::Layout(
                    "json array length exceeds limit".to_owned(),
                ));
            }
            let mut items = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                items.push(decode_json_value(raw, pos, depth + 1)?);
            }
            Ok(JsonValue::Array(items))
        }
        6 => {
            let len = read_uvarint(raw, pos)? as usize;
            if len > MAX_LIST_ELEMENTS {
                return Err(SagaxError::Layout(
                    "json object length exceeds limit".to_owned(),
                ));
            }
            let mut entries = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                let klen = read_uvarint(raw, pos)? as usize;
                let end = (*pos)
                    .checked_add(klen)
                    .ok_or_else(|| SagaxError::Layout("json key overflow".to_owned()))?;
                let bytes = raw
                    .get(*pos..end)
                    .ok_or_else(|| SagaxError::Layout("truncated json key".to_owned()))?;
                *pos = end;
                let k = core::str::from_utf8(bytes)
                    .map_err(|_| SagaxError::Layout("invalid UTF-8 json key".to_owned()))?
                    .to_owned();
                let v = decode_json_value(raw, pos, depth + 1)?;
                entries.push((k, v));
            }
            entries.sort_by(|(ka, _), (kb, _)| ka.cmp(kb));
            Ok(JsonValue::Object(entries))
        }
        tag => Err(SagaxError::Layout(format!("unknown json tag {tag}"))),
    }
}

fn encode_json_value(val: &JsonValue, out: &mut Vec<u8>) {
    match val {
        JsonValue::Null => out.push(0),
        JsonValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        JsonValue::Int(i) => {
            out.push(2);
            write_uvarint(out, zigzag_encode(*i));
        }
        JsonValue::Float(f) => {
            out.push(3);
            out.extend_from_slice(&f.to_le_bytes());
        }
        JsonValue::String(s) => {
            out.push(4);
            write_uvarint(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        JsonValue::Array(items) => {
            out.push(5);
            write_uvarint(out, items.len() as u64);
            for item in items {
                encode_json_value(item, out);
            }
        }
        JsonValue::Object(entries) => {
            out.push(6);
            write_uvarint(out, entries.len() as u64);
            for (k, v) in entries {
                write_uvarint(out, k.len() as u64);
                out.extend_from_slice(k.as_bytes());
                encode_json_value(v, out);
            }
        }
    }
}

pub(super) fn truncate_vector(col: &mut ColumnVector, target_len: usize) {
    col.validity.resize(target_len, true);
    match &mut col.data {
        ColumnData::Null => {}
        ColumnData::Bool(v) => v.truncate(target_len),
        ColumnData::Int64(v) | ColumnData::Timestamp(v) => v.truncate(target_len),
        ColumnData::Float64(v) => v.truncate(target_len),
        ColumnData::String(v) | ColumnData::Bytes(v) => v.truncate(target_len),
        ColumnData::Json(v) => v.truncate(target_len),
        ColumnData::List { offsets, child, .. } => {
            offsets.truncate(target_len + 1);
            let child_len = offsets.last().copied().unwrap_or(0) as usize;
            truncate_vector(child, child_len);
        }
        ColumnData::FixedVector { dim, data } => data.truncate(target_len * (*dim as usize)),
        ColumnData::Tuple { rows, .. } => rows.truncate(target_len),
    }
}

/// Helper encoder producing rows conforming to any [`LayoutSpec`] (for tests and hosts).
pub struct LayoutEncoder;

impl LayoutEncoder {
    /// Encode `values` (matching `spec.fields` order 1:1) into `out`.
    pub fn encode_row(spec: &LayoutSpec, values: &[ScalarValue], out: &mut Vec<u8>) -> Result<()> {
        if values.len() != spec.fields.len() {
            return Err(SagaxError::Layout(format!(
                "expected {} values for layout {:?}, got {}",
                spec.fields.len(),
                spec.id,
                values.len()
            )));
        }
        out.clear();
        match &spec.encoding {
            LayoutEncoding::TaggedPartList(hdr) => {
                out.extend_from_slice(&hdr.magic);
                let present_count = values.iter().filter(|v| !v.is_null()).count();
                write_uvarint(out, present_count as u64);
                let mut tmp = Vec::new();
                for (field, val) in spec.fields.iter().zip(values.iter()) {
                    if val.is_null() {
                        continue;
                    }
                    tmp.clear();
                    encode_field_payload(field.encoding, val, false, &mut tmp)?;
                    write_uvarint(out, u64::from(field.wire_tag));
                    out.push(encoding_tag(field.encoding));
                    if hdr.has_priority {
                        write_uvarint(out, 1);
                    }
                    if hdr.has_name {
                        let name = format!("f{}", field.field_id.0);
                        write_uvarint(out, name.len() as u64);
                        out.extend_from_slice(name.as_bytes());
                    }
                    write_uvarint(out, tmp.len() as u64);
                    out.extend_from_slice(&tmp);
                }
            }
            LayoutEncoding::FixedTuple => {
                let bm_bytes = spec.fields.len().div_ceil(8);
                let bm_start = out.len();
                out.resize(bm_start + bm_bytes, 0);
                for (idx, (field, val)) in spec.fields.iter().zip(values.iter()).enumerate() {
                    if val.is_null() {
                        continue;
                    }
                    out[bm_start + idx / 8] |= 1 << (idx % 8);
                    encode_field_payload(field.encoding, val, true, out)?;
                }
            }
            LayoutEncoding::KeyTuple => {
                for (field, val) in spec.fields.iter().zip(values.iter()) {
                    encode_field_payload(field.encoding, val, true, out)?;
                }
            }
            LayoutEncoding::DefraDfv1(names) => {
                encode_defra_dfv1(spec, names, values, out)?;
            }
        }
        Ok(())
    }
}

fn encode_field_payload(
    enc: FieldEncoding,
    val: &ScalarValue,
    include_len_prefix: bool,
    out: &mut Vec<u8>,
) -> Result<()> {
    match (enc, val) {
        (FieldEncoding::BoolByte, ScalarValue::Bool(b)) => out.push(u8::from(*b)),
        (FieldEncoding::FixedI64Le, ScalarValue::Int64(i) | ScalarValue::Timestamp(i)) => {
            out.extend_from_slice(&i.to_le_bytes());
        }
        (FieldEncoding::FixedI64Be, ScalarValue::Int64(i) | ScalarValue::Timestamp(i)) => {
            out.extend_from_slice(&i.to_be_bytes());
        }
        (FieldEncoding::FixedF64Le, ScalarValue::Float64(f)) => {
            out.extend_from_slice(&f.to_le_bytes());
        }
        (FieldEncoding::FixedF64Be, ScalarValue::Float64(f)) => {
            out.extend_from_slice(&f.to_be_bytes());
        }
        (FieldEncoding::VarIntUnsigned, ScalarValue::Int64(i) | ScalarValue::Timestamp(i)) => {
            if *i < 0 {
                return Err(SagaxError::Layout(
                    "negative integer for VarIntUnsigned".to_owned(),
                ));
            }
            write_uvarint(out, *i as u64);
        }
        (FieldEncoding::VarIntSigned, ScalarValue::Int64(i) | ScalarValue::Timestamp(i)) => {
            write_uvarint(out, zigzag_encode(*i));
        }
        (FieldEncoding::LengthPrefixedString, ScalarValue::String(s)) => {
            if include_len_prefix {
                write_uvarint(out, s.len() as u64);
            }
            out.extend_from_slice(s.as_bytes());
        }
        (
            FieldEncoding::LengthPrefixedBytes | FieldEncoding::OpaqueHostStep(_),
            ScalarValue::Bytes(b),
        ) => {
            if include_len_prefix {
                write_uvarint(out, b.len() as u64);
            }
            out.extend_from_slice(b);
        }
        (FieldEncoding::JsonBytes, ScalarValue::Json(j)) => {
            if include_len_prefix {
                let mut tmp = Vec::new();
                encode_json_value(j, &mut tmp);
                write_uvarint(out, tmp.len() as u64);
                out.extend_from_slice(&tmp);
            } else {
                encode_json_value(j, out);
            }
        }
        (FieldEncoding::List, ScalarValue::List(items)) => {
            let mut body = Vec::new();
            write_uvarint(&mut body, items.len() as u64);
            for item in items {
                encode_field_payload(FieldEncoding::SelfDescribingScalar, item, false, &mut body)?;
            }
            if include_len_prefix {
                write_uvarint(out, body.len() as u64);
            }
            out.extend_from_slice(&body);
        }
        (FieldEncoding::FixedFloat32Vec(dim), ScalarValue::FixedVector(v))
            if v.len() == dim as usize =>
        {
            for f in v {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Null) => out.push(0),
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Bool(b)) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Int64(i)) => {
            out.push(3);
            out.extend_from_slice(&i.to_le_bytes());
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Float64(f)) => {
            out.push(4);
            out.extend_from_slice(&f.to_le_bytes());
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Timestamp(t)) => {
            out.push(5);
            out.extend_from_slice(&t.to_le_bytes());
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::String(s)) => {
            out.push(7);
            write_uvarint(out, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        (FieldEncoding::SelfDescribingScalar, ScalarValue::Bytes(b)) => {
            out.push(8);
            write_uvarint(out, b.len() as u64);
            out.extend_from_slice(b);
        }
        _ => {
            return Err(SagaxError::Layout(format!(
                "cannot encode {val:?} with {enc:?}"
            )));
        }
    }
    Ok(())
}

/// Allocate empty [`ColumnVector`]s for a slice of field ids using a [`LayoutSpec`].
pub fn allocate_vectors_for_fields(
    spec: &LayoutSpec,
    fields: &[FieldId],
    cap: usize,
) -> Result<Vec<ColumnVector>> {
    fields
        .iter()
        .map(|fid| {
            let f = spec.field(*fid).ok_or_else(|| {
                SagaxError::Layout(format!("unknown field {:?} in layout {:?}", fid, spec.id))
            })?;
            Ok(ColumnVector::with_capacity(f.data_type.clone(), cap))
        })
        .collect()
}

/// Build a [`DataChunk`] from a [`LayoutSpec`] and wanted fields.
pub fn empty_chunk_for_fields(
    spec: &LayoutSpec,
    fields: &[FieldId],
    cap: usize,
) -> Result<DataChunk> {
    let columns = allocate_vectors_for_fields(spec, fields, cap)?;
    Ok(DataChunk {
        columns,
        selection: SelectionVector::new_flat(0),
        row_count: 0,
        arena: crate::ChunkArena::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::{read_uvarint, write_uvarint};

    #[test]
    fn uvarint_round_trips_one_and_multi_byte_values() {
        for v in [
            0u64,
            1,
            127,
            128,
            300,
            16_383,
            16_384,
            u64::from(u32::MAX),
            u64::MAX,
        ] {
            let mut buf = vec![0xAA];
            write_uvarint(&mut buf, v);
            buf.push(0x55);
            let mut pos = 1;
            assert_eq!(read_uvarint(&buf, &mut pos).ok(), Some(v), "value {v}");
            assert_eq!(buf[pos], 0x55, "value {v} left pos at the next byte");
        }
    }

    #[test]
    fn uvarint_rejects_eof_truncation_and_overlong_input() {
        let mut pos = 0;
        assert!(read_uvarint(&[], &mut pos).is_err());
        let mut pos = 1;
        assert!(read_uvarint(&[0x01], &mut pos).is_err());
        let mut pos = 0;
        assert!(read_uvarint(&[0x80, 0x80], &mut pos).is_err());
        let mut pos = 0;
        assert!(read_uvarint(&[0xFF; 11], &mut pos).is_err());
    }
}
