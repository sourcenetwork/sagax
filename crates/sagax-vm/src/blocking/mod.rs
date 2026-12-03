//! Blocking relational operators with strict `Ledger` memory accounting and `SpillStore` spills:
//! - [`ExternalSort`] on normalized byte sort keys with k-way run merging.
//! - [`BoundedTopK`] heap bounded by `limit + offset`.
//! - [`ExternalHashGroupBy`] with open addressing, page+offset row references, and arrival order.
//! - [`HashJoinTable`] built-once store with 1-byte fingerprint slot tags.
//! - [`NestJoinState`], [`DistinctState`], [`SetOpState`], and [`RankFusionState`].

mod acc;
mod group;
mod join;
mod join_spill;
mod sort;

pub use group::{ExternalHashGroupBy, GroupFinalizeCursor};
pub use join::{DistinctState, HashJoinTable, NestJoinState, RankFusionState, SetOpState};
pub use sort::{BoundedTopK, ExternalSort, SortMergeCursor};

use core::cmp::Ordering;

use sagax_core::{JsonValue, NullOrder, Result, SagaxError, ScalarValue, SortDir};
use sagax_data::SortKeyEncoder;
use sagax_plan::JoinKind;

/// Estimate heap bytes occupied by one scalar row for ledger accounting.
pub fn row_approx_bytes(row: &[ScalarValue]) -> usize {
    let mut total = 24 + core::mem::size_of_val(row);
    for v in row {
        total += scalar_extra_bytes(v);
    }
    total
}

pub(super) fn scalar_extra_bytes(v: &ScalarValue) -> usize {
    match v {
        ScalarValue::String(s) => s.len(),
        ScalarValue::Bytes(b) => b.len(),
        ScalarValue::FixedVector(vec) => vec.len() * 4,
        ScalarValue::List(items) => {
            items.len() * core::mem::size_of::<ScalarValue>()
                + items.iter().map(scalar_extra_bytes).sum::<usize>()
        }
        ScalarValue::Json(j) => json_extra_bytes(j),
        _ => 0,
    }
}

fn json_extra_bytes(j: &JsonValue) -> usize {
    match j {
        JsonValue::String(s) => s.len(),
        JsonValue::Array(items) => items.iter().map(json_extra_bytes).sum::<usize>() + 24,
        JsonValue::Object(entries) => entries
            .iter()
            .map(|(k, v)| k.len() + json_extra_bytes(v) + 24)
            .sum(),
        _ => 8,
    }
}

/// Encode a composite sort key from evaluated key values.
pub fn encode_composite_sort_key(
    key_vals: &[ScalarValue],
    specs: &[(SortDir, NullOrder)],
    out: &mut Vec<u8>,
) {
    out.clear();
    for (v, &(dir, nulls)) in key_vals.iter().zip(specs.iter()) {
        SortKeyEncoder::encode_one(v, dir, nulls, out);
    }
}

/// Encode a fixed-prefix composite sort key (`SortKeyEncoder::encode_one_prefix`),
/// filling `tiebreak_out` with a full exact encoded key if any variable-length value exceeded `prefix_bytes`.
pub fn encode_prefixed_sort_key(
    key_vals: &[ScalarValue],
    specs: &[(SortDir, NullOrder)],
    prefix_bytes: usize,
    prefix_out: &mut Vec<u8>,
    tiebreak_out: &mut Vec<u8>,
) {
    prefix_out.clear();
    tiebreak_out.clear();
    let mut needs_tiebreak = false;
    for (v, &(dir, nulls)) in key_vals.iter().zip(specs.iter()) {
        SortKeyEncoder::encode_one_prefix(v, dir, nulls, prefix_bytes, prefix_out);
        if matches!(v, ScalarValue::String(s) if s.len() > prefix_bytes)
            || matches!(v, ScalarValue::Bytes(b) if b.len() > prefix_bytes)
        {
            needs_tiebreak = true;
        }
    }
    if needs_tiebreak {
        for (v, &(dir, nulls)) in key_vals.iter().zip(specs.iter()) {
            SortKeyEncoder::encode_one(v, dir, nulls, tiebreak_out);
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct KeyedRow {
    pub(super) sort_key: Vec<u8>,
    pub(super) tie_key: Vec<u8>,
    pub(super) row: Vec<ScalarValue>,
}

impl KeyedRow {
    #[inline]
    pub(super) fn cmp_key(&self, other: &Self) -> Ordering {
        self.sort_key
            .cmp(&other.sort_key)
            .then_with(|| self.tie_key.cmp(&other.tie_key))
    }
}

/// Binary serialization for spilled sorted runs.
pub(super) fn write_scalar(out: &mut Vec<u8>, v: &ScalarValue) {
    match v {
        ScalarValue::Null => out.push(0),
        ScalarValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        ScalarValue::Int64(i) => {
            out.push(2);
            out.extend_from_slice(&i.to_le_bytes());
        }
        ScalarValue::Float64(f) => {
            out.push(3);
            out.extend_from_slice(&f.to_le_bytes());
        }
        ScalarValue::Timestamp(t) => {
            out.push(4);
            out.extend_from_slice(&t.to_le_bytes());
        }
        ScalarValue::String(s) => {
            out.push(5);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        ScalarValue::Bytes(b) => {
            out.push(6);
            out.extend_from_slice(&(b.len() as u32).to_le_bytes());
            out.extend_from_slice(b);
        }
        ScalarValue::Json(j) => {
            out.push(7);
            write_json(out, j);
        }
        ScalarValue::List(items) => {
            out.push(8);
            out.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for item in items {
                write_scalar(out, item);
            }
        }
        ScalarValue::FixedVector(vec) => {
            out.push(9);
            out.extend_from_slice(&(vec.len() as u32).to_le_bytes());
            for f in vec {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
    }
}

fn write_json(out: &mut Vec<u8>, j: &JsonValue) {
    match j {
        JsonValue::Null => out.push(0),
        JsonValue::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        JsonValue::Int(i) => {
            out.push(2);
            out.extend_from_slice(&i.to_le_bytes());
        }
        JsonValue::Float(f) => {
            out.push(3);
            out.extend_from_slice(&f.to_le_bytes());
        }
        JsonValue::String(s) => {
            out.push(4);
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        JsonValue::Array(items) => {
            out.push(5);
            out.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for item in items {
                write_json(out, item);
            }
        }
        JsonValue::Object(entries) => {
            out.push(6);
            out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
            for (k, v) in entries {
                out.extend_from_slice(&(k.len() as u32).to_le_bytes());
                out.extend_from_slice(k.as_bytes());
                write_json(out, v);
            }
        }
    }
}

pub(super) fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    let s = bytes
        .get(*pos..*pos + 4)
        .ok_or_else(|| SagaxError::Spill("unexpected EOF reading u32".to_owned()))?;
    *pos += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

pub(super) fn read_scalar(bytes: &[u8], pos: &mut usize) -> Result<ScalarValue> {
    let tag = *bytes
        .get(*pos)
        .ok_or_else(|| SagaxError::Spill("unexpected EOF reading scalar".to_owned()))?;
    *pos += 1;
    match tag {
        0 => Ok(ScalarValue::Null),
        1 => {
            let b = *bytes
                .get(*pos)
                .ok_or_else(|| SagaxError::Spill("EOF bool".to_owned()))?;
            *pos += 1;
            Ok(ScalarValue::Bool(b != 0))
        }
        2 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF i64".to_owned()))?;
            *pos += 8;
            Ok(ScalarValue::Int64(i64::from_le_bytes(
                s.try_into()
                    .map_err(|_| SagaxError::Spill("bad i64".to_owned()))?,
            )))
        }
        3 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF f64".to_owned()))?;
            *pos += 8;
            Ok(ScalarValue::Float64(f64::from_le_bytes(
                s.try_into()
                    .map_err(|_| SagaxError::Spill("bad f64".to_owned()))?,
            )))
        }
        4 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF ts".to_owned()))?;
            *pos += 8;
            Ok(ScalarValue::Timestamp(i64::from_le_bytes(
                s.try_into()
                    .map_err(|_| SagaxError::Spill("bad ts".to_owned()))?,
            )))
        }
        5 => {
            let len = read_u32(bytes, pos)? as usize;
            let raw = bytes
                .get(*pos..*pos + len)
                .ok_or_else(|| SagaxError::Spill("EOF string".to_owned()))?;
            *pos += len;
            let s = core::str::from_utf8(raw)
                .map_err(|_| SagaxError::Spill("bad utf8".to_owned()))?
                .to_owned();
            Ok(ScalarValue::String(s))
        }
        6 => {
            let len = read_u32(bytes, pos)? as usize;
            let raw = bytes
                .get(*pos..*pos + len)
                .ok_or_else(|| SagaxError::Spill("EOF bytes".to_owned()))?;
            *pos += len;
            Ok(ScalarValue::Bytes(raw.to_vec()))
        }
        7 => Ok(ScalarValue::Json(read_json(bytes, pos)?)),
        8 => {
            let len = read_u32(bytes, pos)? as usize;
            let mut items = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                items.push(read_scalar(bytes, pos)?);
            }
            Ok(ScalarValue::List(items))
        }
        9 => {
            let len = read_u32(bytes, pos)? as usize;
            let mut vec = Vec::with_capacity(len.min(4096));
            for _ in 0..len {
                let s = bytes
                    .get(*pos..*pos + 4)
                    .ok_or_else(|| SagaxError::Spill("EOF f32".to_owned()))?;
                *pos += 4;
                vec.push(f32::from_le_bytes([s[0], s[1], s[2], s[3]]));
            }
            Ok(ScalarValue::FixedVector(vec))
        }
        _ => Err(SagaxError::Spill(format!("bad scalar tag {tag}"))),
    }
}

fn read_json(bytes: &[u8], pos: &mut usize) -> Result<JsonValue> {
    let tag = *bytes
        .get(*pos)
        .ok_or_else(|| SagaxError::Spill("EOF json".to_owned()))?;
    *pos += 1;
    match tag {
        0 => Ok(JsonValue::Null),
        1 => {
            let b = *bytes
                .get(*pos)
                .ok_or_else(|| SagaxError::Spill("EOF json bool".to_owned()))?;
            *pos += 1;
            Ok(JsonValue::Bool(b != 0))
        }
        2 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF json i64".to_owned()))?;
            *pos += 8;
            Ok(JsonValue::Int(i64::from_le_bytes(
                s.try_into()
                    .map_err(|_| SagaxError::Spill("bad i64".to_owned()))?,
            )))
        }
        3 => {
            let s = bytes
                .get(*pos..*pos + 8)
                .ok_or_else(|| SagaxError::Spill("EOF json f64".to_owned()))?;
            *pos += 8;
            Ok(JsonValue::Float(f64::from_le_bytes(
                s.try_into()
                    .map_err(|_| SagaxError::Spill("bad f64".to_owned()))?,
            )))
        }
        4 => {
            let len = read_u32(bytes, pos)? as usize;
            let raw = bytes
                .get(*pos..*pos + len)
                .ok_or_else(|| SagaxError::Spill("EOF json str".to_owned()))?;
            *pos += len;
            Ok(JsonValue::String(
                core::str::from_utf8(raw)
                    .map_err(|_| SagaxError::Spill("bad json utf8".to_owned()))?
                    .to_owned(),
            ))
        }
        5 => {
            let len = read_u32(bytes, pos)? as usize;
            let mut items = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                items.push(read_json(bytes, pos)?);
            }
            Ok(JsonValue::Array(items))
        }
        6 => {
            let len = read_u32(bytes, pos)? as usize;
            let mut entries = Vec::with_capacity(len.min(256));
            for _ in 0..len {
                let klen = read_u32(bytes, pos)? as usize;
                let kraw = bytes
                    .get(*pos..*pos + klen)
                    .ok_or_else(|| SagaxError::Spill("EOF json key".to_owned()))?;
                *pos += klen;
                let k = core::str::from_utf8(kraw)
                    .map_err(|_| SagaxError::Spill("bad json key utf8".to_owned()))?
                    .to_owned();
                let v = read_json(bytes, pos)?;
                entries.push((k, v));
            }
            Ok(JsonValue::Object(entries))
        }
        _ => Err(SagaxError::Spill(format!("bad json tag {tag}"))),
    }
}

pub(super) fn serialize_keyed_row(kr: &KeyedRow, out: &mut Vec<u8>) {
    let len_pos = out.len();
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(kr.sort_key.len() as u32).to_le_bytes());
    out.extend_from_slice(&kr.sort_key);
    out.extend_from_slice(&(kr.tie_key.len() as u32).to_le_bytes());
    out.extend_from_slice(&kr.tie_key);
    out.extend_from_slice(&(kr.row.len() as u32).to_le_bytes());
    for v in &kr.row {
        write_scalar(out, v);
    }
    let payload_len = (out.len() - len_pos - 4) as u32;
    out[len_pos..len_pos + 4].copy_from_slice(&payload_len.to_le_bytes());
}

pub(super) fn deserialize_keyed_row(bytes: &[u8], pos: &mut usize) -> Result<KeyedRow> {
    let _payload_len = read_u32(bytes, pos)?;
    let klen = read_u32(bytes, pos)? as usize;
    let key_slice = bytes
        .get(*pos..*pos + klen)
        .ok_or_else(|| SagaxError::Spill("EOF sort key".to_owned()))?;
    *pos += klen;
    let tlen = read_u32(bytes, pos)? as usize;
    let tie_slice = bytes
        .get(*pos..*pos + tlen)
        .ok_or_else(|| SagaxError::Spill("EOF sort tie_key".to_owned()))?;
    *pos += tlen;
    let rlen = read_u32(bytes, pos)? as usize;
    let mut row = Vec::with_capacity(rlen.min(256));
    for _ in 0..rlen {
        row.push(read_scalar(bytes, pos)?);
    }
    Ok(KeyedRow {
        sort_key: key_slice.to_vec(),
        tie_key: tie_slice.to_vec(),
        row,
    })
}

/// Hash wrapper for group/join keys obeying `ScalarValue::total_cmp`.
#[derive(Clone, Debug)]
pub struct HashableKey(pub Vec<ScalarValue>);

impl PartialEq for HashableKey {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0.iter())
                .all(|(a, b)| a.total_cmp(b) == Ordering::Equal)
    }
}

impl Eq for HashableKey {}

impl core::hash::Hash for HashableKey {
    fn hash<H>(&self, state: &mut H)
    where
        H: core::hash::Hasher,
    {
        for v in &self.0 {
            v.hash_into(state);
        }
    }
}

/// Apply join predicate helper for `JoinKind`.
pub fn is_outer_join(kind: JoinKind) -> bool {
    matches!(kind, JoinKind::Left)
}
