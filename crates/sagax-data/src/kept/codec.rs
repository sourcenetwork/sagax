//! Byte form of a nested value (JSON, list or tuple) inside a kept page.
//!
//! One tag byte then the body, little-endian: 0 null, 1 bool, 2 int, 3 float, 4 timestamp, 5
//! string, 6 bytes, 7 JSON, 8 list or tuple, 9 float vector. A tuple is written as a list of its
//! fields. Reading builds the owned value; a stored form that does not parse is a damaged page,
//! never a panic.

use sagax_core::{JsonValue, Result, SagaxError, ScalarValue};

use crate::cell::CellRef;

/// Deepest nesting written or read, so a damaged page cannot overflow the stack.
const MAX_DEPTH: usize = 256;

/// Where a stored form is written: a vector, a charged scratch, a page buffer or a spill slot.
pub(super) trait Sink {
    /// Append `bytes`.
    fn put(&mut self, bytes: &[u8]) -> Result<()>;
}

impl Sink for Vec<u8> {
    fn put(&mut self, bytes: &[u8]) -> Result<()> {
        self.extend_from_slice(bytes);
        Ok(())
    }
}

fn too_deep() -> SagaxError {
    SagaxError::Execution("a nested value is too deep to be kept by this query".to_owned())
}

fn damaged() -> SagaxError {
    SagaxError::Spill("a page read back from the spill store is damaged".to_owned())
}

fn put_len(out: &mut impl Sink, n: usize) -> Result<()> {
    let n = u32::try_from(n).map_err(|_| {
        SagaxError::Execution("a value longer than 4 GiB cannot be kept by this query".to_owned())
    })?;
    out.put(&n.to_le_bytes())
}

/// The stored form of `v` in a fresh buffer.
pub(super) fn encode_value(v: &ScalarValue) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    write_scalar(&mut out, v, 0)?;
    Ok(out)
}

/// Append the stored form of `cell`.
///
/// # Safety
/// Any non-inline string view the cell reaches must still have live backing memory.
pub(super) unsafe fn write_cell(
    out: &mut impl Sink,
    cell: &CellRef<'_>,
    depth: usize,
) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(too_deep());
    }
    match cell {
        CellRef::Null => out.put(&[0])?,
        CellRef::Bool(b) => out.put(&[1, u8::from(*b)])?,
        CellRef::Int64(i) => {
            out.put(&[2])?;
            out.put(&i.to_le_bytes())?;
        }
        CellRef::Float64(f) => {
            out.put(&[3])?;
            out.put(&f.to_le_bytes())?;
        }
        CellRef::Timestamp(t) => {
            out.put(&[4])?;
            out.put(&t.to_le_bytes())?;
        }
        CellRef::Str(s) => {
            out.put(&[5])?;
            put_len(out, s.len())?;
            out.put(s.as_bytes())?;
        }
        CellRef::Bytes(b) => {
            out.put(&[6])?;
            put_len(out, b.len())?;
            out.put(b)?;
        }
        CellRef::Json(j) => {
            out.put(&[7])?;
            write_json(out, j, depth + 1)?;
        }
        CellRef::FixedVector(v) => {
            out.put(&[9])?;
            put_len(out, v.len())?;
            for f in *v {
                out.put(&f.to_le_bytes())?;
            }
        }
        CellRef::Tuple(fields) => {
            out.put(&[8])?;
            put_len(out, fields.len())?;
            for f in *fields {
                write_scalar(out, f, depth + 1)?;
            }
        }
        CellRef::List { child, range } => {
            out.put(&[8])?;
            put_len(out, range.len())?;
            for i in range.clone() {
                // SAFETY: the caller guarantees the views of the child stay live.
                let c = unsafe { child.cell(i)? };
                // SAFETY: as above.
                unsafe { write_cell(out, &c, depth + 1)? };
            }
        }
    }
    Ok(())
}

fn write_scalar(out: &mut impl Sink, v: &ScalarValue, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(too_deep());
    }
    match v {
        ScalarValue::Null => out.put(&[0])?,
        ScalarValue::Bool(b) => out.put(&[1, u8::from(*b)])?,
        ScalarValue::Int64(i) => {
            out.put(&[2])?;
            out.put(&i.to_le_bytes())?;
        }
        ScalarValue::Float64(f) => {
            out.put(&[3])?;
            out.put(&f.to_le_bytes())?;
        }
        ScalarValue::Timestamp(t) => {
            out.put(&[4])?;
            out.put(&t.to_le_bytes())?;
        }
        ScalarValue::String(s) => {
            out.put(&[5])?;
            put_len(out, s.len())?;
            out.put(s.as_bytes())?;
        }
        ScalarValue::Bytes(b) => {
            out.put(&[6])?;
            put_len(out, b.len())?;
            out.put(b)?;
        }
        ScalarValue::Json(j) => {
            out.put(&[7])?;
            write_json(out, j, depth + 1)?;
        }
        ScalarValue::List(items) => {
            out.put(&[8])?;
            put_len(out, items.len())?;
            for item in items {
                write_scalar(out, item, depth + 1)?;
            }
        }
        ScalarValue::FixedVector(v) => {
            out.put(&[9])?;
            put_len(out, v.len())?;
            for f in v {
                out.put(&f.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

/// Append the stored form of a JSON value (the body of tag 7).
pub(super) fn write_json(out: &mut impl Sink, j: &JsonValue, depth: usize) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(too_deep());
    }
    match j {
        JsonValue::Null => out.put(&[0])?,
        JsonValue::Bool(b) => out.put(&[1, u8::from(*b)])?,
        JsonValue::Int(i) => {
            out.put(&[2])?;
            out.put(&i.to_le_bytes())?;
        }
        JsonValue::Float(f) => {
            out.put(&[3])?;
            out.put(&f.to_le_bytes())?;
        }
        JsonValue::String(s) => {
            out.put(&[4])?;
            put_len(out, s.len())?;
            out.put(s.as_bytes())?;
        }
        JsonValue::Array(items) => {
            out.put(&[5])?;
            put_len(out, items.len())?;
            for item in items {
                write_json(out, item, depth + 1)?;
            }
        }
        JsonValue::Object(entries) => {
            out.put(&[6])?;
            put_len(out, entries.len())?;
            for (k, v) in entries {
                put_len(out, k.len())?;
                out.put(k.as_bytes())?;
                write_json(out, v, depth + 1)?;
            }
        }
    }
    Ok(())
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(damaged)?;
        let s = self.b.get(self.pos..end).ok_or_else(damaged)?;
        self.pos = end;
        Ok(s)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().map_err(|_| damaged())?,
        ))
    }

    fn word(&mut self) -> Result<[u8; 8]> {
        self.take(8)?.try_into().map_err(|_| damaged())
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        core::str::from_utf8(self.take(n)?)
            .map(str::to_owned)
            .map_err(|_| damaged())
    }

    /// A count of elements that each take at least `min` bytes, checked against what is left so
    /// a damaged count cannot ask for a huge allocation.
    fn count(&mut self, min: usize) -> Result<usize> {
        let n = self.u32()? as usize;
        if n.saturating_mul(min) > self.b.len() - self.pos {
            return Err(damaged());
        }
        Ok(n)
    }

    fn scalar(&mut self, depth: usize) -> Result<ScalarValue> {
        if depth > MAX_DEPTH {
            return Err(damaged());
        }
        Ok(match self.byte()? {
            0 => ScalarValue::Null,
            1 => ScalarValue::Bool(self.byte()? != 0),
            2 => ScalarValue::Int64(i64::from_le_bytes(self.word()?)),
            3 => ScalarValue::Float64(f64::from_le_bytes(self.word()?)),
            4 => ScalarValue::Timestamp(i64::from_le_bytes(self.word()?)),
            5 => ScalarValue::String(self.string()?),
            6 => {
                let n = self.u32()? as usize;
                ScalarValue::Bytes(self.take(n)?.to_vec())
            }
            7 => ScalarValue::Json(self.json(depth + 1)?),
            8 => {
                let n = self.count(1)?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.scalar(depth + 1)?);
                }
                ScalarValue::List(items)
            }
            9 => {
                let n = self.count(4)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(f32::from_le_bytes(
                        self.take(4)?.try_into().map_err(|_| damaged())?,
                    ));
                }
                ScalarValue::FixedVector(v)
            }
            _ => return Err(damaged()),
        })
    }

    fn json(&mut self, depth: usize) -> Result<JsonValue> {
        if depth > MAX_DEPTH {
            return Err(damaged());
        }
        Ok(match self.byte()? {
            0 => JsonValue::Null,
            1 => JsonValue::Bool(self.byte()? != 0),
            2 => JsonValue::Int(i64::from_le_bytes(self.word()?)),
            3 => JsonValue::Float(f64::from_le_bytes(self.word()?)),
            4 => JsonValue::String(self.string()?),
            5 => {
                let n = self.count(1)?;
                let mut items = Vec::with_capacity(n);
                for _ in 0..n {
                    items.push(self.json(depth + 1)?);
                }
                JsonValue::Array(items)
            }
            6 => {
                let n = self.count(5)?;
                let mut entries = Vec::with_capacity(n);
                for _ in 0..n {
                    let k = self.string()?;
                    entries.push((k, self.json(depth + 1)?));
                }
                JsonValue::Object(entries)
            }
            _ => return Err(damaged()),
        })
    }
}

/// Read a stored value back as an owned scalar; a trailing byte is a damaged page.
pub(super) fn read_value(bytes: &[u8]) -> Result<ScalarValue> {
    let mut r = Reader { b: bytes, pos: 0 };
    let v = r.scalar(0)?;
    if r.pos != bytes.len() {
        return Err(damaged());
    }
    Ok(v)
}

/// Read the stored form of a JSON column value.
pub(super) fn read_json_value(bytes: &[u8]) -> Result<JsonValue> {
    match read_value(bytes)? {
        ScalarValue::Json(j) => Ok(j),
        _ => Err(damaged()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt(v: &ScalarValue) -> ScalarValue {
        let mut out = Vec::new();
        write_scalar(&mut out, v, 0).unwrap();
        read_value(&out).unwrap()
    }

    #[test]
    fn scalars_round_trip() {
        let v = ScalarValue::List(vec![
            ScalarValue::Null,
            ScalarValue::Bool(true),
            ScalarValue::Int64(-9),
            ScalarValue::Float64(f64::NAN),
            ScalarValue::Timestamp(5),
            ScalarValue::String("héllo".to_owned()),
            ScalarValue::Bytes(vec![0, 255]),
            ScalarValue::FixedVector(vec![1.5, -2.0]),
            ScalarValue::Json(JsonValue::Object(vec![(
                "k".to_owned(),
                JsonValue::Array(vec![JsonValue::Int(1), JsonValue::Float(0.5)]),
            )])),
        ]);
        let back = rt(&v);
        // NaN is not equal to itself: compare the serialized forms.
        let (mut a, mut b) = (Vec::new(), Vec::new());
        write_scalar(&mut a, &v, 0).unwrap();
        write_scalar(&mut b, &back, 0).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn damaged_bytes_are_an_error_not_a_panic() {
        assert!(read_value(&[8, 255, 255, 255, 255]).is_err());
        assert!(read_value(&[5, 4, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]).is_err());
        assert!(read_value(&[2, 1]).is_err());
        assert!(read_value(&[]).is_err());
        assert!(read_value(&[0, 0]).is_err());
        let deep = [[8u8, 1, 0, 0, 0].as_slice(); 1000].concat();
        assert!(read_value(&deep).is_err());
    }
}
