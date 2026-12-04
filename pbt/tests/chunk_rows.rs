// Expected behaviour: master plan 2.4 (a host reads a chunk through borrowed rows equal to the
// owned rows the row conversion builds, in selection order).

use ephyra::{Config, Source};
use sagax::{CellRef, DataChunk, DataType, JsonValue, ScalarValue};
use sagax_pbt::check_source;

fn to_scalar(c: &CellRef<'_>) -> ScalarValue {
    match c {
        CellRef::Null => ScalarValue::Null,
        CellRef::Bool(b) => ScalarValue::Bool(*b),
        CellRef::Int64(v) => ScalarValue::Int64(*v),
        CellRef::Float64(v) => ScalarValue::Float64(*v),
        CellRef::Timestamp(v) => ScalarValue::Timestamp(*v),
        CellRef::Str(s) => ScalarValue::String((*s).to_owned()),
        CellRef::Bytes(b) => ScalarValue::Bytes(b.to_vec()),
        CellRef::Json(j) => ScalarValue::Json((*j).clone()),
        CellRef::FixedVector(v) => ScalarValue::FixedVector(v.to_vec()),
        CellRef::Tuple(t) => ScalarValue::List(t.to_vec()),
        CellRef::List { child, range } => ScalarValue::List(
            range
                .clone()
                // SAFETY: strings are inline or live in the chunk arena.
                .map(|k| to_scalar(&unsafe { child.cell(k) }.unwrap()))
                .collect(),
        ),
    }
}

fn types() -> Vec<DataType> {
    vec![
        DataType::Null,
        DataType::Bool,
        DataType::Int64,
        DataType::Float64,
        DataType::Timestamp,
        DataType::String,
        DataType::Bytes,
        DataType::Json,
        DataType::List(Box::new(DataType::Int64)),
        DataType::List(Box::new(DataType::String)),
        DataType::FixedVector(3),
        DataType::Tuple(vec![DataType::Int64, DataType::String]),
    ]
}

/// Short (inline) and long (arena) text, so both view forms appear.
fn text(g: &mut Source) -> String {
    let n = if g.bool() {
        g.int(0usize..=12)
    } else {
        g.int(13usize..=40)
    };
    (0..n).map(|_| char::from(b'a' + g.int(0u8..=25))).collect()
}

fn value(g: &mut Source, t: &DataType) -> ScalarValue {
    if matches!(t, DataType::Null) || g.bool_with(0.2) {
        return ScalarValue::Null;
    }
    match t {
        DataType::Bool => ScalarValue::Bool(g.bool()),
        DataType::Int64 => ScalarValue::Int64(g.int(-1000i64..=1000)),
        DataType::Float64 => ScalarValue::Float64(f64::from(g.int(-1000i32..=1000)) * 0.25),
        DataType::Timestamp => ScalarValue::Timestamp(g.int(-1000i64..=1000)),
        DataType::String => ScalarValue::String(text(g)),
        DataType::Bytes => ScalarValue::Bytes(text(g).into_bytes()),
        DataType::Json => ScalarValue::Json(match g.int(0u8..=3) {
            0 => JsonValue::Null,
            1 => JsonValue::Bool(g.bool()),
            2 => JsonValue::Int(g.int(-1000i64..=1000)),
            _ => JsonValue::String(text(g)),
        }),
        DataType::List(inner) => {
            let n = g.int(0usize..=4);
            ScalarValue::List((0..n).map(|_| value(g, inner)).collect())
        }
        DataType::FixedVector(d) => {
            ScalarValue::FixedVector((0..*d).map(|_| g.int(-100i32..=100) as f32 * 0.5).collect())
        }
        DataType::Tuple(fields) => ScalarValue::List(fields.iter().map(|f| value(g, f)).collect()),
        _ => ScalarValue::Null,
    }
}

#[test]
fn prop_rows_equal_owned_rows() {
    let pool = types();
    check_source(&Config::default().tests(200), |g: &mut Source| {
        let width = g.int(1usize..=6);
        let schema: Vec<DataType> = (0..width).map(|_| g.pick(&pool).clone()).collect();
        let n = g.int(0usize..=60);
        let mut c = DataChunk::with_schema(&schema, 64);
        for _ in 0..n {
            for (col, t) in c.columns.iter_mut().zip(&schema) {
                let v = value(g, t);
                col.push_scalar(&v, &mut c.arena).unwrap();
            }
        }
        c.row_count = n;
        c.selection.reset_flat(n);
        let keep: Vec<u16> = (0..n as u16).filter(|_| g.bool()).collect();
        match g.int(0u8..=2) {
            0 => {}
            1 => c.selection.set_indices(&keep),
            _ => {
                let mut words = vec![0u64; n.div_ceil(64)];
                for &k in &keep {
                    words[k as usize / 64] |= 1 << (k % 64);
                }
                c.selection.set_from_bitmap(&words, n);
            }
        }
        let owned: Vec<Vec<ScalarValue>> = (0..c.selection.len())
            .map(|p| {
                let phys = c.selection.get(p) as usize;
                // SAFETY: strings are inline or live in the chunk arena.
                c.columns
                    .iter()
                    .map(|col| unsafe { col.get_scalar(phys) })
                    .collect()
            })
            .collect();
        // SAFETY: as above.
        let borrowed: Vec<Vec<ScalarValue>> = unsafe { c.rows() }
            .map(|r| {
                (0..r.width())
                    .map(|i| to_scalar(&r.cell(i).unwrap()))
                    .collect()
            })
            .collect();
        if borrowed != owned {
            return Err(format!("borrowed {borrowed:?} != owned {owned:?}"));
        }
        Ok(())
    })
    .assert_passed();
}
