// Expected behaviour: master plan 2.4 (a host reads a chunk through borrowed rows equal to the
// owned rows the row conversion builds, in selection order).

use ephyra::{Config, Source};
use sagax::{CellRef, DataChunk, DataType, ScalarValue};
use sagax_pbt::{check_source, gen_rows};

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
        CellRef::List { .. } => ScalarValue::Null,
    }
}

#[test]
fn prop_rows_equal_owned_rows() {
    let schema = [
        DataType::String,
        DataType::Int64,
        DataType::Float64,
        DataType::Bool,
    ];
    check_source(&Config::default().tests(100), |g: &mut Source| {
        let rows = gen_rows(g, 60);
        let mut c = DataChunk::with_schema(&schema, 64);
        for r in &rows {
            for (col, v) in c.columns.iter_mut().zip(r) {
                col.push_scalar(v, &mut c.arena).unwrap();
            }
        }
        c.row_count = rows.len();
        c.selection.reset_flat(rows.len());
        if g.bool() {
            let keep: Vec<u16> = (0..rows.len() as u16).filter(|_| g.bool()).collect();
            c.selection.set_indices(&keep);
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
    });
}
