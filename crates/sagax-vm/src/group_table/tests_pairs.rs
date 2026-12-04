//! Tests of the CountDistinct pairs and of the String, Bytes and nested extremes of the group
//! table: a differential run against the reference aggregate evaluator over every chunk size, and
//! the shape of a pair (a group id and a value, no copy of the group's key).

use std::collections::BTreeMap;
use std::sync::Arc;

use sagax_core::{
    AggregateKind, DataType, JsonValue, Ledger, MemorySpillStore, ScalarValue, StandardDialect,
    UnlimitedLedger,
};
use sagax_data::kept::RunMemory;
use sagax_data::{DEFAULT_CHUNK_CAP, DataChunk};
use sagax_plan::reference::eval_agg_values;
use sagax_simd::SimdTable;

use super::{AggOp, AggSpec, Finalize, GroupCx, GroupTable};

fn mem() -> RunMemory {
    let mut m = RunMemory::default();
    m.bind(&(Arc::new(UnlimitedLedger::new()) as Arc<dyn Ledger>))
        .unwrap();
    m
}

/// A chunk of `rows` over `schema`, whose first column is the Int64 key.
fn chunk(schema: &[DataType], rows: &[Vec<ScalarValue>]) -> DataChunk {
    let mut c = DataChunk::with_schema(schema, rows.len().max(1));
    let DataChunk { columns, arena, .. } = &mut c;
    for r in rows {
        for (col, v) in columns.iter_mut().zip(r) {
            col.push_scalar(v, arena).unwrap();
        }
    }
    c.row_count = rows.len();
    c.selection.reset_flat(rows.len());
    c
}

fn spec(op: AggOp, col: usize, ty: &DataType) -> AggSpec {
    AggSpec {
        op,
        col: Some(col),
        ty: ty.clone(),
    }
}

type Rows = Vec<Vec<ScalarValue>>;

/// Feed `rows` in chunks of `step` through a table keyed on column 0 and read every group back.
fn run(
    schema: &[DataType],
    aggs: &[AggSpec],
    rows: &Rows,
    step: usize,
) -> BTreeMap<i64, Vec<ScalarValue>> {
    let (simd, d, sp) = (
        SimdTable::scalar(),
        StandardDialect::new(),
        MemorySpillStore::new(),
    );
    let mut m = mem();
    let mut t = GroupTable::new(&[DataType::Int64], &[0], aggs, 0, 1 << 30, &d, &mut m).unwrap();
    let none: Vec<Option<&[u16]>> = aggs.iter().map(|_| None).collect();
    for part in rows.chunks(step) {
        let mut c = chunk(schema, part);
        let mut cx = GroupCx {
            simd: &simd,
            dialect: &d,
            mem: &mut m,
            spill: &sp,
        };
        // SAFETY: the chunk's arena outlives the call.
        unsafe { t.update(&mut c, &none, &mut cx).unwrap() };
    }
    let mut out = BTreeMap::new();
    let mut budget = usize::MAX;
    loop {
        let mut o = DataChunk::empty();
        let mut cx = GroupCx {
            simd: &simd,
            dialect: &d,
            mem: &mut m,
            spill: &sp,
        };
        match t.finalize_next(&mut o, &mut budget, &mut cx).unwrap() {
            Finalize::Done => break,
            Finalize::Yield => unreachable!("an unbounded budget never yields"),
            Finalize::Rows => {
                for r in 0..o.row_count {
                    // SAFETY: the output's views point into pages that are still held.
                    let v: Vec<_> = o
                        .columns
                        .iter()
                        .map(|c| unsafe { c.get_scalar(r) })
                        .collect();
                    let ScalarValue::Int64(k) = v[0] else {
                        panic!("key")
                    };
                    assert!(out.insert(k, v[1..].to_vec()).is_none(), "group twice");
                }
            }
        }
    }
    t.release(&mut m, &sp).unwrap();
    out
}

fn kind_of(op: AggOp) -> AggregateKind {
    match op {
        AggOp::CountDistinct => AggregateKind::CountDistinct,
        AggOp::Min => AggregateKind::Min,
        AggOp::Max => AggregateKind::Max,
        _ => AggregateKind::Count,
    }
}

fn reference(aggs: &[AggSpec], rows: &Rows) -> BTreeMap<i64, Vec<ScalarValue>> {
    let d = StandardDialect::new();
    let mut by: BTreeMap<i64, Vec<&Vec<ScalarValue>>> = BTreeMap::new();
    for r in rows {
        let ScalarValue::Int64(k) = r[0] else {
            panic!("key")
        };
        by.entry(k).or_default().push(r);
    }
    by.into_iter()
        .map(|(k, rs)| {
            let out = aggs
                .iter()
                .map(|a| {
                    let vals: Vec<ScalarValue> = rs
                        .iter()
                        .map(|r| r[a.col.unwrap()].clone())
                        .filter(|v| !v.is_null())
                        .collect();
                    if vals.is_empty() && a.op != AggOp::CountDistinct {
                        ScalarValue::Null
                    } else {
                        eval_agg_values(kind_of(a.op), &d, vals).unwrap()
                    }
                })
                .collect();
            (k, out)
        })
        .collect()
}

fn word(i: i64, w: usize) -> String {
    format!("value-{:0>w$}", i, w = w)
}

fn string_rows(n: i64) -> Rows {
    (0..n)
        .map(|i| {
            let k = (i * 7919) % 211;
            let s = match i % 9 {
                4 => ScalarValue::Null,
                m => ScalarValue::String(word((i * 31) % 97, 2 + m as usize * 4)),
            };
            let x = if i % 7 == 3 {
                ScalarValue::Null
            } else {
                ScalarValue::Int64((i * 13) % 41)
            };
            vec![ScalarValue::Int64(k), s, x]
        })
        .collect()
}

fn string_schema() -> Vec<DataType> {
    vec![DataType::Int64, DataType::String, DataType::Int64]
}

#[test]
fn count_distinct_and_string_extremes_match_the_reference_at_every_chunk_size() {
    let aggs = vec![
        spec(AggOp::CountDistinct, 1, &DataType::String),
        spec(AggOp::Min, 1, &DataType::String),
        spec(AggOp::Max, 1, &DataType::String),
        spec(AggOp::CountDistinct, 2, &DataType::Int64),
    ];
    let rows = string_rows(6000);
    let want = reference(&aggs, &rows);
    for step in [1, 17, 1000, DEFAULT_CHUNK_CAP] {
        assert_eq!(
            run(&string_schema(), &aggs, &rows, step),
            want,
            "chunk size {step}"
        );
    }
}

#[test]
fn bytes_extremes_and_distinct_bytes_match_the_reference() {
    let aggs = vec![
        spec(AggOp::CountDistinct, 1, &DataType::Bytes),
        spec(AggOp::Min, 1, &DataType::Bytes),
        spec(AggOp::Max, 1, &DataType::Bytes),
    ];
    let rows: Rows = (0..3000i64)
        .map(|i| {
            let b = if i % 11 == 5 {
                ScalarValue::Null
            } else {
                ScalarValue::Bytes(word((i * 17) % 53, 1 + (i % 5) as usize * 6).into_bytes())
            };
            vec![ScalarValue::Int64(i % 37), b]
        })
        .collect();
    let schema = vec![DataType::Int64, DataType::Bytes];
    let want = reference(&aggs, &rows);
    for step in [1, 33, DEFAULT_CHUNK_CAP] {
        assert_eq!(run(&schema, &aggs, &rows, step), want, "chunk size {step}");
    }
}

#[test]
fn json_and_list_extremes_decode_and_compare_like_the_reference() {
    let list_ty = DataType::List(Box::new(DataType::Int64));
    let aggs = vec![
        spec(AggOp::Min, 1, &DataType::Json),
        spec(AggOp::Max, 1, &DataType::Json),
        spec(AggOp::Min, 2, &list_ty),
        spec(AggOp::Max, 2, &list_ty),
    ];
    let rows: Rows = (0..900i64)
        .map(|i| {
            let j = ScalarValue::Json(JsonValue::Array(vec![
                JsonValue::Int((i * 7) % 29),
                JsonValue::String(word(i % 5, 20 + (i % 3) as usize * 9)),
            ]));
            let l = if i % 6 == 1 {
                ScalarValue::Null
            } else {
                ScalarValue::List(vec![ScalarValue::Int64((i * 3) % 17); 1 + (i % 4) as usize])
            };
            vec![ScalarValue::Int64(i % 23), j, l]
        })
        .collect();
    let schema = vec![DataType::Int64, DataType::Json, list_ty];
    let want = reference(&aggs, &rows);
    for step in [1, 64, DEFAULT_CHUNK_CAP] {
        assert_eq!(run(&schema, &aggs, &rows, step), want, "chunk size {step}");
    }
}

#[test]
fn an_ungrouped_count_distinct_counts_values_once() {
    let (simd, d, sp) = (
        SimdTable::scalar(),
        StandardDialect::new(),
        MemorySpillStore::new(),
    );
    let mut m = mem();
    let aggs = [spec(AggOp::CountDistinct, 1, &DataType::Int64)];
    let mut t = GroupTable::new(&[], &[], &aggs, 0, 1 << 30, &d, &mut m).unwrap();
    for part in (0..5000i64).collect::<Vec<_>>().chunks(700) {
        let rows: Rows = part
            .iter()
            .map(|i| vec![ScalarValue::Int64(0), ScalarValue::Int64(i % 1234)])
            .collect();
        let mut c = chunk(&[DataType::Int64, DataType::Int64], &rows);
        let mut cx = GroupCx {
            simd: &simd,
            dialect: &d,
            mem: &mut m,
            spill: &sp,
        };
        // SAFETY: Int64 columns only.
        unsafe { t.update(&mut c, &[None], &mut cx).unwrap() };
    }
    let mut o = DataChunk::empty();
    let mut budget = usize::MAX;
    let mut cx = GroupCx {
        simd: &simd,
        dialect: &d,
        mem: &mut m,
        spill: &sp,
    };
    assert_eq!(
        t.finalize_next(&mut o, &mut budget, &mut cx).unwrap(),
        Finalize::Rows
    );
    // SAFETY: Int64 output.
    assert_eq!(
        unsafe { o.columns[0].get_scalar(0) },
        ScalarValue::Int64(1234)
    );
    t.release(&mut m, &sp).unwrap();
}

#[test]
fn a_pair_is_a_group_id_and_a_value_and_holds_no_copy_of_the_group_key() {
    let (simd, d, sp) = (
        SimdTable::scalar(),
        StandardDialect::new(),
        MemorySpillStore::new(),
    );
    let mut m = mem();
    // A String key of 40 bytes and a CountDistinct over an Int64.
    let aggs = [spec(AggOp::CountDistinct, 1, &DataType::Int64)];
    let mut t = GroupTable::new(&[DataType::String], &[0], &aggs, 0, 1 << 30, &d, &mut m).unwrap();
    let rows: Rows = (0..1000i64)
        .map(|i| {
            vec![
                ScalarValue::String(word(i % 50, 40)),
                ScalarValue::Int64(i % 20),
            ]
        })
        .collect();
    let mut c = chunk(&[DataType::String, DataType::Int64], &rows);
    let mut cx = GroupCx {
        simd: &simd,
        dialect: &d,
        mem: &mut m,
        spill: &sp,
    };
    // SAFETY: the chunk's arena outlives the call.
    unsafe { t.update(&mut c, &[None], &mut cx).unwrap() };
    let pair = t.pairs[0].as_ref().unwrap();
    assert_eq!(pair.store().width(), 2);
    assert_eq!(pair.store().col_type(0), Some(&DataType::Int64));
    assert_eq!(pair.store().col_type(1), Some(&DataType::Int64));
    // 50 keys with i % 50 and i % 20: the pairs are the distinct (i % 50, i % 20), which is
    // lcm-bound: 100 of them.
    let distinct: std::collections::BTreeSet<_> = (0..2000i64).map(|i| (i % 50, i % 20)).collect();
    assert_eq!(pair.groups() as usize, distinct.len());
    t.release(&mut m, &sp).unwrap();
}
