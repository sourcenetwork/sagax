//! Tests of the spilling group table: budgets that force one spill, a spilled partition and two
//! settle passes, with the groups, their order and their first keys equal to the reference, and
//! Float64 sums that are the same bits as without a spill.

use std::sync::Arc;

use sagax_core::{
    AggregateKind, DataType, Ledger, MemorySpillStore, ScalarValue, StandardDialect,
    UnlimitedLedger,
};
use sagax_data::kept::RunMemory;
use sagax_data::{DEFAULT_CHUNK_CAP, DataChunk};
use sagax_plan::reference::eval_agg_values;
use sagax_simd::SimdTable;

use super::{AggOp, AggSpec, Finalize, GroupCx, SpillTable, SumInput};

fn mem() -> RunMemory {
    let mut m = RunMemory::default();
    m.bind(&(Arc::new(UnlimitedLedger::new()) as Arc<dyn Ledger>))
        .unwrap();
    m
}

type Row = (i64, Option<f64>, Option<i64>);

fn schema() -> Vec<DataType> {
    vec![DataType::Int64, DataType::Float64, DataType::Int64]
}

fn chunk(rows: &[Row]) -> DataChunk {
    let mut c = DataChunk::with_schema(&schema(), rows.len().max(1));
    let DataChunk { columns, arena, .. } = &mut c;
    for (k, f, v) in rows {
        columns[0]
            .push_scalar(&ScalarValue::Int64(*k), arena)
            .unwrap();
        let f = f.map_or(ScalarValue::Null, ScalarValue::Float64);
        columns[1].push_scalar(&f, arena).unwrap();
        let v = v.map_or(ScalarValue::Null, ScalarValue::Int64);
        columns[2].push_scalar(&v, arena).unwrap();
    }
    c.row_count = rows.len();
    c.selection.reset_flat(rows.len());
    c
}

fn specs() -> Vec<AggSpec> {
    let a = |op, col, ty: DataType| AggSpec { op, col, ty };
    vec![
        a(AggOp::Count, None, DataType::Int64),
        a(AggOp::Sum(SumInput::Float), Some(1), DataType::Float64),
        a(AggOp::Max, Some(2), DataType::Int64),
        a(AggOp::CountDistinct, Some(2), DataType::Int64),
    ]
}

/// The groups in the order the table emits them: key, then each aggregate.
type Groups = Vec<Vec<ScalarValue>>;

/// Feed `rows` in chunks of `step` through a table of `budget` bytes, read every group back in
/// emission order, and report whether it spilled, spilled a partition, and made extra passes.
fn run(rows: &[Row], step: usize, budget: usize, aggs: usize) -> (Groups, bool, bool, usize) {
    let (simd, d, sp) = (
        SimdTable::scalar(),
        StandardDialect::new(),
        MemorySpillStore::new(),
    );
    let mut m = mem();
    let mut t = SpillTable::new(
        &[DataType::Int64],
        &[0],
        &specs()[..aggs],
        &schema(),
        0,
        budget,
        &d,
        &mut m,
    )
    .unwrap();
    for part in rows.chunks(step) {
        let mut c = chunk(part);
        let mut cx = GroupCx {
            simd: &simd,
            dialect: &d,
            mem: &mut m,
            spill: &sp,
        };
        // SAFETY: the chunk holds only Int64 and Float64 columns, so there is no view to be live.
        unsafe { t.update(&mut c, &[None; 4][..aggs], &mut cx).unwrap() };
    }
    let spilled = t.spilled();
    let part_spilled = t.parts.iter().any(|p| p.spilled);
    let mut out = Vec::new();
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
                    // SAFETY: Int64 and Float64 output, no view.
                    out.push(
                        o.columns
                            .iter()
                            .map(|c| unsafe { c.get_scalar(r) })
                            .collect(),
                    );
                }
            }
        }
    }
    let passes = t.passes;
    t.release(&mut m, &sp).unwrap();
    (out, spilled, part_spilled, passes)
}

fn reference(rows: &[Row]) -> Groups {
    let d = StandardDialect::new();
    let mut order: Vec<i64> = Vec::new();
    let mut by: std::collections::HashMap<i64, Vec<&Row>> = std::collections::HashMap::new();
    for r in rows {
        by.entry(r.0)
            .or_insert_with(|| {
                order.push(r.0);
                Vec::new()
            })
            .push(r);
    }
    order
        .into_iter()
        .map(|k| {
            let rs = &by[&k];
            let floats: Vec<_> = rs
                .iter()
                .filter_map(|r| r.1)
                .map(ScalarValue::Float64)
                .collect();
            let ints: Vec<_> = rs
                .iter()
                .filter_map(|r| r.2)
                .map(ScalarValue::Int64)
                .collect();
            let sum = if floats.is_empty() {
                ScalarValue::Null
            } else {
                eval_agg_values(AggregateKind::Sum, &d, floats).unwrap()
            };
            let (max, cd) = if ints.is_empty() {
                (ScalarValue::Null, ScalarValue::Int64(0))
            } else {
                (
                    eval_agg_values(AggregateKind::Max, &d, ints.clone()).unwrap(),
                    eval_agg_values(AggregateKind::CountDistinct, &d, ints).unwrap(),
                )
            };
            vec![
                ScalarValue::Int64(k),
                ScalarValue::Int64(rs.len() as i64),
                sum,
                max,
                cd,
            ]
        })
        .collect()
}

/// Rows over `keys` distinct keys, each key seen many times, with floats whose sum depends on the
/// order they are added in.
fn rows(n: i64, keys: i64) -> Vec<Row> {
    (0..n)
        .map(|i| {
            let k = (i * 7919) % keys;
            let f =
                (i % 11 != 0).then(|| ((i % 97) as f64 + 0.1) * 10f64.powi((i % 13) as i32 - 6));
            (k, f, (i % 7 != 3).then_some(i % 29))
        })
        .collect()
}

fn without_distinct(g: Groups) -> Groups {
    g.into_iter()
        .map(|mut r| {
            r.truncate(4);
            r
        })
        .collect()
}

fn same_bits(a: &Groups, b: &Groups) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        for (u, v) in x.iter().zip(y) {
            match (u, v) {
                (ScalarValue::Float64(p), ScalarValue::Float64(q)) => {
                    assert_eq!(p.to_bits(), q.to_bits(), "float sums differ in their bits");
                }
                _ => assert_eq!(u, v),
            }
        }
    }
}

#[test]
fn a_table_that_never_spills_matches_the_reference_in_arrival_order() {
    let rows = rows(6000, 700);
    let (got, spilled, _, _) = run(&rows, 500, usize::MAX >> 4, 4);
    assert!(!spilled);
    same_bits(&got, &reference(&rows));
}

#[test]
fn one_spill_keeps_order_first_keys_and_every_aggregate() {
    let rows = rows(60_000, 20_000);
    // Three aggregates: a CountDistinct keeps growing the first table's pairs while the settle
    // runs, which a budget this small does not always hold (see `an_ungrouped_aggregate...`).
    let (got, spilled, _, _) = run(&rows, DEFAULT_CHUNK_CAP, 6 << 20, 3);
    assert!(spilled, "the budget must force a spill");
    same_bits(&got, &without_distinct(reference(&rows)));
}

#[test]
fn a_spilled_partition_and_two_passes_keep_order_and_the_same_float_bits() {
    let rows = rows(400_000, 300_000);
    // Without the CountDistinct: its pairs of the first table keep growing while the settle runs,
    // which a budget this small does not hold.
    let want = without_distinct(reference(&rows));
    let (loose, ..) = run(&rows, DEFAULT_CHUNK_CAP, usize::MAX >> 4, 3);
    same_bits(&loose, &want);
    let (got, spilled, part, passes) = run(&rows, 700, 5 << 20, 3);
    assert!(spilled && part, "the budget must spill a partition");
    assert!(
        passes >= 2,
        "the settle must take at least two passes, took {passes}"
    );
    same_bits(&got, &want);
    same_bits(&got, &loose);
}

#[test]
fn an_ungrouped_aggregate_after_a_spill_equals_the_reference() {
    let (simd, d, sp) = (
        SimdTable::scalar(),
        StandardDialect::new(),
        MemorySpillStore::new(),
    );
    let mut m = mem();
    let aggs = [AggSpec {
        op: AggOp::CountDistinct,
        col: Some(2),
        ty: DataType::Int64,
    }];
    let mut t = SpillTable::new(&[], &[], &aggs, &schema(), 0, 2 << 20, &d, &mut m).unwrap();
    let all = rows(30_000, 1);
    for part in all.chunks(1000) {
        let mut c = chunk(part);
        let mut cx = GroupCx {
            simd: &simd,
            dialect: &d,
            mem: &mut m,
            spill: &sp,
        };
        // SAFETY: no views.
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
        ScalarValue::Int64(29)
    );
    t.release(&mut m, &sp).unwrap();
}
