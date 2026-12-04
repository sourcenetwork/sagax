//! Tests of the group table: a differential run against the reference aggregate evaluator, the
//! directory's bounded work per call while growing, and the width of an Int64 Sum region.

use std::collections::BTreeMap;
use std::sync::Arc;

use sagax_core::{
    AggregateKind, DataType, Ledger, MemorySpillStore, ScalarValue, StandardDialect,
    UnlimitedLedger,
};
use sagax_data::kept::RunMemory;
use sagax_data::{DEFAULT_CHUNK_CAP, DataChunk};
use sagax_plan::reference::eval_agg_values;
use sagax_simd::SimdTable;

use super::{AggOp, AggSpec, Finalize, GroupCx, GroupTable, SumInput};

fn mem() -> RunMemory {
    let mut m = RunMemory::default();
    m.bind(&(Arc::new(UnlimitedLedger::new()) as Arc<dyn Ledger>))
        .unwrap();
    m
}

fn chunk(rows: &[(i64, Option<i64>)]) -> DataChunk {
    let mut c = DataChunk::with_schema(&[DataType::Int64, DataType::Int64], rows.len().max(1));
    let DataChunk { columns, arena, .. } = &mut c;
    for (k, v) in rows {
        columns[0]
            .push_scalar(&ScalarValue::Int64(*k), arena)
            .unwrap();
        let v = v.map_or(ScalarValue::Null, ScalarValue::Int64);
        columns[1].push_scalar(&v, arena).unwrap();
    }
    c.row_count = rows.len();
    c.selection.reset_flat(rows.len());
    c
}

fn specs() -> Vec<AggSpec> {
    let int = |op| AggSpec {
        op,
        col: Some(1),
        ty: DataType::Int64,
    };
    vec![
        AggSpec {
            op: AggOp::Count,
            col: None,
            ty: DataType::Int64,
        },
        int(AggOp::Count),
        int(AggOp::Sum(SumInput::Int)),
        int(AggOp::Min),
        int(AggOp::Max),
    ]
}

const KINDS: [AggregateKind; 4] = [
    AggregateKind::Count,
    AggregateKind::Sum,
    AggregateKind::Min,
    AggregateKind::Max,
];

fn table(m: &mut RunMemory, d: &StandardDialect) -> GroupTable {
    GroupTable::new(&[DataType::Int64], &[0], &specs(), 0, 1 << 30, d, m).unwrap()
}

/// Feed the rows in chunks of `step` and read every group back.
fn run(rows: &[(i64, Option<i64>)], step: usize) -> BTreeMap<i64, Vec<ScalarValue>> {
    let (simd, d, sp) = (
        SimdTable::scalar(),
        StandardDialect::new(),
        MemorySpillStore::new(),
    );
    let mut m = mem();
    let mut t = table(&mut m, &d);
    for part in rows.chunks(step) {
        let mut c = chunk(part);
        let mut cx = GroupCx {
            simd: &simd,
            dialect: &d,
            mem: &mut m,
            spill: &sp,
        };
        // SAFETY: the chunk holds only Int64 columns, so there is no view to be live.
        unsafe {
            t.update(&mut c, &[None, None, None, None, None], &mut cx)
                .unwrap()
        };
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
    assert_eq!(t.groups() as usize, out.len());
    t.release(&mut m, &sp).unwrap();
    out
}

fn reference(rows: &[(i64, Option<i64>)]) -> BTreeMap<i64, Vec<ScalarValue>> {
    let d = StandardDialect::new();
    let mut by: BTreeMap<i64, (i64, Vec<ScalarValue>)> = BTreeMap::new();
    for (k, v) in rows {
        let e = by.entry(*k).or_default();
        e.0 += 1;
        if let Some(v) = v {
            e.1.push(ScalarValue::Int64(*v));
        }
    }
    by.into_iter()
        .map(|(k, (star, vals))| {
            let mut out = vec![ScalarValue::Int64(star)];
            for kind in KINDS {
                let r = if vals.is_empty() && kind != AggregateKind::Count {
                    ScalarValue::Null
                } else {
                    eval_agg_values(kind, &d, vals.clone()).unwrap()
                };
                out.push(r);
            }
            (k, out)
        })
        .collect()
}

#[test]
fn grouped_aggregates_match_the_reference_at_every_chunk_size() {
    let rows: Vec<_> = (0..5000i64)
        .map(|i| {
            let k = (i * 7919) % 613;
            (k, (i % 5 != 0).then_some((i * 31) % 1001 - 500))
        })
        .collect();
    let want = reference(&rows);
    for step in [1, 17, 1000, DEFAULT_CHUNK_CAP] {
        assert_eq!(run(&rows, step), want, "chunk size {step}");
    }
}

#[test]
fn growth_to_ten_million_groups_touches_a_bounded_number_of_slots_per_call() {
    let (simd, d, sp) = (
        SimdTable::scalar(),
        StandardDialect::new(),
        MemorySpillStore::new(),
    );
    let mut m = mem();
    let mut t = GroupTable::new(
        &[DataType::Int64],
        &[0],
        &specs()[..1],
        0,
        usize::MAX >> 1,
        &d,
        &mut m,
    )
    .unwrap();
    let mut worst = 0;
    let mut next = 0i64;
    while next < 10_000_000 {
        let rows: Vec<_> = (next..next + DEFAULT_CHUNK_CAP as i64)
            .map(|k| (k, None))
            .collect();
        next += DEFAULT_CHUNK_CAP as i64;
        let mut c = chunk(&rows);
        let before = t.slots_touched();
        let mut cx = GroupCx {
            simd: &simd,
            dialect: &d,
            mem: &mut m,
            spill: &sp,
        };
        // SAFETY: Int64 columns only.
        unsafe { t.update(&mut c, &[None], &mut cx).unwrap() };
        worst = worst.max(t.slots_touched() - before);
    }
    // Every inserted row moves 2 and clears 16 slots at most: a call never works in proportion to
    // the table.
    assert!(
        worst <= (DEFAULT_CHUNK_CAP as u64) * 18,
        "worst call touched {worst} slots"
    );
    assert_eq!(t.groups(), next as u64);
    t.release(&mut m, &sp).unwrap();
}

#[test]
fn an_int64_sum_region_holds_one_integer_word_and_no_float() {
    let (d, mut m) = (StandardDialect::new(), mem());
    let sum = [AggSpec {
        op: AggOp::Sum(SumInput::Int),
        col: Some(1),
        ty: DataType::Int64,
    }];
    let t = GroupTable::new(&[DataType::Int64], &[0], &sum, 0, 1 << 30, &d, &mut m).unwrap();
    // The head, then exactly one integer Sum state: no f64 accumulator beside it.
    assert_eq!(t.store().region_width(1).unwrap(), super::HEAD_WIDTH);
    assert_eq!(
        t.store().region_width(2).unwrap(),
        std::mem::size_of::<sagax_simd::agg::SumInt>()
    );
    t.release(&mut m, &MemorySpillStore::new()).unwrap();
}
