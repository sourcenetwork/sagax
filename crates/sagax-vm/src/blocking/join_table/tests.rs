//! Tests of the join table for Inner: every result equals the reference's definition of the join
//! (per probe row in order, the build rows whose keys are `total_cmp` equal in build order, NULL
//! keys matching nothing), over keys of one row, of many rows and of more rows than a chunk, mixed
//! key types, NULLs, selections and chunk-sized outputs; seal and probe stay within their budgets
//! per call; no store page is written after its append; the ledger balances.

use core::cmp::Ordering;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering as Atomic;

use sagax_core::{DataType, Ledger, MemorySpillStore, Result, ScalarValue};
use sagax_data::kept::RunMemory;
use sagax_data::{DEFAULT_CHUNK_CAP, DataChunk};
use sagax_simd::SimdTable;

use super::{JoinConfig, JoinTable, ProbeCursor, Probed};

type Row = Vec<ScalarValue>;

/// A ledger that counts live bytes and never refuses.
#[derive(Default)]
struct Live(AtomicUsize);

impl Ledger for Live {
    fn try_reserve(&self, bytes: usize) -> Result<()> {
        self.0.fetch_add(bytes, Atomic::Relaxed);
        Ok(())
    }
    fn release(&self, bytes: usize) {
        self.0.fetch_sub(bytes, Atomic::Relaxed);
    }
    fn used_bytes(&self) -> usize {
        self.0.load(Atomic::Relaxed)
    }
}

struct Harness {
    mem: RunMemory,
    ledger: Arc<Live>,
    spill: MemorySpillStore,
    simd: SimdTable,
}

fn harness() -> Harness {
    let ledger = Arc::new(Live::default());
    let dynamic: Arc<dyn Ledger> = ledger.clone();
    let mut mem = RunMemory::default();
    mem.bind(&dynamic).expect("bind");
    Harness {
        mem,
        ledger,
        spill: MemorySpillStore::new(),
        simd: SimdTable::scalar(),
    }
}

fn chunk_of(schema: &[DataType], rows: &[Row]) -> DataChunk {
    let mut c = DataChunk::with_schema(schema, rows.len().max(1));
    {
        let DataChunk { columns, arena, .. } = &mut c;
        for row in rows {
            for (col, v) in columns.iter_mut().zip(row) {
                col.push_scalar(v, arena).expect("push");
            }
        }
    }
    c.row_count = rows.len();
    c.selection.reset_flat(rows.len());
    c
}

fn chunks_of(schema: &[DataType], rows: &[Row]) -> Vec<DataChunk> {
    rows.chunks(1000).map(|r| chunk_of(schema, r)).collect()
}

fn rows_of(c: &DataChunk) -> Vec<Row> {
    (0..c.selection.len())
        .map(|p| {
            let phys = usize::from(c.selection.get(p));
            c.columns
                .iter()
                // SAFETY: the test chunks' long views point into arenas or pages still held.
                .map(|col| unsafe { col.get_scalar(phys) })
                .collect()
        })
        .collect()
}

/// The reference's inner join: per probe row, the build rows with equal keys in build order.
fn oracle(left: &[Row], right: &[Row], lk: &[usize], rk: &[usize]) -> Vec<Row> {
    let mut out = Vec::new();
    for l in left {
        if lk.iter().any(|&k| l[k].is_null()) {
            continue;
        }
        for r in right {
            if rk.iter().any(|&k| r[k].is_null()) {
                continue;
            }
            if lk
                .iter()
                .zip(rk)
                .all(|(&a, &b)| l[a].total_cmp(&r[b]) == Ordering::Equal)
            {
                out.push(l.iter().chain(r).cloned().collect());
            }
        }
    }
    out
}

fn same(a: &[Row], b: &[Row]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| format!("{x:?}") == format!("{y:?}"))
}

struct Case<'a> {
    right_schema: &'a [DataType],
    right: &'a [Row],
    left_schema: &'a [DataType],
    left: &'a [Row],
    rk: &'a [usize],
    lk: &'a [usize],
    keep_null_keys: bool,
}

/// Run the join through the table, probing chunk by chunk with a small budget so cursors are used.
fn run(h: &mut Harness, case: &Case<'_>, probe_budget: usize) -> Vec<Row> {
    let cfg = JoinConfig {
        budget: 1 << 30,
        keep_null_keys: case.keep_null_keys,
    };
    let mut t = JoinTable::new(case.right_schema, case.rk, cfg, &mut h.mem).expect("new");
    for mut c in chunks_of(case.right_schema, case.right) {
        t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill)
            .expect("ingest");
    }
    let mut budget = 1000;
    while !t.seal(&mut h.mem, &mut budget).expect("seal") {
        budget = 1000;
    }
    let left_cols: Vec<usize> = (0..case.left_schema.len()).collect();
    let mut out_rows = Vec::new();
    for lc in chunks_of(case.left_schema, case.left) {
        let mut out = DataChunk::empty();
        let mut cursor = ProbeCursor::default();
        loop {
            let mut budget = probe_budget;
            let st = t
                .probe(
                    &h.simd,
                    &lc,
                    case.lk,
                    &left_cols,
                    &mut out,
                    &mut cursor,
                    &mut budget,
                )
                .expect("probe");
            assert!(out.selection.len() <= DEFAULT_CHUNK_CAP);
            out_rows.extend(rows_of(&out));
            if st == Probed::Done {
                break;
            }
        }
    }
    t.release(&mut h.mem, &h.spill).expect("release");
    out_rows
}

fn check(case: &Case<'_>) {
    let want = oracle(case.left, case.right, case.lk, case.rk);
    for budget in [1_000_000, 37] {
        let mut h = harness();
        let got = run(&mut h, case, budget);
        assert!(same(&got, &want), "budget {budget}: got {} rows, want {}", got.len(), want.len());
        h.mem.end_run(0);
        assert_eq!(h.ledger.used_bytes(), 0, "the ledger balances");
    }
}

fn long(i: u64) -> String {
    format!("customer-segment-{i:0>24}")
}

const INT_STR_INT: [DataType; 3] = [DataType::Int64, DataType::String, DataType::Int64];

#[test]
fn unique_keys_match_the_reference() {
    let right: Vec<Row> = (0..200)
        .map(|i| vec![ScalarValue::Int64(i), ScalarValue::String(long(i as u64)), ScalarValue::Int64(i * 3)])
        .collect();
    let left: Vec<Row> = (0..500)
        .map(|i| vec![ScalarValue::Int64((i * 7) % 300), ScalarValue::String(format!("l{i}")), ScalarValue::Int64(i)])
        .collect();
    check(&Case {
        right_schema: &INT_STR_INT,
        right: &right,
        left_schema: &INT_STR_INT,
        left: &left,
        rk: &[0],
        lk: &[0],
        keep_null_keys: false,
    });
}

#[test]
fn repeated_keys_come_out_in_build_order() {
    let right: Vec<Row> = (0..300)
        .map(|i| vec![ScalarValue::Int64(i % 5), ScalarValue::String(long(i as u64)), ScalarValue::Int64(i)])
        .collect();
    let left: Vec<Row> = (0..20)
        .map(|i| vec![ScalarValue::Int64(i % 8), ScalarValue::String(format!("l{i}")), ScalarValue::Int64(i)])
        .collect();
    check(&Case {
        right_schema: &INT_STR_INT,
        right: &right,
        left_schema: &INT_STR_INT,
        left: &left,
        rk: &[0],
        lk: &[0],
        keep_null_keys: false,
    });
}

#[test]
fn a_key_with_more_rows_than_a_chunk_is_split_across_calls() {
    let right: Vec<Row> = (0..2500)
        .map(|i| vec![ScalarValue::Int64(1), ScalarValue::String(long(i as u64)), ScalarValue::Int64(i)])
        .collect();
    let left: Vec<Row> = [1i64, 2, 1]
        .iter()
        .map(|&k| vec![ScalarValue::Int64(k), ScalarValue::String("l".to_owned()), ScalarValue::Int64(0)])
        .collect();
    let case = Case {
        right_schema: &INT_STR_INT,
        right: &right,
        left_schema: &INT_STR_INT,
        left: &left,
        rk: &[0],
        lk: &[0],
        keep_null_keys: false,
    };
    check(&case);
    let mut h = harness();
    assert_eq!(run(&mut h, &case, 1_000_000).len(), 5000);
}

#[test]
fn null_keys_match_nothing_whether_or_not_the_table_keeps_them() {
    let right: Vec<Row> = (0..60)
        .map(|i| {
            let k = if i % 4 == 0 { ScalarValue::Null } else { ScalarValue::Int64(i % 6) };
            vec![k, ScalarValue::String(long(i as u64)), ScalarValue::Int64(i)]
        })
        .collect();
    let left: Vec<Row> = (0..30)
        .map(|i| {
            let k = if i % 5 == 0 { ScalarValue::Null } else { ScalarValue::Int64(i % 7) };
            vec![k, ScalarValue::String(format!("l{i}")), ScalarValue::Int64(i)]
        })
        .collect();
    for keep in [false, true] {
        check(&Case {
            right_schema: &INT_STR_INT,
            right: &right,
            left_schema: &INT_STR_INT,
            left: &left,
            rk: &[0],
            lk: &[0],
            keep_null_keys: keep,
        });
    }
    let mut h = harness();
    let cfg = |keep| JoinConfig { budget: 1 << 30, keep_null_keys: keep };
    for (keep, rows) in [(false, 45), (true, 60)] {
        let mut t = JoinTable::new(&INT_STR_INT, &[0], cfg(keep), &mut h.mem).expect("new");
        for mut c in chunks_of(&INT_STR_INT, &right) {
            t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill).expect("ingest");
        }
        assert_eq!(t.rows(), rows);
        t.release(&mut h.mem, &h.spill).expect("release");
    }
}

#[test]
fn int64_and_float64_keys_are_total_cmp_equal() {
    let ints = [DataType::Int64, DataType::Int64];
    let floats = [DataType::Float64, DataType::Int64];
    let int_rows: Vec<Row> = [3, 0, 9_007_199_254_740_993, -7, 4]
        .iter()
        .enumerate()
        .map(|(i, &k)| vec![ScalarValue::Int64(k), ScalarValue::Int64(i as i64)])
        .collect();
    let float_rows: Vec<Row> = [3.0, -0.0, 0.0, 9_007_199_254_740_992.0, f64::NAN, 4.5, -7.0, f64::NAN, 4.0]
        .iter()
        .enumerate()
        .map(|(i, &k)| vec![ScalarValue::Float64(k), ScalarValue::Int64(i as i64)])
        .collect();
    for (rs, r, ls, l) in [
        (&ints, &int_rows, &floats, &float_rows),
        (&floats, &float_rows, &ints, &int_rows),
        (&floats, &float_rows, &floats, &float_rows),
    ] {
        check(&Case { right_schema: rs, right: r, left_schema: ls, left: l, rk: &[0], lk: &[0], keep_null_keys: false });
    }
    // -0.0 equals 0.0 and a NaN equals a NaN; 2^53 + 1 does not equal 2^53.
    let want = oracle(&float_rows, &float_rows, &[0], &[0]);
    assert!(want.len() > float_rows.len());
}

#[test]
fn types_that_are_not_comparable_never_match() {
    let int_rows: Vec<Row> = [0, 1].iter().map(|&k| vec![ScalarValue::Int64(k)]).collect();
    let bool_rows: Vec<Row> = [false, true].iter().map(|&k| vec![ScalarValue::Bool(k)]).collect();
    let str_rows: Vec<Row> = ["abc", "a-long-string-over-twelve"].iter().map(|s| vec![ScalarValue::String((*s).to_owned())]).collect();
    let byte_rows: Vec<Row> = ["abc", "a-long-string-over-twelve"].iter().map(|s| vec![ScalarValue::Bytes(s.as_bytes().to_vec())]).collect();
    for (rs, r, ls, l) in [
        (DataType::Int64, &int_rows, DataType::Bool, &bool_rows),
        (DataType::Bool, &bool_rows, DataType::Int64, &int_rows),
        (DataType::String, &str_rows, DataType::Bytes, &byte_rows),
        (DataType::Bytes, &byte_rows, DataType::String, &str_rows),
    ] {
        let (right_schema, left_schema) = ([rs], [ls]);
        let case = Case {
            right_schema: &right_schema,
            right: r,
            left_schema: &left_schema,
            left: l,
            rk: &[0],
            lk: &[0],
            keep_null_keys: false,
        };
        assert!(oracle(l, r, &[0], &[0]).is_empty());
        check(&case);
    }
}

#[test]
fn strings_equal_in_their_first_bytes_are_told_apart() {
    let keys = [
        "abcd", "abcdefghijkl", "abcdefghijklmnop", "abcdefghijklmnopq", "abcdefghijklmnoZ",
        "abcdefghijklmnopqrstuvwxyz0123456789ABCD", "abcdefghijklmnopqrstuvwxyz0123456789ABCE", "abcX", "",
    ];
    let right: Vec<Row> = keys
        .iter()
        .enumerate()
        .flat_map(|(i, s)| {
            (0..2).map(move |j| {
                vec![
                    ScalarValue::Int64(j),
                    ScalarValue::String((*s).to_owned()),
                    ScalarValue::Int64(i as i64 * 2 + j),
                ]
            })
        })
        .collect();
    let left: Vec<Row> = keys
        .iter()
        .rev()
        .chain(["abcdefghijklmnopqr", "abcdefghijk"].iter())
        .enumerate()
        .map(|(i, s)| {
            vec![
                ScalarValue::Int64((i % 2) as i64),
                ScalarValue::String((*s).to_owned()),
                ScalarValue::Int64(i as i64),
            ]
        })
        .collect();
    for keys in [&[0usize, 1][..], &[1][..]] {
        check(&Case {
            right_schema: &INT_STR_INT,
            right: &right,
            left_schema: &INT_STR_INT,
            left: &left,
            rk: keys,
            lk: keys,
            keep_null_keys: false,
        });
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn random_rows(rng: &mut Rng, n: u64, domain: u64, float_key: bool) -> Vec<Row> {
    (0..n)
        .map(|i| {
            let k = rng.below(domain) as i64;
            let key = match rng.below(8) {
                0 => ScalarValue::Null,
                _ if float_key => ScalarValue::Float64(k as f64),
                _ => ScalarValue::Int64(k),
            };
            let s = match rng.below(12) {
                0 => ScalarValue::Null,
                1 => ScalarValue::String(String::new()),
                2 | 3 => ScalarValue::String(format!("s{}", rng.below(3))),
                _ => ScalarValue::String(long(rng.below(4))),
            };
            vec![key, s, ScalarValue::Int64(i as i64)]
        })
        .collect()
}

#[test]
fn random_inputs_match_the_reference() {
    for seed in 1..40u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let (nr, nl, domain) = (rng.below(300), rng.below(300), 1 + rng.below(20));
        let float_left = seed % 3 == 0;
        let right = random_rows(&mut rng, nr, domain, false);
        let left = random_rows(&mut rng, nl, domain, float_left);
        let left_schema = [if float_left { DataType::Float64 } else { DataType::Int64 }, DataType::String, DataType::Int64];
        let keys: &[usize] = if seed % 2 == 0 { &[0] } else { &[0, 1] };
        check(&Case {
            right_schema: &INT_STR_INT,
            right: &right,
            left_schema: &left_schema,
            left: &left,
            rk: keys,
            lk: keys,
            keep_null_keys: seed % 5 == 0,
        });
    }
}

#[test]
fn selections_of_the_build_and_probe_chunks_are_honoured() {
    let right: Vec<Row> = (0..90)
        .map(|i| vec![ScalarValue::Int64(i % 9), ScalarValue::String(long(i as u64)), ScalarValue::Int64(i)])
        .collect();
    let left: Vec<Row> = (0..60)
        .map(|i| vec![ScalarValue::Int64(i % 11), ScalarValue::String(format!("l{i}")), ScalarValue::Int64(i)])
        .collect();
    let rsel: Vec<u16> = (0..90).filter(|i| i % 3 != 1).collect();
    let lsel: Vec<u16> = (0..60).filter(|i| i % 2 == 0).collect();
    let pick = |rows: &[Row], sel: &[u16]| -> Vec<Row> { sel.iter().map(|&i| rows[usize::from(i)].clone()).collect() };
    let want = oracle(&pick(&left, &lsel), &pick(&right, &rsel), &[0], &[0]);

    let mut h = harness();
    let cfg = JoinConfig { budget: 1 << 30, keep_null_keys: false };
    let mut t = JoinTable::new(&INT_STR_INT, &[0], cfg, &mut h.mem).expect("new");
    let mut rc = chunk_of(&INT_STR_INT, &right);
    rc.selection.set_indices(&rsel);
    t.ingest(&h.simd, &mut rc, &mut h.mem, &h.spill).expect("ingest");
    assert_eq!(rc.selection.len(), rsel.len(), "the build chunk's selection is given back");
    let mut budget = usize::MAX;
    assert!(t.seal(&mut h.mem, &mut budget).expect("seal"));
    let mut lc = chunk_of(&INT_STR_INT, &left);
    lc.selection.set_indices(&lsel);
    let (mut out, mut cursor, mut budget) = (DataChunk::empty(), ProbeCursor::default(), usize::MAX);
    let st = t.probe(&h.simd, &lc, &[0], &[0, 1, 2], &mut out, &mut cursor, &mut budget).expect("probe");
    assert_eq!(st, Probed::Done);
    assert!(same(&rows_of(&out), &want));
    t.release(&mut h.mem, &h.spill).expect("release");
}

#[test]
fn an_empty_build_side_matches_nothing() {
    let left: Vec<Row> = (0..5).map(|i| vec![ScalarValue::Int64(i), ScalarValue::String(long(1)), ScalarValue::Int64(i)]).collect();
    check(&Case { right_schema: &INT_STR_INT, right: &[], left_schema: &INT_STR_INT, left: &left, rk: &[0], lk: &[0], keep_null_keys: false });
}

#[test]
fn a_table_is_probed_only_after_seal_and_filled_only_before() {
    let mut h = harness();
    let cfg = JoinConfig { budget: 1 << 30, keep_null_keys: false };
    let mut t = JoinTable::new(&INT_STR_INT, &[0], cfg, &mut h.mem).expect("new");
    let lc = chunk_of(&INT_STR_INT, &[vec![ScalarValue::Int64(1), ScalarValue::Null, ScalarValue::Int64(1)]]);
    let (mut out, mut cursor, mut budget) = (DataChunk::empty(), ProbeCursor::default(), 100);
    assert!(t.probe(&h.simd, &lc, &[0], &[0], &mut out, &mut cursor, &mut budget).is_err());
    let mut budget = usize::MAX;
    assert!(t.seal(&mut h.mem, &mut budget).expect("seal"));
    let mut rc = chunk_of(&INT_STR_INT, &[vec![ScalarValue::Int64(1), ScalarValue::Null, ScalarValue::Int64(1)]]);
    assert!(t.ingest(&h.simd, &mut rc, &mut h.mem, &h.spill).is_err());
    t.release(&mut h.mem, &h.spill).expect("release");
}

fn big_case(distinct: bool) -> (Vec<Row>, Vec<Row>) {
    let right: Vec<Row> = (0..100_000i64)
        .map(|i| vec![ScalarValue::Int64(if distinct { i } else { 7 }), ScalarValue::String(format!("p{i}")), ScalarValue::Int64(i)])
        .collect();
    let left = vec![vec![ScalarValue::Int64(if distinct { 54_321 } else { 7 }), ScalarValue::String("l".to_owned()), ScalarValue::Int64(0)]];
    (right, left)
}

#[test]
fn seal_and_probe_stay_within_their_budgets_per_call() {
    const SEAL_BUDGET: usize = 4096;
    const PROBE_BUDGET: usize = 300;
    for distinct in [false, true] {
        let (right, left) = big_case(distinct);
        let mut h = harness();
        let cfg = JoinConfig { budget: 1 << 30, keep_null_keys: false };
        let mut t = JoinTable::new(&INT_STR_INT, &[0], cfg, &mut h.mem).expect("new");
        for mut c in chunks_of(&INT_STR_INT, &right) {
            t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill).expect("ingest");
        }
        // Three passes over the rows cannot fit fewer calls than this when each does at most its
        // budget plus a chunk of work, and the seal finishes.
        let mut calls = 0usize;
        let mut budget = SEAL_BUDGET;
        while !t.seal(&mut h.mem, &mut budget).expect("seal") {
            calls += 1;
            budget = SEAL_BUDGET;
        }
        assert!(calls + 1 >= 3 * right.len() / (SEAL_BUDGET + DEFAULT_CHUNK_CAP), "distinct {distinct}: {calls} calls");

        let lc = chunk_of(&INT_STR_INT, &left);
        let (mut out, mut cursor) = (DataChunk::empty(), ProbeCursor::default());
        let (mut pairs, mut probe_calls) = (0usize, 0usize);
        loop {
            let mut budget = PROBE_BUDGET;
            let st = t.probe(&h.simd, &lc, &[0], &[0], &mut out, &mut cursor, &mut budget).expect("probe");
            assert!(out.selection.len() <= PROBE_BUDGET, "a call emits at most its budget of pairs");
            pairs += out.selection.len();
            probe_calls += 1;
            if st == Probed::Done {
                break;
            }
        }
        if distinct {
            assert_eq!((pairs, probe_calls), (1, 1));
        } else {
            assert_eq!(pairs, 100_000);
            assert!(probe_calls >= 100_000 / PROBE_BUDGET);
        }
        t.release(&mut h.mem, &h.spill).expect("release");
        h.mem.end_run(0);
        assert_eq!(h.ledger.used_bytes(), 0);
    }
}

#[test]
fn no_store_page_is_written_after_its_append() {
    let right: Vec<Row> = (0..3000)
        .map(|i| vec![ScalarValue::Int64(i % 40), ScalarValue::String(long(i as u64)), ScalarValue::Int64(i)])
        .collect();
    let left: Vec<Row> = (0..100).map(|i| vec![ScalarValue::Int64(i % 50), ScalarValue::String("l".to_owned()), ScalarValue::Int64(i)]).collect();
    let mut h = harness();
    let cfg = JoinConfig { budget: 1 << 30, keep_null_keys: false };
    let mut t = JoinTable::new(&INT_STR_INT, &[0], cfg, &mut h.mem).expect("new");
    for mut c in chunks_of(&INT_STR_INT, &right) {
        t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill).expect("ingest");
    }
    let snapshot = |t: &JoinTable| -> Vec<Vec<u8>> {
        (0..t.store.page_count()).map(|p| t.store.page_bytes(p).expect("page").to_vec()).collect()
    };
    let before = snapshot(&t);
    let mut budget = usize::MAX;
    assert!(t.seal(&mut h.mem, &mut budget).expect("seal"));
    let lc = chunk_of(&INT_STR_INT, &left);
    let (mut out, mut cursor) = (DataChunk::empty(), ProbeCursor::default());
    loop {
        let mut budget = usize::MAX;
        let st = t.probe(&h.simd, &lc, &[0], &[0, 1, 2], &mut out, &mut cursor, &mut budget).expect("probe");
        if st == Probed::Done {
            break;
        }
    }
    assert_eq!(before, snapshot(&t));
    t.release(&mut h.mem, &h.spill).expect("release");
}
