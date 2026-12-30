//! Tests of the join kinds: Left, Right, Full, Semi and Anti with and without an ON filter against
//! the reference's definition, an ON filter that fails on a later candidate, the candidate budget of
//! a probe row with many matches, the drain of unmatched build rows, and the output chunk held
//! across a sink that is full (no value is copied).

use sagax_core::{Ledger, ScalarValue};
use sagax_data::{CellRef, DEFAULT_CHUNK_CAP, DataChunk};
use sagax_plan::JoinKind;

use super::tests::{
    Case, INT_STR_INT, KINDS, OnFn, Rng, Row, TestOn, check, check_on, chunk_of, chunks_of,
    harness, long, oracle_kind, random_rows, rows_of, same,
};
use super::{DrainCursor, JoinConfig, JoinTable, OnFilter, ProbeCursor, Probed};

fn int(v: &ScalarValue) -> i64 {
    match v {
        ScalarValue::Int64(x) => *x,
        _ => 0,
    }
}

/// `(left col 2 + right col 2) % 3 != 0`: the combined row is the three left columns then the three
/// right columns. Never fails.
fn on_sum(row: &Row) -> Result<bool, ()> {
    Ok((int(&row[2]) + int(&row[5])) % 3 != 0)
}

/// Fails when the right column 2 is 7 and the left key is not NULL; passes otherwise.
fn on_fails_at_seven(row: &Row) -> Result<bool, ()> {
    if int(&row[5]) == 7 { Err(()) } else { Ok(true) }
}

#[test]
fn six_kinds_without_an_on_filter_match_the_reference() {
    let right: Vec<Row> = (0..300)
        .map(|i| {
            let k = if i % 9 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(i % 7)
            };
            vec![
                k,
                ScalarValue::String(long(i as u64)),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let left: Vec<Row> = (0..120)
        .map(|i| {
            let k = if i % 11 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(i % 10)
            };
            vec![
                k,
                ScalarValue::String(format!("left-{i:0>20}")),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    check(&Case {
        right_schema: &INT_STR_INT,
        right: &right,
        left_schema: &INT_STR_INT,
        left: &left,
        rk: &[0],
        lk: &[0],
    });
}

#[test]
fn six_kinds_with_an_on_filter_match_the_reference() {
    for seed in 1..30u64 {
        let mut rng = Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let (nr, nl, domain) = (rng.below(250), rng.below(250), 1 + rng.below(12));
        let right = random_rows(&mut rng, nr, domain, false);
        let left = random_rows(&mut rng, nl, domain, false);
        let keys: &[usize] = if seed % 2 == 0 { &[0] } else { &[0, 1] };
        let case = Case {
            right_schema: &INT_STR_INT,
            right: &right,
            left_schema: &INT_STR_INT,
            left: &left,
            rk: keys,
            lk: keys,
        };
        for kind in KINDS {
            // A filter that cannot fail lets Semi and Anti stop at the first passing pair; one
            // that is only declared fallible has every candidate evaluated. Both give the same.
            check_on(&case, kind, Some((&on_sum as &OnFn<'_>, false)));
            check_on(&case, kind, Some((&on_sum as &OnFn<'_>, true)));
        }
    }
}

#[test]
fn an_on_filter_that_rejects_every_candidate_pads_left_and_full_and_passes_anti() {
    let right: Vec<Row> = (0..40)
        .map(|i| {
            vec![
                ScalarValue::Int64(i % 4),
                ScalarValue::String(long(i as u64)),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let left: Vec<Row> = (0..20)
        .map(|i| {
            vec![
                ScalarValue::Int64(i % 6),
                ScalarValue::String(format!("l{i}")),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let case = Case {
        right_schema: &INT_STR_INT,
        right: &right,
        left_schema: &INT_STR_INT,
        left: &left,
        rk: &[0],
        lk: &[0],
    };
    let never = |_: &Row| -> Result<bool, ()> { Ok(false) };
    for kind in KINDS {
        check_on(&case, kind, Some((&never as &OnFn<'_>, false)));
    }
    let all = oracle_kind(
        &left,
        &right,
        &[0],
        &[0],
        JoinKind::Anti,
        Some(&never as &OnFn<'_>),
        3,
        3,
    )
    .unwrap();
    assert_eq!(all.len(), left.len(), "every left row is anti");
}

#[test]
fn semi_and_anti_with_an_on_filter_that_fails_on_a_later_candidate_fail_as_the_reference() {
    // Key 1 has ten build rows; the filter passes the first candidate and fails at the one whose
    // right column 2 is 7, so a join that stopped at the first passing pair would not fail.
    let right: Vec<Row> = (0..10)
        .map(|i| {
            vec![
                ScalarValue::Int64(1),
                ScalarValue::String(long(i as u64)),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let left: Vec<Row> = vec![vec![
        ScalarValue::Int64(1),
        ScalarValue::String("l".to_owned()),
        ScalarValue::Int64(0),
    ]];
    let case = Case {
        right_schema: &INT_STR_INT,
        right: &right,
        left_schema: &INT_STR_INT,
        left: &left,
        rk: &[0],
        lk: &[0],
    };
    for kind in KINDS {
        assert!(
            oracle_kind(
                &left,
                &right,
                &[0],
                &[0],
                kind,
                Some(&on_fails_at_seven as &OnFn<'_>),
                3,
                3
            )
            .is_err(),
            "{kind:?}: the reference fails"
        );
        // The table is told the filter can fail, so every candidate runs and it fails too.
        check_on(&case, kind, Some((&on_fails_at_seven as &OnFn<'_>, true)));
    }
}

#[test]
fn right_and_full_drain_unmatched_and_null_key_build_rows_in_build_order() {
    let right: Vec<Row> = (0..3000)
        .map(|i| {
            let k = if i % 10 == 0 {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(i)
            };
            vec![
                k,
                ScalarValue::String(long(i as u64)),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let left: Vec<Row> = (0..30)
        .map(|i| {
            vec![
                ScalarValue::Int64(i * 101),
                ScalarValue::String(format!("l{i}")),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let case = Case {
        right_schema: &INT_STR_INT,
        right: &right,
        left_schema: &INT_STR_INT,
        left: &left,
        rk: &[0],
        lk: &[0],
    };
    for kind in [JoinKind::Right, JoinKind::Full] {
        check_on(&case, kind, None);
        check_on(&case, kind, Some((&on_sum as &OnFn<'_>, false)));
    }
}

#[test]
fn selections_of_the_probe_chunk_are_honoured_for_every_kind() {
    let right: Vec<Row> = (0..90)
        .map(|i| {
            vec![
                ScalarValue::Int64(i % 9),
                ScalarValue::String(long(i as u64)),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let left: Vec<Row> = (0..60)
        .map(|i| {
            vec![
                ScalarValue::Int64(i % 11),
                ScalarValue::String(format!("l{i}")),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let lsel: Vec<u16> = (0..60).filter(|i| i % 2 == 0).collect();
    let picked: Vec<Row> = lsel.iter().map(|&i| left[usize::from(i)].clone()).collect();
    for kind in KINDS {
        let want = oracle_kind(&picked, &right, &[0], &[0], kind, None, 3, 3).unwrap();
        let mut h = harness();
        let cfg = JoinConfig {
            budget: 1 << 30,
            kind,
        };
        let mut t = JoinTable::new(&INT_STR_INT, &[0], cfg, &mut h.mem).expect("new");
        for mut c in chunks_of(&INT_STR_INT, &right) {
            t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill)
                .expect("ingest");
        }
        let mut budget = usize::MAX;
        assert!(t.seal(&mut h.mem, &mut budget).expect("seal"));
        let mut lc = chunk_of(&INT_STR_INT, &left);
        lc.selection.set_indices(&lsel);
        let mut got = Vec::new();
        let (mut out, mut cursor) = (DataChunk::empty(), ProbeCursor::default());
        loop {
            let mut budget = usize::MAX;
            let st = t
                .probe(
                    &h.simd,
                    &lc,
                    &[0],
                    &[0, 1, 2],
                    None,
                    &mut out,
                    &mut cursor,
                    &mut budget,
                )
                .expect("probe");
            got.extend(rows_of(&out));
            if st == Probed::Done {
                break;
            }
        }
        let mut drain = DrainCursor::default();
        loop {
            let mut budget = usize::MAX;
            let st = t
                .drain(&INT_STR_INT, &mut out, &mut drain, &mut budget)
                .expect("drain");
            got.extend(rows_of(&out));
            if st == Probed::Done {
                break;
            }
        }
        assert!(same(&got, &want), "{kind:?}");
        t.release(&mut h.mem, &h.spill).expect("release");
    }
}

#[test]
fn a_probe_row_with_many_candidates_stays_within_its_budget_for_every_kind() {
    const PROBE_BUDGET: usize = 300;
    let right: Vec<Row> = (0..100_000i64)
        .map(|i| {
            vec![
                ScalarValue::Int64(7),
                ScalarValue::String(format!("p{i}")),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let left = vec![vec![
        ScalarValue::Int64(7),
        ScalarValue::String("l".to_owned()),
        ScalarValue::Int64(0),
    ]];
    // Right column 2 is even.
    let even = |row: &Row| -> Result<bool, ()> { Ok(int(&row[5]) % 2 == 0) };
    for kind in KINDS {
        let mut h = harness();
        let cfg = JoinConfig {
            budget: 1 << 30,
            kind,
        };
        let mut t = JoinTable::new(&INT_STR_INT, &[0], cfg, &mut h.mem).expect("new");
        for mut c in chunks_of(&INT_STR_INT, &right) {
            t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill)
                .expect("ingest");
        }
        let mut budget = usize::MAX;
        assert!(t.seal(&mut h.mem, &mut budget).expect("seal"));
        let mut on = TestOn {
            f: &even as &OnFn<'_>,
            can_fail: false,
            last: 0,
        };
        let lc = chunk_of(&INT_STR_INT, &left);
        let (mut out, mut cursor) = (DataChunk::empty(), ProbeCursor::default());
        let (mut rows, mut calls) = (0usize, 0usize);
        loop {
            let mut budget = PROBE_BUDGET;
            let st = t
                .probe(
                    &h.simd,
                    &lc,
                    &[0],
                    &[0, 1, 2],
                    Some(&mut on as &mut dyn OnFilter),
                    &mut out,
                    &mut cursor,
                    &mut budget,
                )
                .expect("probe");
            assert!(
                on.last <= PROBE_BUDGET,
                "{kind:?}: {} candidates in one call",
                on.last
            );
            assert!(out.selection.len() <= DEFAULT_CHUNK_CAP);
            on.last = 0;
            rows += out.selection.len();
            calls += 1;
            if st == Probed::Done {
                break;
            }
        }
        let mut drain = DrainCursor::default();
        loop {
            let mut budget = PROBE_BUDGET;
            let st = t
                .drain(&INT_STR_INT, &mut out, &mut drain, &mut budget)
                .expect("drain");
            assert!(out.selection.len() <= PROBE_BUDGET);
            rows += out.selection.len();
            if st == Probed::Done {
                break;
            }
        }
        let want = match kind {
            JoinKind::Inner | JoinKind::Left => 50_000,
            JoinKind::Right | JoinKind::Full => 100_000,
            JoinKind::Semi => 1,
            JoinKind::Anti => 0,
        };
        assert_eq!(rows, want, "{kind:?}");
        match kind {
            // The first passing pair decides the row, so no more than the first call and one more.
            JoinKind::Semi | JoinKind::Anti => assert!(calls <= 2, "{kind:?}: {calls} calls"),
            _ => assert!(calls >= 100_000 / PROBE_BUDGET, "{kind:?}: {calls} calls"),
        }
        t.release(&mut h.mem, &h.spill).expect("release");
        h.mem.end_run(0);
        assert_eq!(Ledger::used_bytes(&*h.ledger), 0, "{kind:?}");
    }
}

#[test]
fn a_sink_that_is_full_inside_an_output_chunk_resumes_without_a_copy() {
    let right: Vec<Row> = (0..64)
        .map(|i| {
            vec![
                ScalarValue::Int64(i % 8),
                ScalarValue::String(long(i as u64)),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let left: Vec<Row> = (0..200)
        .map(|i| {
            vec![
                ScalarValue::Int64(i % 12),
                ScalarValue::String(format!("left-customer-{i:0>20}")),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    for kind in [JoinKind::Inner, JoinKind::Left, JoinKind::Semi] {
        let mut h = harness();
        let cfg = JoinConfig {
            budget: 1 << 30,
            kind,
        };
        let mut t = JoinTable::new(&INT_STR_INT, &[0], cfg, &mut h.mem).expect("new");
        for mut c in chunks_of(&INT_STR_INT, &right) {
            t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill)
                .expect("ingest");
        }
        let mut budget = usize::MAX;
        assert!(t.seal(&mut h.mem, &mut budget).expect("seal"));
        let lc = chunk_of(&INT_STR_INT, &left);
        let want = oracle_kind(&left, &right, &[0], &[0], kind, None, 3, 3).unwrap();
        let pages: Vec<_> = (0..t.store.page_count())
            .map(|p| t.store.page_bytes(p).expect("page").as_ptr_range())
            .collect();
        let (mut out, mut cursor) = (DataChunk::empty(), ProbeCursor::default());
        let mut emitted: Vec<Row> = Vec::new();
        loop {
            let mut budget = usize::MAX;
            let st = t
                .probe(
                    &h.simd,
                    &lc,
                    &[0],
                    &[0, 1, 2],
                    None,
                    &mut out,
                    &mut cursor,
                    &mut budget,
                )
                .expect("probe");
            // The sink takes 25 rows, is full, and the host holds the chunk; the next resume offers
            // the rest from the emit position. The chunk is not touched in between.
            let held = ptr_snapshot(&out);
            let rows = rows_of(&out);
            let mut emit_pos = 0;
            while emit_pos < rows.len() {
                let take = 25.min(rows.len() - emit_pos);
                emitted.extend(rows[emit_pos..emit_pos + take].iter().cloned());
                emit_pos += take;
                assert_eq!(
                    held,
                    ptr_snapshot(&out),
                    "the held chunk is not copied or moved"
                );
            }
            // Every long left view is the probe chunk's own bytes, every long right view a store page's.
            for (j, p) in held.iter().enumerate() {
                let (left_ptr, right_ptr) = *p;
                let probe_row = int(&rows[j][2]) as usize;
                // SAFETY: the probe chunk's views point at its arena, alive here.
                let src = unsafe { lc.columns[1].cell(probe_row) }.expect("cell");
                let CellRef::Str(s) = src else {
                    panic!("string")
                };
                assert_eq!(
                    left_ptr,
                    Some(s.as_ptr() as usize),
                    "{kind:?}: left view copied"
                );
                if let Some(r) = right_ptr {
                    assert!(
                        pages.iter().any(|range| range.contains(&(r as *const u8))),
                        "{kind:?}: right view not in a store page"
                    );
                }
            }
            if st == Probed::Done {
                break;
            }
        }
        assert!(same(&emitted, &want), "{kind:?}");
        t.release(&mut h.mem, &h.spill).expect("release");
    }
}

/// The address of each row's long left string and, when the chunk has a build string column, of
/// the right one (a padded or short value has none).
#[allow(clippy::type_complexity)]
fn ptr_snapshot(out: &DataChunk) -> Vec<(Option<usize>, Option<usize>)> {
    let ptr = |col: usize, row: usize| -> Option<usize> {
        let c = out.columns.get(col)?;
        // SAFETY: the output chunk's views point at live probe bytes or store pages.
        match unsafe { c.cell(row) }.ok()? {
            CellRef::Str(s) if s.len() > 12 => Some(s.as_ptr() as usize),
            _ => None,
        }
    };
    (0..out.selection.len())
        .map(|p| {
            let r = usize::from(out.selection.get(p));
            (ptr(1, r), ptr(4, r))
        })
        .collect()
}

#[test]
fn an_unmatched_probe_row_of_a_left_join_reads_a_null_right_side() {
    let right: Vec<Row> = vec![vec![
        ScalarValue::Int64(1),
        ScalarValue::String(long(1)),
        ScalarValue::Int64(1),
    ]];
    let left: Vec<Row> = vec![
        vec![
            ScalarValue::Int64(2),
            ScalarValue::String("a".to_owned()),
            ScalarValue::Int64(0),
        ],
        vec![
            ScalarValue::Int64(1),
            ScalarValue::String("b".to_owned()),
            ScalarValue::Int64(1),
        ],
        vec![
            ScalarValue::Null,
            ScalarValue::String("c".to_owned()),
            ScalarValue::Int64(2),
        ],
    ];
    let mut h = harness();
    let got = super::tests::run_kind(
        &mut h,
        &Case {
            right_schema: &INT_STR_INT,
            right: &right,
            left_schema: &INT_STR_INT,
            left: &left,
            rk: &[0],
            lk: &[0],
        },
        JoinKind::Left,
        None,
        1_000_000,
    )
    .expect("join");
    let nulls = |i: usize| got[i][3..].iter().all(ScalarValue::is_null);
    assert_eq!(got.len(), 3);
    assert!(nulls(0) && !nulls(1) && nulls(2));
}

/// With `set_out_cap(cap)` no output chunk of the probe or the drain holds more than `cap` rows,
/// whatever the kind, and the rows are the reference's.
#[test]
fn an_output_chunk_never_holds_more_rows_than_the_out_cap() {
    let right: Vec<Row> = (0..300)
        .map(|i| {
            vec![
                ScalarValue::Int64(i % 11),
                ScalarValue::String(long(i as u64)),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    let left: Vec<Row> = (0..60)
        .map(|i| {
            vec![
                ScalarValue::Int64(i % 13),
                ScalarValue::String(format!("l{i}")),
                ScalarValue::Int64(i),
            ]
        })
        .collect();
    for cap in [1usize, 7, 64] {
        for kind in KINDS {
            let want = oracle_kind(&left, &right, &[0], &[0], kind, None, 3, 3).unwrap();
            let mut h = harness();
            let cfg = JoinConfig {
                budget: 1 << 30,
                kind,
            };
            let mut t = JoinTable::new(&INT_STR_INT, &[0], cfg, &mut h.mem).expect("new");
            t.set_out_cap(cap);
            for mut c in chunks_of(&INT_STR_INT, &right) {
                t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill)
                    .expect("ingest");
            }
            let mut budget = usize::MAX;
            assert!(t.seal(&mut h.mem, &mut budget).expect("seal"));
            let lc = chunk_of(&INT_STR_INT, &left);
            let mut got = Vec::new();
            let (mut out, mut cursor) = (DataChunk::empty(), ProbeCursor::default());
            loop {
                let mut budget = usize::MAX;
                let st = t
                    .probe(
                        &h.simd,
                        &lc,
                        &[0],
                        &[0, 1, 2],
                        None,
                        &mut out,
                        &mut cursor,
                        &mut budget,
                    )
                    .expect("probe");
                assert!(out.active_len() <= cap, "{kind:?} cap {cap}: probe chunk");
                got.extend(rows_of(&out));
                if st == Probed::Done {
                    break;
                }
            }
            let mut drain = DrainCursor::default();
            loop {
                let mut budget = usize::MAX;
                let st = t
                    .drain(&INT_STR_INT, &mut out, &mut drain, &mut budget)
                    .expect("drain");
                assert!(out.active_len() <= cap, "{kind:?} cap {cap}: drain chunk");
                got.extend(rows_of(&out));
                if st == Probed::Done {
                    break;
                }
            }
            assert!(same(&got, &want), "{kind:?} cap {cap}");
            t.release(&mut h.mem, &h.spill).expect("release");
        }
    }
}
