//! Tests of the spill of a join table, for every kind: the build side is made larger than its
//! grant so the table writes its pages, partitions the rest and joins in segments, and the output
//! equals the reference's (probe order, build order within a key, unmatched build rows last) with
//! no memory taken beyond the grant: the ledger refuses a reservation over it, so a run that
//! succeeds never held more. Budgets force one spill, several segments in a build partition and
//! R0 (the pages built before the spill) in several segments.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering as Atomic};

use sagax_core::{DataType, Ledger, MemorySpillStore, Result, SagaxError, ScalarValue};
use sagax_data::kept::{RunMemory, page_size_for};
use sagax_data::{DEFAULT_CHUNK_CAP, DataChunk};
use sagax_plan::JoinKind;
use sagax_simd::SimdTable;

use super::tests::{
    INT_STR_INT, KINDS, OnFn, Rng, Row, TestOn, chunks_of, oracle_kind, random_rows, rows_of, same,
};
use super::{JoinConfig, JoinTable, OnFilter, Probed};

/// A ledger with a grant: it refuses what would take it over, and keeps the peak.
struct Capped {
    used: AtomicUsize,
    peak: AtomicUsize,
    grant: usize,
}

impl Ledger for Capped {
    fn try_reserve(&self, bytes: usize) -> Result<()> {
        let now = self.used.load(Atomic::Relaxed) + bytes;
        if now > self.grant {
            return Err(SagaxError::MemoryBudgetExceeded {
                requested: bytes,
                available: self.grant.saturating_sub(now - bytes),
            });
        }
        self.used.store(now, Atomic::Relaxed);
        self.peak.fetch_max(now, Atomic::Relaxed);
        Ok(())
    }
    fn release(&self, bytes: usize) {
        self.used.fetch_sub(bytes, Atomic::Relaxed);
    }
    fn used_bytes(&self) -> usize {
        self.used.load(Atomic::Relaxed)
    }
}

const INTS: [DataType; 3] = [DataType::Int64, DataType::Int64, DataType::Int64];
/// A grant of one mebibyte: pages of a few tens of kilobytes, two partitions.
const GRANT: usize = 1 << 20;

/// What a spilled run produced.
struct Ran {
    rows: Vec<Row>,
    /// Partitions, segments of R0, most segments of one build partition.
    shape: (usize, u32, u32),
    peak: usize,
}

/// A side of a join: its schema, rows and key columns.
struct Side<'a> {
    schema: &'a [DataType],
    rows: &'a [Row],
    keys: &'a [usize],
}

/// Join `left` with `right` through a table with `grant` bytes, the probe side given in chunks
/// and the output taken with a work budget of `work` per call, then drain. The table must spill.
fn run_spilled(
    left: &Side<'_>,
    right: &Side<'_>,
    kind: JoinKind,
    on: Option<(&OnFn<'_>, bool)>,
    grant: usize,
    work: usize,
) -> Result<Ran> {
    let ledger = Arc::new(Capped {
        used: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
        grant,
    });
    let dynamic: Arc<dyn Ledger> = ledger.clone();
    let mut mem = RunMemory::default();
    mem.bind(&dynamic)?;
    let spill = MemorySpillStore::new();
    let simd = SimdTable::scalar();
    let mut t = JoinTable::new(
        right.schema,
        right.keys,
        JoinConfig {
            budget: grant,
            kind,
        },
        &mut mem,
    )?;
    for mut c in chunks_of(right.schema, right.rows) {
        t.ingest(&simd, &mut c, &mut mem, &spill)?;
    }
    assert!(t.is_spilled(), "the build side was made to spill");
    t.finish_build(&mut mem, &spill)?;
    let left_cols: Vec<usize> = (0..left.schema.len()).collect();
    for mut lc in chunks_of(left.schema, left.rows) {
        t.probe_spilled(&simd, &mut lc, left.keys, &left_cols, &mut mem, &spill)?;
    }
    let mut rows = Vec::new();
    let mut test_on = on.map(|(f, can_fail)| TestOn {
        f,
        can_fail,
        last: 0,
    });
    let mut out = DataChunk::empty();
    loop {
        let mut budget = work;
        let st = t.finish_probe(
            &simd,
            test_on.as_mut().map(|f| f as &mut dyn OnFilter),
            &mut out,
            &mut mem,
            &spill,
            &mut budget,
        )?;
        assert!(out.selection.len() <= DEFAULT_CHUNK_CAP);
        rows.extend(rows_of(&out));
        if st == Probed::Done {
            break;
        }
    }
    let shape = t.spill_shape().expect("the table spilled");
    loop {
        let mut budget = work;
        let st = t.drain_spilled(left.schema, &mut out, &mut mem, &spill, &mut budget)?;
        assert!(out.selection.len() <= DEFAULT_CHUNK_CAP);
        rows.extend(rows_of(&out));
        if st == Probed::Done {
            break;
        }
    }
    t.release(&mut mem, &spill)?;
    mem.end_run(0);
    assert_eq!(ledger.used_bytes(), 0, "{kind:?}: the ledger balances");
    Ok(Ran {
        rows,
        shape,
        peak: ledger.peak.load(Atomic::Relaxed),
    })
}

/// Compare a spilled run of `kind` with the reference.
fn check_kind(
    left: &Side<'_>,
    right: &Side<'_>,
    kind: JoinKind,
    on: Option<(&OnFn<'_>, bool)>,
    grant: usize,
    work: usize,
) -> Ran {
    let want = oracle_kind(
        left.rows,
        right.rows,
        left.keys,
        right.keys,
        kind,
        on.map(|(f, _)| f),
        left.schema.len(),
        right.schema.len(),
    );
    let got = run_spilled(left, right, kind, on, grant, work);
    match (got, want) {
        (Ok(ran), Ok(w)) => {
            assert!(
                same(&ran.rows, &w),
                "{kind:?}: got {} rows, want {}",
                ran.rows.len(),
                w.len()
            );
            assert!(ran.peak <= grant, "{kind:?}: the grant holds");
            ran
        }
        (Err(_), Err(())) => Ran {
            rows: Vec::new(),
            shape: (0, 0, 0),
            peak: 0,
        },
        (g, w) => panic!(
            "{kind:?}: got {:?}, want {:?}",
            g.map(|r| r.rows.len()),
            w.map(|r| r.len())
        ),
    }
}

/// Rows of three Int64 columns: a key in `0..domain` (NULL one time in eight), a row number and a
/// small value.
fn int_rows(rng: &mut Rng, n: u64, domain: u64) -> Vec<Row> {
    (0..n)
        .map(|i| {
            let k = match rng.below(8) {
                0 => ScalarValue::Null,
                _ => ScalarValue::Int64(rng.below(domain) as i64),
            };
            vec![
                k,
                ScalarValue::Int64(i as i64),
                ScalarValue::Int64(rng.below(5) as i64),
            ]
        })
        .collect()
}

fn int(v: &ScalarValue) -> i64 {
    match v {
        ScalarValue::Int64(x) => *x,
        _ => 0,
    }
}

/// The combined row is the three left columns then the three right columns.
fn on_sum(row: &Row) -> core::result::Result<bool, ()> {
    Ok((int(&row[2]) + int(&row[5])) % 3 != 0)
}

/// A build side of `n` rows and a probe side of 400, with `domain` keys.
fn sides(n: u64, domain: u64) -> (Vec<Row>, Vec<Row>) {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    (
        int_rows(&mut rng, 400, domain),
        int_rows(&mut rng, n, domain),
    )
}

#[test]
fn a_build_side_over_its_grant_spills_and_every_kind_matches_the_reference() {
    let (left, right) = sides(30_000, 15_000);
    let l = Side {
        schema: &INTS,
        rows: &left,
        keys: &[0],
    };
    let r = Side {
        schema: &INTS,
        rows: &right,
        keys: &[0],
    };
    for kind in KINDS {
        let ran = check_kind(&l, &r, kind, None, GRANT, 5_000);
        assert!(ran.shape.0 >= 2, "{kind:?}: the build side is partitioned");
    }
}

#[test]
fn a_partition_with_several_segments_matches_the_reference() {
    let (left, right) = sides(130_000, 60_000);
    let l = Side {
        schema: &INTS,
        rows: &left,
        keys: &[0],
    };
    let r = Side {
        schema: &INTS,
        rows: &right,
        keys: &[0],
    };
    for kind in KINDS {
        let ran = check_kind(&l, &r, kind, None, GRANT, 50_000);
        assert!(
            ran.shape.2 >= 2,
            "{kind:?}: a build partition needed several segments"
        );
    }
}

#[test]
fn r0_in_several_segments_matches_the_reference() {
    let (left, right) = sides(30_000, 15_000);
    let l = Side {
        schema: &INTS,
        rows: &left,
        keys: &[0],
    };
    let r = Side {
        schema: &INTS,
        rows: &right,
        keys: &[0],
    };
    for kind in KINDS {
        let ran = check_kind(&l, &r, kind, None, GRANT, 50_000);
        assert!(ran.shape.1 >= 2, "{kind:?}: R0 needed several segments");
    }
}

#[test]
fn an_on_filter_is_applied_in_every_pass() {
    let (left, right) = sides(30_000, 3_000);
    let l = Side {
        schema: &INTS,
        rows: &left,
        keys: &[0],
    };
    let r = Side {
        schema: &INTS,
        rows: &right,
        keys: &[0],
    };
    for kind in KINDS {
        check_kind(&l, &r, kind, Some((&on_sum, false)), GRANT, 50_000);
    }
}

#[test]
fn heavy_duplicates_and_null_keys_keep_build_order_within_a_key() {
    let (left, right) = sides(30_000, 500);
    let l = Side {
        schema: &INTS,
        rows: &left[..40],
        keys: &[0],
    };
    let r = Side {
        schema: &INTS,
        rows: &right,
        keys: &[0],
    };
    for kind in KINDS {
        check_kind(&l, &r, kind, None, GRANT, 50_000);
    }
}

#[test]
fn string_columns_survive_the_spill_and_the_merges() {
    let mut rng = Rng(7);
    let right = random_rows(&mut rng, 14_000, 7_000, false);
    let left = random_rows(&mut rng, 300, 7_000, false);
    let l = Side {
        schema: &INT_STR_INT,
        rows: &left,
        keys: &[0],
    };
    let r = Side {
        schema: &INT_STR_INT,
        rows: &right,
        keys: &[0],
    };
    for kind in KINDS {
        check_kind(&l, &r, kind, None, 2 * GRANT, 50_000);
    }
}

#[test]
fn a_small_work_budget_yields_with_the_position_saved() {
    let (left, right) = sides(30_000, 15_000);
    let l = Side {
        schema: &INTS,
        rows: &left[..60],
        keys: &[0],
    };
    let r = Side {
        schema: &INTS,
        rows: &right,
        keys: &[0],
    };
    for kind in [JoinKind::Left, JoinKind::Full, JoinKind::Anti] {
        check_kind(&l, &r, kind, None, GRANT, 997);
    }
}

#[test]
fn no_probe_rows_leave_every_build_row_unmatched_for_right_and_full() {
    let (_, right) = sides(30_000, 15_000);
    let l = Side {
        schema: &INTS,
        rows: &[],
        keys: &[0],
    };
    let r = Side {
        schema: &INTS,
        rows: &right,
        keys: &[0],
    };
    for kind in KINDS {
        check_kind(&l, &r, kind, None, GRANT, 50_000);
    }
}

#[test]
fn a_build_side_within_its_grant_does_not_spill() {
    let (_, right) = sides(2_000, 1_000);
    let mut h = super::tests::harness();
    let mut t = JoinTable::new(
        &INTS,
        &[0],
        JoinConfig {
            budget: GRANT,
            kind: JoinKind::Inner,
        },
        &mut h.mem,
    )
    .expect("table");
    for mut c in chunks_of(&INTS, &right) {
        t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill)
            .expect("ingest");
    }
    assert!(!t.is_spilled());
    let mut budget = usize::MAX;
    assert!(t.seal(&mut h.mem, &mut budget).expect("seal"));
    t.release(&mut h.mem, &h.spill).expect("release");
}

#[test]
fn a_spilled_table_refuses_the_calls_of_a_table_that_did_not_spill() {
    let (left, right) = sides(30_000, 15_000);
    let mut h = super::tests::harness();
    let mut t = JoinTable::new(
        &INTS,
        &[0],
        JoinConfig {
            budget: GRANT,
            kind: JoinKind::Inner,
        },
        &mut h.mem,
    )
    .expect("table");
    for mut c in chunks_of(&INTS, &right) {
        t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill)
            .expect("ingest");
    }
    assert!(t.is_spilled());
    let mut budget = usize::MAX;
    assert!(t.seal(&mut h.mem, &mut budget).is_err());
    t.finish_build(&mut h.mem, &h.spill).expect("finish");
    let lc = chunks_of(&INTS, &left[..10]).remove(0);
    let mut out = DataChunk::empty();
    let mut cursor = super::ProbeCursor::default();
    let mut budget = usize::MAX;
    assert!(
        t.probe(
            &h.simd,
            &lc,
            &[0],
            &[0, 1, 2],
            None,
            &mut out,
            &mut cursor,
            &mut budget
        )
        .is_err()
    );
    t.release(&mut h.mem, &h.spill).expect("release");
}

#[test]
fn the_first_spill_writes_the_pages_as_they_are() {
    let (_, right) = sides(30_000, 15_000);
    let mut h = super::tests::harness();
    let mut t = JoinTable::new(
        &INTS,
        &[0],
        JoinConfig {
            budget: GRANT,
            kind: JoinKind::Inner,
        },
        &mut h.mem,
    )
    .expect("table");
    for mut c in chunks_of(&INTS, &right) {
        t.ingest(&h.simd, &mut c, &mut h.mem, &h.spill)
            .expect("ingest");
    }
    let pages = t.store.page_count();
    assert!(pages > 0);
    for page in 0..pages {
        assert!(
            t.store.is_spilled(page),
            "R0 page {page} was written to spill"
        );
    }
    let sp = t.sp.as_ref().expect("spilled");
    assert_eq!(sp.r0.pages(), pages);
    for page in 0..pages {
        let rows = sp.r0.rows_at(page).expect("rows") as usize;
        let bytes = sp.r0.bytes_at(page).expect("bytes") as usize;
        t.store.read_page(page, &mut h.mem, &h.spill).expect("read");
        assert_eq!(t.store.page_rows(page), Some(rows));
        let first = t.store.page_bytes(page).expect("bytes").to_vec();
        assert_eq!(page_size_for(first.len()), bytes);
        t.store
            .spill_page(page, &mut h.mem, &h.spill)
            .expect("spill");
        t.store
            .read_page(page, &mut h.mem, &h.spill)
            .expect("read again");
        assert_eq!(t.store.page_bytes(page).expect("bytes"), first.as_slice());
        t.store
            .spill_page(page, &mut h.mem, &h.spill)
            .expect("spill again");
    }
    t.release(&mut h.mem, &h.spill).expect("release");
}
