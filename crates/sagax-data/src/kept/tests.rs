//! Unit tests of `KeptStore`: layout round trips, page boundaries, spill and read back, the large
//! value path, release and the fence, and sort keys.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use sagax_core::{
    CappedLedger, DataType, JsonValue, KeyWriter, Ledger, NullOrder, Result, SagaxError,
    ScalarValue, SortDir, SpillHandle, SpillStore, StandardDialect,
};

use super::layout::LARGE_MIN;
use super::store::value_len;
use super::{AppendSrc, KeptConfig, KeptStore, KeyCol, KeySpec, RowAddr, RunMemory};
use crate::vector::DataChunk;

/// A ledger that counts live bytes and never refuses.
#[derive(Default)]
struct Live(AtomicUsize, AtomicUsize);

impl Ledger for Live {
    fn try_reserve(&self, bytes: usize) -> Result<()> {
        self.1.fetch_add(1, Ordering::Relaxed);
        self.0.fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }
    fn release(&self, bytes: usize) {
        self.0.fetch_sub(bytes, Ordering::Relaxed);
    }
    fn used_bytes(&self) -> usize {
        self.0.load(Ordering::Relaxed)
    }
}

/// A spill store of plain vectors: `MemorySpillStore` frees a dropped slot later, which Miri
/// reports as a leak when a test ends.
#[derive(Default)]
struct Plain(std::sync::Mutex<Vec<Option<Vec<u8>>>>);

impl Plain {
    /// Spill slots created and not yet dropped.
    fn live(&self) -> usize {
        self.slots().map_or(0, |v| v.iter().flatten().count())
    }

    fn slots(&self) -> Result<std::sync::MutexGuard<'_, Vec<Option<Vec<u8>>>>> {
        self.0
            .lock()
            .map_err(|_| SagaxError::Spill("poisoned".to_owned()))
    }
}

impl SpillStore for Plain {
    fn create_spill(&self) -> Result<SpillHandle> {
        let mut v = self.slots()?;
        v.push(Some(Vec::new()));
        Ok(SpillHandle(v.len() as u64))
    }
    fn write_spill(&self, h: SpillHandle, bytes: &[u8]) -> Result<()> {
        let mut v = self.slots()?;
        let slot = v
            .get_mut(h.0 as usize - 1)
            .and_then(Option::as_mut)
            .ok_or_else(|| SagaxError::Spill("unknown handle".to_owned()))?;
        slot.extend_from_slice(bytes);
        Ok(())
    }
    fn read_spill(&self, h: SpillHandle, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        let v = self.slots()?;
        let slot = v
            .get(h.0 as usize - 1)
            .and_then(Option::as_ref)
            .ok_or_else(|| SagaxError::Spill("unknown handle".to_owned()))?;
        let at = (offset as usize).min(slot.len());
        Ok(slot[at..(at + max_len).min(slot.len())].to_vec())
    }
    fn drop_spill(&self, h: SpillHandle) {
        if let Ok(mut v) = self.slots()
            && let Some(s) = v.get_mut(h.0 as usize - 1)
        {
            *s = None;
        }
    }
}

/// A spill store that counts writes per call and can corrupt what it reads.
#[derive(Default)]
struct Spy {
    inner: Plain,
    writes: AtomicUsize,
    write_bytes: AtomicUsize,
    corrupt: AtomicUsize,
}

impl SpillStore for Spy {
    fn create_spill(&self) -> Result<SpillHandle> {
        self.inner.create_spill()
    }
    fn write_spill(&self, h: SpillHandle, bytes: &[u8]) -> Result<()> {
        self.writes.fetch_add(1, Ordering::Relaxed);
        self.write_bytes.fetch_add(bytes.len(), Ordering::Relaxed);
        self.inner.write_spill(h, bytes)
    }
    fn read_spill(&self, h: SpillHandle, offset: u64, max_len: usize) -> Result<Vec<u8>> {
        let mut v = self.inner.read_spill(h, offset, max_len)?;
        let at = self.corrupt.load(Ordering::Relaxed);
        if at > 0 && at <= v.len() {
            v[at - 1] ^= 0xff;
        }
        Ok(v)
    }
    fn drop_spill(&self, h: SpillHandle) {
        self.inner.drop_spill(h);
    }
}

fn ledger() -> (Arc<Live>, RunMemory) {
    let l = Arc::new(Live::default());
    let mut mem = RunMemory::default();
    mem.bind(&(Arc::clone(&l) as Arc<dyn Ledger>)).unwrap();
    (l, mem)
}

fn build(schema: &[DataType], rows: &[Vec<ScalarValue>]) -> DataChunk {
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

fn rows_of(c: &DataChunk) -> Vec<Vec<ScalarValue>> {
    (0..c.selection.len())
        .map(|i| {
            c.columns
                .iter()
                // SAFETY: the chunk's backing memory is alive in every test.
                .map(|col| unsafe { col.get_scalar(c.selection.get(i) as usize) })
                .collect()
        })
        .collect()
}

fn cfg(rpp: u16, budget: usize) -> KeptConfig {
    KeptConfig {
        rows_per_page: rpp,
        budget,
        key_bound: 0,
    }
}

fn append_from(
    s: &mut KeptStore,
    c: &DataChunk,
    from: usize,
    mem: &mut RunMemory,
    sp: &dyn SpillStore,
) -> (usize, Vec<RowAddr>) {
    let n = c.selection.len();
    let mut addrs = vec![RowAddr::new(0, 0); n - from];
    let cols: Vec<usize> = (0..s.width()).collect();
    let src = AppendSrc {
        chunk: c,
        from,
        cols: &cols,
        keys: None,
    };
    // SAFETY: the chunk's backing memory is alive in every test.
    let k = unsafe { s.append_selected(&src, mem, sp, &mut addrs).unwrap() };
    addrs.truncate(k);
    (k, addrs)
}

fn append_all(
    s: &mut KeptStore,
    c: &DataChunk,
    mem: &mut RunMemory,
    sp: &dyn SpillStore,
) -> Vec<RowAddr> {
    let (k, addrs) = append_from(s, c, 0, mem, sp);
    assert_eq!(k, c.selection.len());
    addrs
}

fn gather(s: &KeptStore, addrs: &[RowAddr]) -> Vec<Vec<ScalarValue>> {
    let cols: Vec<usize> = (0..s.width()).collect();
    let mut out = DataChunk::empty();
    s.gather(addrs, &cols, &mut out).unwrap();
    rows_of(&out)
}

fn text(n: usize, seed: u8) -> String {
    (0..n)
        .map(|i| char::from(b'a' + (i as u8).wrapping_add(seed) % 26))
        .collect()
}

fn every_type() -> (Vec<DataType>, Vec<Vec<ScalarValue>>) {
    let schema = vec![
        DataType::Bool,
        DataType::Int64,
        DataType::Float64,
        DataType::Timestamp,
        DataType::String,
        DataType::Bytes,
        DataType::FixedVector(3),
        DataType::Json,
        DataType::List(Box::new(DataType::String)),
        DataType::Tuple(vec![DataType::Int64, DataType::String]),
    ];
    let row = |i: i64| -> Vec<ScalarValue> {
        if i % 5 == 4 {
            return vec![ScalarValue::Null; 10];
        }
        vec![
            ScalarValue::Bool(i % 2 == 0),
            ScalarValue::Int64(i * 1_000_003 - 7),
            ScalarValue::Float64(i as f64 / 8.0),
            ScalarValue::Timestamp(i * 99),
            ScalarValue::String(match i % 4 {
                0 => String::new(),
                1 => text(12, 1),
                2 => text(13, 2),
                _ => text(300 + i as usize, 3),
            }),
            ScalarValue::Bytes(vec![i as u8; (i as usize * 7) % 40]),
            ScalarValue::FixedVector(vec![i as f32, -1.5, 0.25]),
            ScalarValue::Json(JsonValue::Array(vec![
                JsonValue::Int(i),
                JsonValue::String(text(20, 4)),
            ])),
            ScalarValue::List(vec![
                ScalarValue::String(text(3, 5)),
                ScalarValue::String(text(40, 6)),
            ]),
            ScalarValue::List(vec![
                ScalarValue::Int64(i),
                ScalarValue::String(text(30, 7)),
            ]),
        ]
    };
    (schema, (0..23).map(row).collect())
}

#[test]
fn every_type_with_nulls_empty_and_long_values_round_trips() {
    let (schema, rows) = every_type();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(gather(&s, &addrs), rows);
    // A reversed order is an arbitrary order of the same addresses.
    let rev: Vec<_> = addrs.iter().rev().copied().collect();
    let want: Vec<_> = rows.iter().rev().cloned().collect();
    assert_eq!(gather(&s, &rev), want);
}

#[test]
fn a_page_boundary_inside_a_chunk_keeps_every_row() {
    let schema = [DataType::Int64, DataType::String];
    let rows: Vec<_> = (0..10)
        .map(|i| {
            vec![
                ScalarValue::Int64(i),
                ScalarValue::String(text(20 + i as usize, 0)),
            ]
        })
        .collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(4, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(s.page_count(), 3);
    assert_eq!(addrs[3].page(), 0);
    assert_eq!((addrs[4].page(), addrs[4].slot()), (1, 0));
    assert_eq!(gather(&s, &addrs), rows);
    // A second chunk continues in the open page.
    let again = append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(again[0].page(), 2);
    assert_eq!(s.page_rows(2), Some(4));
}

#[test]
fn a_selection_and_a_resume_position_pick_the_right_rows() {
    let schema = [DataType::Int64, DataType::String];
    let rows: Vec<_> = (0..12)
        .map(|i| {
            vec![
                ScalarValue::Int64(i),
                ScalarValue::String(text(15, i as u8)),
            ]
        })
        .collect();
    let mut c = build(&schema, &rows);
    c.selection.set_indices(&[1, 3, 4, 8, 11]);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(2, 1 << 30)).unwrap();
    let (k, addrs) = append_from(&mut s, &c, 2, &mut mem, &sp);
    assert_eq!(k, 3);
    let want: Vec<_> = [4usize, 8, 11].iter().map(|&i| rows[i].clone()).collect();
    assert_eq!(gather(&s, &addrs), want);
}

#[test]
fn cell_reads_each_value_without_building_one() {
    let (schema, rows) = every_type();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    for (a, row) in addrs.iter().zip(&rows) {
        for (col, v) in row.iter().enumerate().take(7) {
            let cell = s.cell(*a, col).unwrap();
            match (v, cell) {
                (ScalarValue::Null, crate::CellRef::Null) => {}
                (ScalarValue::Bool(x), crate::CellRef::Bool(y)) => assert_eq!(*x, y),
                (ScalarValue::Int64(x), crate::CellRef::Int64(y)) => assert_eq!(*x, y),
                (ScalarValue::Float64(x), crate::CellRef::Float64(y)) => assert_eq!(*x, y),
                (ScalarValue::Timestamp(x), crate::CellRef::Timestamp(y)) => assert_eq!(*x, y),
                (ScalarValue::String(x), crate::CellRef::Str(y)) => assert_eq!(x, y),
                (ScalarValue::Bytes(x), crate::CellRef::Bytes(y)) => assert_eq!(x, y),
                (ScalarValue::FixedVector(x), crate::CellRef::FixedVector(y)) => assert_eq!(x, y),
                other => panic!("cell {col} differs: {other:?}"),
            }
        }
        for (col, v) in row.iter().enumerate().skip(7) {
            assert_eq!(s.owned(*a, col).unwrap(), *v);
            assert_eq!(s.cell(*a, col).is_err(), *v != ScalarValue::Null);
        }
    }
    assert!(s.owned(addrs[0], 0).is_err());
    assert!(s.cell(addrs[0], 99).is_err());
    assert!(s.cell(RowAddr::new(0, 60), 0).is_err());
}

#[test]
fn spill_page_then_read_page_gives_the_same_bytes_and_cells() {
    let (schema, rows) = every_type();
    let c = build(&schema, &rows);
    let (l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    let before: Vec<Vec<u8>> = (0..s.page_count())
        .map(|p| s.page_bytes(p).unwrap().to_vec())
        .collect();
    let held = s.held();
    for p in 0..s.page_count() {
        s.spill_page(p, &mut mem, &sp).unwrap();
        assert!(s.is_spilled(p) && !s.is_resident(p));
    }
    assert_eq!(s.held(), 0);
    assert!(s.cell(addrs[0], 0).is_err());
    let mut out = DataChunk::empty();
    assert!(s.gather(&addrs, &[0], &mut out).is_err());
    for p in 0..s.page_count() {
        s.read_page(p, &mut mem, &sp).unwrap();
    }
    assert_eq!(s.held(), held);
    let after: Vec<Vec<u8>> = (0..s.page_count())
        .map(|p| s.page_bytes(p).unwrap().to_vec())
        .collect();
    assert_eq!(before, after);
    assert_eq!(gather(&s, &addrs), rows);
    assert!(l.used_bytes() > 0);
}

#[test]
fn release_gives_back_every_charged_byte() {
    let (schema, rows) = every_type();
    let c = build(&schema, &rows);
    let (l, mut mem) = ledger();
    let sp = Spy::default();
    let start = l.used_bytes();
    let mut s = KeptStore::new(&schema, cfg(4, 1 << 30)).unwrap();
    append_all(&mut s, &c, &mut mem, &sp);
    s.spill_page(1, &mut mem, &sp).unwrap();
    assert!(l.used_bytes() > start && mem.held() > 0);
    s.release(&mut mem, &sp).unwrap();
    assert_eq!(mem.held(), 0);
    mem.end_run(0);
    assert_eq!(l.used_bytes(), start);
}

#[test]
fn the_fence_frees_a_released_page_and_refuses_reads_of_it() {
    let schema = [DataType::Int64];
    let rows: Vec<_> = (0..6).map(|i| vec![ScalarValue::Int64(i)]).collect();
    let c = build(&schema, &rows);
    let (l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(2, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    let held = s.held();
    s.release_page(0, &mut mem).unwrap();
    // Marked, not freed: a chunk gathered from it may still be held.
    assert_eq!(s.held(), held);
    assert_eq!(gather(&s, &addrs[..2]), rows[..2]);
    assert!(s.release_page(0, &mut mem).is_err());
    s.fence(&mut mem, &sp).unwrap();
    assert!(s.is_released(0));
    assert!(s.held() < held);
    let mut out = DataChunk::empty();
    assert!(s.gather(&addrs[..2], &[0], &mut out).is_err());
    assert!(s.cell(addrs[0], 0).is_err());
    assert!(s.release_page(0, &mut mem).is_err());
    assert_eq!(gather(&s, &addrs[2..]), rows[2..]);
    s.release(&mut mem, &sp).unwrap();
    assert_eq!(mem.held(), 0, "release returns every charged byte");
    mem.end_run(0);
    assert_eq!(l.used_bytes(), 0);
}

#[test]
fn a_store_at_its_budget_stops_short_and_resumes_after_a_spill() {
    let schema = [DataType::Int64, DataType::String];
    let rows: Vec<_> = (0..40)
        .map(|i| {
            vec![
                ScalarValue::Int64(i),
                ScalarValue::String(text(100, i as u8)),
            ]
        })
        .collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1)).unwrap();
    let mut all = Vec::new();
    let mut from = 0;
    let mut stalls = 0;
    while from < 40 {
        let (k, addrs) = append_from(&mut s, &c, from, &mut mem, &sp);
        all.extend(addrs);
        from += k;
        if from < 40 {
            stalls += 1;
            let open = (0..s.page_count()).find(|&p| s.is_resident(p)).unwrap();
            s.spill_page(open, &mut mem, &sp).unwrap();
        }
    }
    assert!(stalls >= 4);
    for p in 0..s.page_count() {
        if s.is_spilled(p) {
            s.read_page(p, &mut mem, &sp).unwrap();
        }
    }
    assert_eq!(gather(&s, &all), rows);
}

fn big(n: usize, tail: char) -> String {
    let mut s = "x".repeat(n - 1);
    s.push(tail);
    s
}

#[test]
fn a_large_value_is_stored_out_of_line_and_written_to_spill_once() {
    let schema = [DataType::Int64, DataType::String];
    let n = LARGE_MIN + 1000;
    let rows = vec![
        vec![ScalarValue::Int64(1), ScalarValue::String(big(n, 'a'))],
        vec![ScalarValue::Int64(2), ScalarValue::String(big(n + 5, 'b'))],
        vec![
            ScalarValue::Int64(3),
            ScalarValue::String("short".to_owned()),
        ],
    ];
    let c = build(&schema, &rows);
    let (l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert!(
        s.page_bytes(0).unwrap().len() < 2 * LARGE_MIN,
        "no value in the heap"
    );
    assert_eq!(gather(&s, &addrs), rows);
    let held = s.held();
    for round in 0..3 {
        s.spill_page(0, &mut mem, &sp).unwrap();
        assert!(s.held() < held, "round {round}: the values left memory");
        assert!(s.cell(addrs[0], 1).is_err());
        s.read_page(0, &mut mem, &sp).unwrap();
        for a in &addrs[..2] {
            s.load_large(*a, 1, &mut mem, &sp).unwrap();
        }
        assert_eq!(gather(&s, &addrs), rows);
    }
    // Page writes: one per eviction. Large value writes: two, once each, whatever the rounds.
    assert_eq!(sp.writes.load(Ordering::Relaxed), 3 + 2);
    s.release(&mut mem, &sp).unwrap();
    assert_eq!(mem.held(), 0, "release returns every charged byte");
    assert_eq!(sp.inner.live(), 0, "release drops every spill slot");
    mem.end_run(0);
    assert_eq!(l.used_bytes(), 0);
}

#[test]
fn a_value_larger_than_the_budget_goes_straight_to_spill() {
    let schema = [DataType::String];
    let n = 2 * LARGE_MIN;
    let rows = vec![
        vec![ScalarValue::String("a".repeat(20))],
        vec![ScalarValue::String(big(n, 'q'))],
    ];
    let c = build(&schema, &rows);
    let (l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, LARGE_MIN)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(sp.write_bytes.load(Ordering::Relaxed), n);
    assert!(s.held() < n, "the value is not held");
    assert!(s.cell(addrs[1], 0).is_err());
    s.load_large(addrs[1], 0, &mut mem, &sp).unwrap();
    assert!(s.held() >= n);
    assert_eq!(gather(&s, &addrs), rows);
    // Loading again changes nothing.
    let held = s.held();
    s.load_large(addrs[1], 0, &mut mem, &sp).unwrap();
    assert_eq!(s.held(), held);
    s.release(&mut mem, &sp).unwrap();
    mem.end_run(0);
    assert_eq!(l.used_bytes(), 0);
}

#[test]
fn a_value_past_4_gib_is_an_error_not_a_cut() {
    assert_eq!(value_len(u32::MAX as usize).unwrap(), u32::MAX);
    let e = value_len(u32::MAX as usize + 1).unwrap_err();
    assert!(e.to_string().contains("4 GiB"), "{e}");
}

#[test]
fn a_ledger_refusal_with_nothing_to_spill_is_the_error() {
    let schema = [DataType::Int64];
    let c = build(&schema, &[vec![ScalarValue::Int64(1)]]);
    let mut mem = RunMemory::default();
    mem.bind(&(Arc::new(CappedLedger::new(8)) as Arc<dyn Ledger>))
        .unwrap();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let mut addrs = [RowAddr::new(0, 0)];
    let src = AppendSrc {
        chunk: &c,
        from: 0,
        cols: &[0],
        keys: None,
    };
    // SAFETY: the chunk is alive.
    let r = unsafe { s.append_selected(&src, &mut mem, &sp, &mut addrs) };
    assert!(
        matches!(r, Err(SagaxError::MemoryBudgetExceeded { .. })),
        "{r:?}"
    );
}

#[test]
fn bad_input_is_an_error() {
    let schema = [DataType::Int64];
    let c = build(
        &schema,
        &[vec![ScalarValue::Int64(1)], vec![ScalarValue::Int64(2)]],
    );
    let wrong = build(
        &[DataType::String],
        &[vec![ScalarValue::String("x".to_owned())]],
    );
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let mut one = [RowAddr::new(0, 0)];
    let src = |chunk| AppendSrc {
        chunk,
        from: 0,
        cols: &[0],
        keys: None,
    };
    // SAFETY: the chunks are alive.
    unsafe {
        assert!(
            s.append_selected(&src(&wrong), &mut mem, &sp, &mut one)
                .is_err()
        );
        assert!(
            s.append_selected(&src(&c), &mut mem, &sp, &mut one)
                .is_err()
        );
    }
    let mut out = DataChunk::empty();
    let many = vec![RowAddr::new(0, 0); 1025];
    assert!(s.gather(&many, &[0], &mut out).is_err());
    assert!(
        KeptStore::new(
            &schema,
            KeptConfig {
                key_bound: 70_000,
                ..cfg(8, 1)
            }
        )
        .is_err()
    );
}

#[test]
fn a_damaged_spilled_page_is_an_error_never_a_panic() {
    let schema = [DataType::Int64, DataType::String, DataType::Json];
    let rows: Vec<_> = (0..6)
        .map(|i| {
            vec![
                ScalarValue::Int64(i),
                ScalarValue::String(text(40, i as u8)),
                ScalarValue::Json(JsonValue::Array(vec![JsonValue::Int(i)])),
            ]
        })
        .collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let probe = {
        let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
        append_all(&mut s, &c, &mut mem, &sp);
        s.page_bytes(0).unwrap().len()
    };
    // Flip one byte at a time across the header, then sampled bytes of the rest.
    let spots: Vec<usize> = (1..=40).chain((41..=probe).step_by(97)).collect();
    for at in spots {
        let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
        let addrs = append_all(&mut s, &c, &mut mem, &sp);
        s.spill_page(0, &mut mem, &sp).unwrap();
        sp.corrupt.store(at, Ordering::Relaxed);
        let read = s.read_page(0, &mut mem, &sp);
        sp.corrupt.store(0, Ordering::Relaxed);
        // Bytes 0..8 and 12..28 are the magic, length, columns, heap start, heap top and rows per page.
        if (1..=8).contains(&at) || (13..=28).contains(&at) {
            assert!(read.is_err(), "a damaged header byte {at} must be refused");
        }
        if read.is_ok() {
            // The flip fell on a value: reading every cell must still not panic.
            for a in &addrs {
                for col in 0..3 {
                    let _ = s.cell(*a, col);
                    let _ = s.owned(*a, col);
                }
            }
            let mut out = DataChunk::empty();
            let _ = s.gather(&addrs, &[0, 1, 2], &mut out);
        } else {
            assert!(s.is_spilled(0), "a failed read leaves the page in spill");
        }
        s.release(&mut mem, &sp).unwrap();
    }
}

#[test]
fn a_string_that_is_not_utf8_is_refused_when_the_page_is_read_back() {
    let schema = [DataType::String];
    let c = build(&schema, &[vec![ScalarValue::String("ab".repeat(20))]]);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    append_all(&mut s, &c, &mut mem, &sp);
    let heap = s.page_bytes(0).unwrap().len() - 40;
    s.spill_page(0, &mut mem, &sp).unwrap();
    sp.corrupt.store(heap + 1, Ordering::Relaxed);
    let e = s.read_page(0, &mut mem, &sp).unwrap_err();
    assert!(e.to_string().contains("damaged"), "{e}");
}

#[test]
fn a_sort_key_is_encoded_into_the_heap_and_cut_at_the_width() {
    let schema = [DataType::Int64, DataType::String, DataType::Int64];
    let rows = vec![
        vec![
            ScalarValue::Int64(5),
            ScalarValue::String("a".repeat(50)),
            ScalarValue::Int64(1),
        ],
        vec![
            ScalarValue::Int64(-5),
            ScalarValue::String("bc".to_owned()),
            ScalarValue::Int64(2),
        ],
        vec![ScalarValue::Null, ScalarValue::Null, ScalarValue::Int64(3)],
    ];
    let c = build(&schema, &rows);
    let d = StandardDialect::new();
    let key_cols = [
        KeyCol {
            col: 0,
            dir: SortDir::Asc,
            nulls: NullOrder::NullsFirst,
        },
        KeyCol {
            col: 1,
            dir: SortDir::Desc,
            nulls: NullOrder::NullsLast,
        },
        KeyCol {
            col: 2,
            dir: SortDir::Asc,
            nulls: NullOrder::NullsFirst,
        },
    ];
    let keys = KeySpec {
        dialect: &d,
        cols: &key_cols,
        width: 16,
    };
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(
        &schema,
        KeptConfig {
            key_bound: keys.bound(),
            ..cfg(8, 1 << 30)
        },
    )
    .unwrap();
    let mut addrs = [RowAddr::new(0, 0); 3];
    let src = AppendSrc {
        chunk: &c,
        from: 0,
        cols: &[0, 1, 2],
        keys: Some(&keys),
    };
    // SAFETY: the chunk is alive.
    assert_eq!(
        unsafe { s.append_selected(&src, &mut mem, &sp, &mut addrs).unwrap() },
        3
    );
    for (i, row) in rows.iter().enumerate() {
        let mut buf = vec![0u8; keys.bound()];
        let mut w = KeyWriter::new(&mut buf);
        let mut cut = None;
        for (c, kc) in key_cols.iter().enumerate() {
            w.begin_segment(keys.width);
            sagax_core::Dialect::encode_sort_key(
                &d,
                row[kc.col].as_param(),
                kc.dir,
                kc.nulls,
                &mut w,
            );
            if w.cut() {
                cut = Some(c as u16);
                break;
            }
        }
        let want = w.written().to_vec();
        let (got, got_cut) = s.key(addrs[i]).unwrap();
        assert_eq!(got, want.as_slice(), "key of row {i}");
        assert_eq!(got_cut, cut, "cut of row {i}");
    }
    assert_eq!(s.key(addrs[0]).unwrap().1, Some(1));
    assert_eq!(s.key(addrs[1]).unwrap().1, None);
    assert_eq!(gather(&s, &addrs), rows);
    let bad = KeySpec { width: 17, ..keys };
    let src = AppendSrc {
        chunk: &c,
        from: 0,
        cols: &[0, 1, 2],
        keys: Some(&bad),
    };
    // SAFETY: the chunk is alive.
    assert!(unsafe { s.append_selected(&src, &mut mem, &sp, &mut addrs) }.is_err());
}

#[test]
fn ledger_calls_follow_pages_not_rows() {
    let schema = [DataType::Int64, DataType::String];
    let rows: Vec<_> = (0..1024)
        .map(|i| {
            vec![
                ScalarValue::Int64(i),
                ScalarValue::String(text(30, i as u8)),
            ]
        })
        .collect();
    let c = build(&schema, &rows);
    let (l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(1024, 1 << 30)).unwrap();
    // Miri runs this test about 50 times slower: fewer chunks still show the charge per page.
    for chunks in if cfg!(miri) { [2usize, 8] } else { [4, 64] } {
        let before = l.1.load(Ordering::Relaxed);
        let pages = s.page_count();
        for _ in 0..chunks {
            append_all(&mut s, &c, &mut mem, &sp);
        }
        let calls = l.1.load(Ordering::Relaxed) - before;
        let new_pages = s.page_count() - pages;
        assert!(new_pages >= chunks);
        // One charge per page, plus a few doublings of the page table.
        assert!(
            calls <= new_pages + 8,
            "{calls} ledger calls for {new_pages} pages"
        );
    }
}

#[test]
fn rows_appended_after_releasing_the_open_page_survive_the_fence() {
    let schema = [DataType::Int64];
    let one = |i| build(&schema, &[vec![ScalarValue::Int64(i)]]);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let a0 = append_all(&mut s, &one(1), &mut mem, &sp);
    s.release_page(a0[0].page(), &mut mem).unwrap();
    let a1 = append_all(&mut s, &one(2), &mut mem, &sp);
    assert_ne!(
        a1[0].page(),
        a0[0].page(),
        "a retired page takes no more rows"
    );
    s.fence(&mut mem, &sp).unwrap();
    assert_eq!(gather(&s, &a1), vec![vec![ScalarValue::Int64(2)]]);
}

/// Append `c` to `s`, spilling a resident page whenever the store stalls, and return the rounds
/// it took (a stall that never ends is the failure).
fn append_with_spills(
    s: &mut KeptStore,
    c: &DataChunk,
    mem: &mut RunMemory,
    sp: &Spy,
) -> (usize, Vec<RowAddr>) {
    let n = c.selection.len();
    let (mut from, mut all) = (0, Vec::new());
    for round in 0..20 {
        let (k, addrs) = append_from(s, c, from, mem, sp);
        all.extend(addrs);
        from += k;
        if from == n {
            return (round, all);
        }
        if let Some(p) = (0..s.page_count()).find(|&p| s.is_resident(p)) {
            s.spill_page(p, mem, sp).unwrap();
        }
    }
    (usize::MAX, all)
}

#[test]
fn a_value_that_fits_the_budget_alone_is_appended() {
    let schema = [DataType::String];
    let n = LARGE_MIN + 8;
    let rows = vec![vec![ScalarValue::String(big(n, 'z'))]];
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, n + 1000)).unwrap();
    let (rounds, addrs) = append_with_spills(&mut s, &c, &mut mem, &sp);
    assert!(rounds < 20, "the store stalled for good");
    assert_eq!(gather(&s, &addrs), rows);
}

#[test]
fn a_ledger_refusal_of_a_large_value_with_nothing_to_spill_writes_it_direct() {
    let schema = [DataType::String];
    let n = LARGE_MIN + 8;
    let rows = vec![vec![ScalarValue::String(big(n, 'z'))]];
    let c = build(&schema, &rows);
    let mut mem = RunMemory::default();
    mem.bind(&(Arc::new(CappedLedger::new(n + 2048)) as Arc<dyn Ledger>))
        .unwrap();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let (rounds, addrs) = append_with_spills(&mut s, &c, &mut mem, &sp);
    assert!(rounds < 20, "the store stalled for good");
    assert_eq!(addrs.len(), 1);
}

#[test]
fn a_chunk_is_measured_once_however_many_pages_it_fills() {
    let schema = [DataType::String];
    let rows: Vec<_> = (0..12)
        .map(|i| vec![ScalarValue::String(big(200_000, (b'a' + i as u8) as char))])
        .collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(256, 1 << 30)).unwrap();
    super::append::MEASURED.with(|m| m.set(0));
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert!(s.page_count() >= 3);
    assert_eq!(super::append::MEASURED.with(|m| m.get()), 12);
    assert_eq!(gather(&s, &addrs[..8]), rows[..8]);
}

#[test]
fn two_release_and_fence_cycles_free_each_batch() {
    let schema = [DataType::Int64];
    let rows: Vec<_> = (0..6).map(|i| vec![ScalarValue::Int64(i)]).collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(2, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    for page in 0..2 {
        s.release_page(page, &mut mem).unwrap();
        s.fence(&mut mem, &sp).unwrap();
        assert!(s.is_released(page));
    }
    assert_eq!(gather(&s, &addrs[4..]), rows[4..]);
    s.release(&mut mem, &sp).unwrap();
    assert_eq!(mem.held(), 0);
}

#[test]
fn releasing_a_store_with_an_in_memory_large_value_returns_its_buffer() {
    let schema = [DataType::String];
    let rows = vec![vec![ScalarValue::String(big(LARGE_MIN + 100, 'k'))]];
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(4, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert!(s.cell(addrs[0], 0).is_ok());
    s.release_page(0, &mut mem).unwrap();
    s.fence(&mut mem, &sp).unwrap();
    assert_eq!(s.held(), 0, "the fence frees the large value");
    s.release(&mut mem, &sp).unwrap();
    assert_eq!(mem.held(), 0);
}

#[test]
fn read_page_and_release_drop_their_spill_slots() {
    let schema = [DataType::String];
    let rows = vec![vec![ScalarValue::String(big(LARGE_MIN + 100, 'k'))]; 3];
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(4, 1 << 30)).unwrap();
    append_all(&mut s, &c, &mut mem, &sp);
    s.spill_page(0, &mut mem, &sp).unwrap();
    // The page slot and the one large value slot.
    assert_eq!(sp.inner.live(), 2);
    s.read_page(0, &mut mem, &sp).unwrap();
    assert_eq!(
        sp.inner.live(),
        1,
        "the page copy is dropped when it is read back"
    );
    s.release(&mut mem, &sp).unwrap();
    assert_eq!(sp.inner.live(), 0, "release drops the large value slot");
}

#[test]
fn a_large_string_that_is_not_utf8_is_refused_when_it_is_read_back() {
    let schema = [DataType::String];
    let rows = vec![vec![ScalarValue::String(big(2 * LARGE_MIN, 'q'))]];
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    // Over the budget, so the value goes straight to spill.
    let mut s = KeptStore::new(&schema, cfg(4, LARGE_MIN)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    sp.corrupt.store(1, Ordering::Relaxed);
    assert!(s.load_large(addrs[0], 0, &mut mem, &sp).is_err());
    sp.corrupt.store(0, Ordering::Relaxed);
    s.load_large(addrs[0], 0, &mut mem, &sp).unwrap();
    assert_eq!(gather(&s, &addrs), rows);
}

#[test]
fn a_refused_page_is_retried_after_idle_pool_buffers_are_released() {
    let schema = [DataType::String];
    let rows: Vec<_> = [3000, 3000, 3000, 6000]
        .iter()
        .map(|&n| vec![ScalarValue::String(big(n, 'p'))])
        .collect();
    let c = build(&schema, &rows);
    let mut mem = RunMemory::default();
    mem.bind(&(Arc::new(CappedLedger::new(8816)) as Arc<dyn Ledger>))
        .unwrap();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(1, 1 << 30)).unwrap();
    let (rounds, addrs) = append_with_spills(&mut s, &c, &mut mem, &sp);
    assert!(rounds < 20, "the store stalled for good");
    assert_eq!(addrs.len(), 4);
}

#[test]
fn the_offsets_scratch_is_sized_once_not_rewritten_per_chunk() {
    let schema = [DataType::Int64];
    let rows: Vec<_> = (0..4).map(|i| vec![ScalarValue::Int64(i)]).collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(s.offs.len(), 8);
    // No column writes it, so a rewrite per chunk would show as a lost marker.
    s.offs.as_mut_slice()[3] = 7;
    append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(s.offs.as_slice()[3], 7);
    assert_eq!(s.offs.len(), 8);
}

fn json_text(n: usize, seed: u8) -> ScalarValue {
    ScalarValue::Json(JsonValue::String(text(n, seed)))
}

#[test]
fn the_nested_scratch_is_charged_to_the_ledger() {
    let schema = [DataType::Json];
    let rows: Vec<_> = (0..8).map(|i| vec![json_text(50_000, i)]).collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert!(s.nested.len() >= 8 * 50_000);
    assert!(
        mem.held() >= s.held() + s.nested.len(),
        "the scratch is out with the run"
    );
    assert_eq!(gather(&s, &addrs), rows);
    s.release(&mut mem, &sp).unwrap();
    assert_eq!(mem.held(), 0);
}

#[test]
fn a_large_nested_value_is_measured_not_copied_and_still_round_trips() {
    let schema = [DataType::Json, DataType::Int64];
    let rows: Vec<_> = (0..3)
        .map(|i| {
            vec![
                json_text(LARGE_MIN + 5000 * (i as usize + 1), i),
                ScalarValue::Int64(i as i64),
            ]
        })
        .collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(
        s.nested.len(),
        0,
        "a large value never stays in the scratch"
    );
    assert_eq!(gather(&s, &addrs), rows);
}

#[test]
fn a_large_nested_value_over_the_budget_goes_straight_to_spill() {
    let schema = [DataType::Json];
    let n = 3 * LARGE_MIN;
    let rows = vec![vec![json_text(n, 1)], vec![json_text(n, 2)]];
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, LARGE_MIN)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert!(sp.write_bytes.load(Ordering::Relaxed) >= 2 * n);
    for a in &addrs {
        s.load_large(*a, 0, &mut mem, &sp).unwrap();
    }
    assert_eq!(gather(&s, &addrs), rows);
}

#[test]
fn the_nested_scratch_is_bounded_by_heap_bytes_not_by_rows() {
    let schema = [DataType::Json];
    let rows: Vec<_> = (0..8).map(|i| vec![json_text(200_000, i)]).collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    super::append::SCRATCH_PEAK.with(|m| m.set(0));
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    let peak = super::append::SCRATCH_PEAK.with(|m| m.get());
    assert!(peak <= super::PAGE_MAX + LARGE_MIN, "peak {peak}");
    assert_eq!(gather(&s, &addrs), rows);
}

#[test]
fn a_nested_value_past_4_gib_is_an_error_without_being_copied() {
    use crate::string_view::StringView;
    use crate::vector::ColumnData;
    // Two views of 2 GiB over one zeroed (lazily mapped) buffer: a list of them is past u32.
    let half = 1usize << 31;
    let buf = vec![0u8; half];
    let schema = [DataType::List(Box::new(DataType::Bytes))];
    let row = vec![ScalarValue::List(vec![
        ScalarValue::Bytes(Vec::new()),
        ScalarValue::Bytes(Vec::new()),
    ])];
    let mut c = build(&schema, &[row]);
    let ColumnData::List { child, .. } = &mut c.columns[0].data else {
        panic!("a list column");
    };
    // SAFETY: `buf` outlives the chunk and is never written.
    let view = unsafe { StringView::from_borrowed(&buf) };
    child.data = ColumnData::Bytes(vec![view, view]);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let mut addrs = [RowAddr::new(0, 0)];
    let src = AppendSrc {
        chunk: &c,
        from: 0,
        cols: &[0],
        keys: None,
    };
    // SAFETY: the views point into `buf`, which is alive.
    let e = unsafe { s.append_selected(&src, &mut mem, &sp, &mut addrs) }.unwrap_err();
    assert!(e.to_string().contains("4 GiB"), "{e}");
}

/// The keys `append_selected` stores for `rows` equal the dialect's own encoding of the full
/// values, byte for byte and cut for cut, for every key column type, across page boundaries.
#[test]
fn keys_of_every_type_equal_the_dialect_encoding_of_the_full_values() {
    let schema = [
        DataType::Bool,
        DataType::Int64,
        DataType::Float64,
        DataType::Timestamp,
        DataType::String,
        DataType::Bytes,
        DataType::FixedVector(2),
        DataType::Json,
        DataType::List(Box::new(DataType::Int64)),
        DataType::Tuple(vec![DataType::Int64]),
        DataType::Null,
    ];
    let multi = |n: usize| "aé€😀".chars().cycle().take(n).collect::<String>();
    let rows: Vec<Vec<ScalarValue>> = (0..13)
        .map(|i| {
            if i % 4 == 3 {
                return vec![ScalarValue::Null; schema.len()];
            }
            vec![
                ScalarValue::Bool(i % 2 == 0),
                ScalarValue::Int64(i - 6),
                ScalarValue::Float64(i as f64 / 4.0),
                ScalarValue::Timestamp(i * 7),
                ScalarValue::String(multi(i as usize * 3)),
                ScalarValue::Bytes(vec![i as u8; i as usize * 2]),
                ScalarValue::FixedVector(vec![i as f32, 0.5]),
                ScalarValue::Json(JsonValue::Int(i)),
                ScalarValue::List(vec![ScalarValue::Int64(i)]),
                ScalarValue::List(vec![ScalarValue::Int64(i)]),
                ScalarValue::Null,
            ]
        })
        .collect();
    let c = build(&schema, &rows);
    let d = StandardDialect::new();
    for width in [3usize, 6, 16] {
        // One key column at a time, then all of them, so a cut in one column hides the rest.
        let mut sets: Vec<Vec<usize>> = (0..schema.len()).map(|c| vec![c]).collect();
        sets.push((0..schema.len()).collect());
        for set in sets {
            let key_cols: Vec<KeyCol> = set
                .iter()
                .map(|&col| KeyCol {
                    col,
                    dir: if col % 2 == 0 {
                        SortDir::Asc
                    } else {
                        SortDir::Desc
                    },
                    nulls: NullOrder::NullsLast,
                })
                .collect();
            let keys = KeySpec {
                dialect: &d,
                cols: &key_cols,
                width,
            };
            let (_l, mut mem) = ledger();
            let sp = Spy::default();
            let mut s = KeptStore::new(
                &schema,
                KeptConfig {
                    key_bound: keys.bound(),
                    ..cfg(5, 1 << 30)
                },
            )
            .unwrap();
            let cols: Vec<usize> = (0..schema.len()).collect();
            let src = AppendSrc {
                chunk: &c,
                from: 0,
                cols: &cols,
                keys: Some(&keys),
            };
            let mut addrs = vec![RowAddr::new(0, 0); rows.len()];
            // SAFETY: the chunk is alive.
            let k = unsafe { s.append_selected(&src, &mut mem, &sp, &mut addrs).unwrap() };
            assert_eq!(k, rows.len());
            for (i, row) in rows.iter().enumerate() {
                let mut buf = vec![0u8; keys.bound()];
                let mut w = KeyWriter::new(&mut buf);
                let mut cut = None;
                for (n, kc) in key_cols.iter().enumerate() {
                    w.begin_segment(keys.width);
                    sagax_core::Dialect::encode_sort_key(
                        &d,
                        row[kc.col].as_param(),
                        kc.dir,
                        kc.nulls,
                        &mut w,
                    );
                    if w.cut() {
                        cut = Some(n as u16);
                        break;
                    }
                }
                let (got, got_cut) = s.key(addrs[i]).unwrap();
                assert_eq!(
                    got,
                    w.written(),
                    "key of row {i}, width {width}, cols {set:?}"
                );
                assert_eq!(got_cut, cut, "cut of row {i}, width {width}, cols {set:?}");
            }
        }
    }
}

#[test]
fn gather_checks_every_address_before_it_reads_a_slot() {
    let schema = [DataType::Int64, DataType::Bool, DataType::String];
    let rows: Vec<_> = (0..6)
        .map(|i| {
            vec![
                ScalarValue::Int64(i),
                ScalarValue::Bool(i % 2 == 0),
                ScalarValue::String(text(20, i as u8)),
            ]
        })
        .collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(4, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    let cols = [0, 1, 2];
    let mut out = DataChunk::empty();
    // A slot at or past the page's rows, and a page that does not exist, are errors.
    let past = RowAddr::new(1, 2);
    assert!(s.gather(&[addrs[0], past], &cols, &mut out).is_err());
    let gone = RowAddr::new(9, 0);
    assert!(s.gather(&[addrs[0], gone], &cols, &mut out).is_err());
    // Rows from two pages in an interleaved order resolve each time the page changes.
    let mixed = [addrs[5], addrs[0], addrs[4], addrs[1]];
    let want: Vec<_> = [5, 0, 4, 1].iter().map(|&i| rows[i].clone()).collect();
    assert_eq!(gather(&s, &mixed), want);
    assert!(gather(&s, &[]).is_empty());
    // A spilled page is an error for the whole gather.
    s.spill_page(0, &mut mem, &sp).unwrap();
    assert!(s.gather(&addrs, &cols, &mut out).is_err());
}

#[test]
fn a_selected_position_past_a_column_is_an_error_for_every_copy_loop() {
    for ty in [
        DataType::Bool,
        DataType::Int64,
        DataType::Float64,
        DataType::Timestamp,
        DataType::FixedVector(2),
        DataType::String,
        DataType::Bytes,
    ] {
        let schema = [ty.clone()];
        let rows = vec![vec![ScalarValue::Null], vec![ScalarValue::Null]];
        let mut c = build(&schema, &rows);
        c.selection.set_indices(&[0, 7]);
        let (_l, mut mem) = ledger();
        let sp = Spy::default();
        let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
        let mut addrs = [RowAddr::new(0, 0); 2];
        let src = AppendSrc {
            chunk: &c,
            from: 0,
            cols: &[0],
            keys: None,
        };
        // SAFETY: the chunk is alive; the position past the column is what is under test.
        let r = unsafe { s.append_selected(&src, &mut mem, &sp, &mut addrs) };
        assert!(r.is_err(), "{ty:?}");
    }
}

#[test]
fn only_the_first_large_value_of_a_row_may_overrun_the_budget() {
    let schema = [DataType::String, DataType::String, DataType::String];
    let (budget, n) = (300_000, 298_000);
    let rows = vec![vec![
        ScalarValue::String(big(n, 'a')),
        ScalarValue::String(big(n, 'b')),
        ScalarValue::String(big(n, 'c')),
    ]];
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, budget)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert!(s.held() < 2 * n, "held {} bytes", s.held());
    assert!(sp.write_bytes.load(Ordering::Relaxed) >= 2 * n);
    for col in 0..3 {
        s.load_large(addrs[0], col, &mut mem, &sp).unwrap();
    }
    assert_eq!(gather(&s, &addrs), rows);
}
