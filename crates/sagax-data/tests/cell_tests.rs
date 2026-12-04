//! Borrowed cell and row access: values, selections, backing memory and allocation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use sagax_core::{DataType, JsonValue, ScalarValue};
use sagax_data::{CellRef, ChunkArena, ColumnData, DataChunk, StringView};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
// Per thread, set only around the measured loop, so another thread's allocations are never counted.
// A const-initialised Cell needs no allocation and has no destructor, so reading it here is safe.
thread_local! { static COUNTING: Cell<bool> = const { Cell::new(false) }; }

// SAFETY: forwards every call to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if COUNTING.with(Cell::get) {
            ALLOCS.fetch_add(1, Ordering::SeqCst);
        }
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        if COUNTING.with(Cell::get) {
            ALLOCS.fetch_add(1, Ordering::SeqCst);
        }
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

const LONG: &str = "a string that is well over twelve bytes";

fn schema() -> Vec<DataType> {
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
        DataType::FixedVector(2),
        DataType::Tuple(vec![DataType::Int64, DataType::String]),
    ]
}

fn row(i: i64) -> Vec<ScalarValue> {
    vec![
        ScalarValue::Null,
        ScalarValue::Bool(i % 2 == 0),
        ScalarValue::Int64(i),
        ScalarValue::Float64(i as f64 * 0.5),
        ScalarValue::Timestamp(i * 1000),
        ScalarValue::String(if i % 2 == 0 {
            "short".into()
        } else {
            format!("{LONG} {i}")
        }),
        ScalarValue::Bytes(vec![i as u8; (i as usize) * 7 % 20]),
        ScalarValue::Json(JsonValue::Int(i)),
        ScalarValue::List((0..i).map(ScalarValue::Int64).collect()),
        ScalarValue::FixedVector(vec![i as f32, -1.5]),
        ScalarValue::List(vec![ScalarValue::Int64(i), ScalarValue::String("t".into())]),
    ]
}

fn chunk(n: i64) -> DataChunk {
    let mut c = DataChunk::with_schema(&schema(), 16);
    for i in 0..n {
        for (col, v) in c.columns.iter_mut().zip(row(i)) {
            col.push_scalar(&v, &mut c.arena).unwrap();
        }
    }
    c.row_count = n as usize;
    c.selection.reset_flat(n as usize);
    c
}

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
                .map(|i| to_scalar(&unsafe { child.cell(i) }.unwrap()))
                .collect(),
        ),
    }
}

fn owned_rows(c: &DataChunk) -> Vec<Vec<ScalarValue>> {
    (0..c.selection.len())
        .map(|p| {
            let phys = c.selection.get(p) as usize;
            c.columns
                .iter()
                .map(|col| unsafe { col.get_scalar(phys) })
                .collect()
        })
        .collect()
}

fn borrowed_rows(c: &DataChunk) -> Vec<Vec<ScalarValue>> {
    unsafe { c.rows() }
        .map(|r| {
            (0..r.width())
                .map(|i| to_scalar(&r.cell(i).unwrap()))
                .collect()
        })
        .collect()
}

#[test]
fn every_type_and_null_match_owned_rows() {
    let mut c = chunk(6);
    for col in c.columns.iter_mut().skip(1) {
        col.validity.set(3, false);
    }
    assert_eq!(borrowed_rows(&c), owned_rows(&c));
    let r = unsafe { c.rows() }.nth(3).unwrap();
    assert!((1..11).all(|i| matches!(r.cell(i).unwrap(), CellRef::Null)));
    assert!(matches!(
        unsafe { c.rows() }.nth(2).unwrap().cell(5).unwrap(),
        CellRef::Str("short")
    ));
}

#[test]
fn selection_flat_indexed_and_empty() {
    let mut c = chunk(8);
    assert_eq!(unsafe { c.rows() }.len(), 8);
    let mut it = unsafe { c.rows() };
    it.next();
    assert_eq!(it.len(), 7);
    it.nth(3);
    assert_eq!(it.len(), 3);
    c.selection.set_indices(&[6, 1, 4]);
    let mut it = unsafe { c.rows() };
    assert_eq!(it.len(), 3);
    it.next();
    assert_eq!(it.len(), 2);
    it.nth(1);
    assert_eq!(it.len(), 0);
    let got = borrowed_rows(&c);
    assert_eq!(got, owned_rows(&c));
    assert_eq!(got[0][2], ScalarValue::Int64(6));
    assert_eq!(got[1][2], ScalarValue::Int64(1));
    c.selection.set_indices(&[]);
    assert_eq!(unsafe { c.rows() }.count(), 0);
}

#[test]
fn inline_long_page_and_arena_strings() {
    let page = format!("{LONG}-in-a-page").into_bytes();
    let mut c = DataChunk::with_schema(&[DataType::String, DataType::Bytes], 4);
    let mut arena = ChunkArena::default();
    let views = [
        // SAFETY: `page` outlives every read below.
        unsafe { StringView::from_borrowed(&page) },
        StringView::from_arena(LONG.as_bytes(), &mut arena).unwrap(),
        StringView::from_arena(b"tiny", &mut arena).unwrap(),
    ];
    for v in views {
        for col in &mut c.columns {
            match &mut col.data {
                ColumnData::String(x) | ColumnData::Bytes(x) => x.push(v),
                _ => unreachable!(),
            }
            col.validity.push(true);
        }
    }
    c.row_count = 3;
    c.selection.reset_flat(3);
    let rows: Vec<_> = unsafe { c.rows() }.collect();
    assert!(matches!(rows[0].cell(0).unwrap(), CellRef::Str(s) if s.as_bytes() == page));
    assert!(matches!(rows[1].cell(0).unwrap(), CellRef::Str(LONG)));
    assert!(matches!(rows[2].cell(1).unwrap(), CellRef::Bytes(b"tiny")));
}

#[test]
fn bad_input_is_an_error() {
    let mut c = chunk(2);
    let r = unsafe { c.rows() }.next().unwrap();
    assert!(r.cell(99).is_err());
    assert!(unsafe { c.columns[2].cell(5) }.is_err());
    let bad = [0xffu8; 20];
    // SAFETY: `bad` outlives the read.
    let v = unsafe { StringView::from_borrowed(&bad) };
    if let ColumnData::String(x) = &mut c.columns[5].data {
        x[0] = v;
    }
    assert!(unsafe { c.columns[5].cell(0) }.is_err());
}

#[test]
fn iterating_rows_and_reading_cells_allocates_nothing() {
    let c = chunk(32);
    let before = ALLOCS.load(Ordering::SeqCst);
    COUNTING.with(|c| c.set(true));
    let mut sum = 0i64;
    for r in unsafe { c.rows() } {
        for i in 0..r.width() {
            match r.cell(i).unwrap() {
                CellRef::Int64(v) => sum += v,
                CellRef::Str(s) => sum += s.len() as i64,
                CellRef::Bytes(b) => sum += b.len() as i64,
                CellRef::List { child, range } => {
                    for k in range {
                        if let CellRef::Int64(v) = unsafe { child.cell(k) }.unwrap() {
                            sum += v;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    COUNTING.with(|c| c.set(false));
    let after = ALLOCS.load(Ordering::SeqCst);
    assert!(sum > 0);
    assert_eq!(after, before);
}
