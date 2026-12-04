//! More unit tests of `KeptStore`: the window of a chunk across pages, the nested scratch, the
//! large value budget, sort keys of every type and the checks that guard unchecked reads.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use sagax_core::{
    CappedLedger, DataType, JsonValue, KeyWriter, Ledger, NullOrder, ScalarValue, SortDir,
    StandardDialect,
};

use super::layout::LARGE_MIN;
use super::tests::{Spy, append_all, append_with_spills, big, build, cfg, gather, ledger, text};
use super::{AppendSrc, KeptConfig, KeptStore, KeyCol, KeySpec, RowAddr, RunMemory};
use crate::vector::DataChunk;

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
#[cfg_attr(miri, ignore = "values past 256 KiB are too slow under miri")]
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
#[cfg_attr(miri, ignore = "values past 256 KiB are too slow under miri")]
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
#[cfg_attr(miri, ignore = "values past 256 KiB are too slow under miri")]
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
#[cfg_attr(miri, ignore = "values past 256 KiB are too slow under miri")]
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
    // SAFETY: the call fails, so `out` holds no view.
    assert!(unsafe { s.gather(&[addrs[0], past], &cols, &mut out) }.is_err());
    let gone = RowAddr::new(9, 0);
    // SAFETY: the call fails, so `out` holds no view.
    assert!(unsafe { s.gather(&[addrs[0], gone], &cols, &mut out) }.is_err());
    // Rows from two pages in an interleaved order resolve each time the page changes.
    let mixed = [addrs[5], addrs[0], addrs[4], addrs[1]];
    let want: Vec<_> = [5, 0, 4, 1].iter().map(|&i| rows[i].clone()).collect();
    assert_eq!(gather(&s, &mixed), want);
    assert!(gather(&s, &[]).is_empty());
    // A spilled page is an error for the whole gather.
    s.spill_page(0, &mut mem, &sp).unwrap();
    // SAFETY: the call fails, so `out` holds no view.
    assert!(unsafe { s.gather(&addrs, &cols, &mut out) }.is_err());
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
#[cfg_attr(miri, ignore = "values past 256 KiB are too slow under miri")]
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

fn list_text(n: usize, seed: u8) -> ScalarValue {
    ScalarValue::List(vec![ScalarValue::String(text(n, seed))])
}

/// A store of a nested column and a string column, filled by one chunk of eight rows whose
/// values come in the given sizes.
fn window_of(
    nested: &[usize],
    strings: &[usize],
) -> (KeptStore, Vec<RowAddr>, Vec<Vec<ScalarValue>>, RunMemory) {
    let schema = [DataType::List(Box::new(DataType::String)), DataType::String];
    let rows: Vec<_> = nested
        .iter()
        .zip(strings)
        .enumerate()
        .map(|(i, (&n, &t))| vec![list_text(n, i as u8), ScalarValue::String(text(t, i as u8))])
        .collect();
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    (s, addrs, rows, mem)
}

#[test]
#[cfg_attr(miri, ignore = "values past 256 KiB are too slow under miri")]
fn nested_and_string_values_of_mixed_sizes_across_a_page_boundary_in_one_window() {
    let sizes = [
        240_000, 240_000, 240_000, 240_000, 200_000, 5, 100_000, 240_000,
    ];
    let (s, addrs, rows, _mem) = window_of(&sizes, &[5; 8]);
    // The first page takes four rows, the second the other four: the second page's rows read
    // the window from offset 4, for their sizes and for their nested values.
    assert_eq!(s.page_count(), 2);
    assert_eq!((s.page_rows(0), s.page_rows(1)), (Some(4), Some(4)));
    assert_eq!(gather(&s, &addrs), rows);
}

#[test]
#[cfg_attr(miri, ignore = "values past 256 KiB are too slow under miri")]
fn a_large_nested_value_on_the_second_page_of_a_window_is_placed() {
    // The strings fill a page after four rows; the large nested values sit at positions 1 and 3
    // of the second page, so a window offset that is dropped finds the small values of rows 1
    // and 3 instead.
    let nested = [5, 5, 5, 5, 5, LARGE_MIN + 8000, 5, LARGE_MIN + 16_000];
    let (s, addrs, rows, _mem) = window_of(&nested, &[240_000; 8]);
    assert_eq!(s.page_count(), 2);
    assert_eq!(s.page_rows(0), Some(4));
    assert_eq!(gather(&s, &addrs), rows);
}

#[test]
#[cfg_attr(miri, ignore = "values past 256 KiB are too slow under miri")]
fn a_row_wider_than_a_page_at_a_window_offset_gets_a_page_of_its_own_size() {
    // Five strings of 250 KB take 1.25 MB, more than the page maximum, and sit at offset 1.
    let schema = [const { DataType::String }; 5];
    let narrow = || vec![ScalarValue::String(text(100, 1)); 5];
    let wide = || {
        (0..5)
            .map(|k| ScalarValue::String(text(250_000, k)))
            .collect::<Vec<_>>()
    };
    let rows = vec![narrow(), wide(), narrow()];
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(gather(&s, &addrs), rows);
    assert!(s.held() > super::PAGE_MAX);
}

fn long_rows(tags: &[char]) -> Vec<Vec<ScalarValue>> {
    tags.iter()
        .map(|t| vec![ScalarValue::String(text(40, *t as u8))])
        .collect()
}

#[test]
fn a_gathered_chunk_read_before_the_store_is_dropped_is_sound() {
    let schema = [DataType::String];
    let rows = long_rows(&['A']);
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 20)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(gather(&s, &addrs), rows);
    drop(s);
}

#[test]
fn a_gathered_chunk_read_before_its_page_is_spilled_and_the_run_ends_is_sound() {
    let schema = [DataType::String];
    let rows = long_rows(&['A']);
    let c = build(&schema, &rows);
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 20)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(gather(&s, &addrs), rows);
    s.spill_page(addrs[0].page(), &mut mem, &sp).unwrap();
    mem.end_run(0);
}

#[test]
fn a_gathered_chunk_read_before_a_spill_and_an_append_is_sound() {
    let schema = [DataType::String];
    let (a, b) = (long_rows(&['A']), long_rows(&['B']));
    let (ca, cb) = (build(&schema, &a), build(&schema, &b));
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let mut s = KeptStore::new(&schema, cfg(8, 1 << 20)).unwrap();
    let aa = append_all(&mut s, &ca, &mut mem, &sp);
    assert_eq!(gather(&s, &aa), a);
    s.spill_page(aa[0].page(), &mut mem, &sp).unwrap();
    let ab = append_all(&mut s, &cb, &mut mem, &sp);
    assert_eq!(gather(&s, &ab), b);
}
