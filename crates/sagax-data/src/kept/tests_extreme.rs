//! Unit tests of the extreme regions of `KeptStore`: a value written over the old one's bytes or
//! appended, every other cell gathering as before, UTF-8 checked, a grown page, and a spill and
//! read back with the page.

use sagax_core::{DataType, Ledger, ScalarValue};

use super::tests::{Spy, append_all, build, cfg, gather, ledger, text};
use super::{KeptStore, RowAddr};

fn schema() -> Vec<DataType> {
    vec![DataType::Int64, DataType::String, DataType::Float64]
}

fn rows(n: i64) -> Vec<Vec<ScalarValue>> {
    (0..n)
        .map(|i| {
            vec![
                ScalarValue::Int64(i * 5),
                ScalarValue::String(text(3 + (i as usize % 40), i as u8)),
                ScalarValue::Float64(i as f64),
            ]
        })
        .collect()
}

fn store(rpp: u16) -> KeptStore {
    KeptStore::with_regions(&schema(), &[16, 16], cfg(rpp, 1 << 30)).unwrap()
}

#[test]
fn a_shorter_value_goes_over_the_old_bytes_and_a_longer_one_is_appended() {
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let c = build(&schema(), &rows(20));
    let mut s = store(8);
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    let a = addrs[3];
    assert_eq!(s.extreme_bytes(a, 3).unwrap(), None);
    s.overwrite_bytes(a, 3, b"a value of thirty bytes, give or", true, &mut mem)
        .unwrap();
    let top = s.page_bytes(a.page()).unwrap().len();
    s.overwrite_bytes(a, 3, b"shorter", true, &mut mem).unwrap();
    assert_eq!(s.extreme_bytes(a, 3).unwrap(), Some(&b"shorter"[..]));
    assert_eq!(
        s.page_bytes(a.page()).unwrap().len(),
        top,
        "a fitting value was appended"
    );
    let long = [b'z'; 90];
    s.overwrite_bytes(a, 3, &long, true, &mut mem).unwrap();
    assert_eq!(s.extreme_bytes(a, 3).unwrap(), Some(&long[..]));
    assert_eq!(s.page_bytes(a.page()).unwrap().len(), top + 90);
    // The empty string is a value.
    s.overwrite_bytes(a, 3, b"", true, &mut mem).unwrap();
    assert_eq!(s.extreme_bytes(a, 3).unwrap(), Some(&b""[..]));
    s.release(&mut mem, &sp).unwrap();
}

#[test]
fn an_overwrite_leaves_every_other_cell_as_it_gathered() {
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let c = build(&schema(), &rows(37));
    let mut s = store(8);
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    let before = gather(&s, &addrs);
    for (i, a) in addrs.iter().enumerate() {
        s.overwrite_bytes(*a, 3, text(1 + i * 3, i as u8).as_bytes(), true, &mut mem)
            .unwrap();
        s.overwrite_bytes(*a, 4, text(200 + i, 7).as_bytes(), true, &mut mem)
            .unwrap();
    }
    assert_eq!(gather(&s, &addrs), before, "an extreme write moved a value");
    for (i, a) in addrs.iter().enumerate() {
        assert_eq!(
            s.extreme_bytes(*a, 3).unwrap(),
            Some(text(1 + i * 3, i as u8).as_bytes())
        );
        assert_eq!(
            s.extreme_bytes(*a, 4).unwrap(),
            Some(text(200 + i, 7).as_bytes())
        );
    }
    s.release(&mut mem, &sp).unwrap();
}

#[test]
fn bytes_that_are_not_utf8_are_refused_for_a_string_and_taken_for_bytes() {
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let c = build(&schema(), &rows(3));
    let mut s = store(8);
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    let bad = [0xff, 0xfe, 0x41];
    assert!(
        s.overwrite_bytes(addrs[0], 3, &bad, true, &mut mem)
            .is_err()
    );
    assert_eq!(
        s.extreme_bytes(addrs[0], 3).unwrap(),
        None,
        "a refused write left a value"
    );
    s.overwrite_bytes(addrs[0], 3, &bad, false, &mut mem)
        .unwrap();
    assert_eq!(s.extreme_bytes(addrs[0], 3).unwrap(), Some(&bad[..]));
    s.release(&mut mem, &sp).unwrap();
}

#[test]
fn a_nested_value_round_trips_through_an_extreme() {
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let c = build(&schema(), &rows(3));
    let mut s = store(8);
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    let v = ScalarValue::List(vec![
        ScalarValue::Int64(4),
        ScalarValue::String("x".repeat(30)),
    ]);
    s.overwrite_value(addrs[1], 3, &v, &mut mem).unwrap();
    assert_eq!(s.extreme_value(addrs[1], 3).unwrap(), Some(v));
    assert_eq!(s.extreme_value(addrs[2], 3).unwrap(), None);
    s.release(&mut mem, &sp).unwrap();
}

#[test]
fn a_value_larger_than_the_page_grows_the_page_and_keeps_the_ledger_balanced() {
    let (l, mut mem) = ledger();
    let sp = Spy::default();
    let c = build(&schema(), &rows(10));
    let mut s = store(16);
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    let before = gather(&s, &addrs);
    let big = vec![b'q'; 300_000];
    s.overwrite_bytes(addrs[2], 3, &big, false, &mut mem)
        .unwrap();
    assert_eq!(s.extreme_bytes(addrs[2], 3).unwrap(), Some(&big[..]));
    assert_eq!(gather(&s, &addrs), before);
    s.release(&mut mem, &sp).unwrap();
    assert_eq!(l.used_bytes(), mem.pool().charged());
}

#[test]
fn an_extreme_survives_a_spill_and_a_read_back_with_its_page() {
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let c = build(&schema(), &rows(5));
    let mut s = store(8);
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    s.overwrite_bytes(addrs[0], 3, &[b'k'; 100], false, &mut mem)
        .unwrap();
    s.overwrite_bytes(addrs[1], 3, b"tiny", false, &mut mem)
        .unwrap();
    s.spill_page(0, &mut mem, &sp).unwrap();
    assert!(s.extreme_bytes(addrs[0], 3).is_err());
    s.read_page(0, &mut mem, &sp).unwrap();
    assert_eq!(
        s.extreme_bytes(addrs[0], 3).unwrap(),
        Some(&[b'k'; 100][..])
    );
    assert_eq!(s.extreme_bytes(addrs[1], 3).unwrap(), Some(&b"tiny"[..]));
    // A value written after the read back still appends.
    s.overwrite_bytes(addrs[1], 3, &[b'm'; 500], false, &mut mem)
        .unwrap();
    assert_eq!(
        s.extreme_bytes(addrs[1], 3).unwrap(),
        Some(&[b'm'; 500][..])
    );
    s.release(&mut mem, &sp).unwrap();
}

#[test]
fn the_calls_refuse_a_value_column_a_region_of_another_width_and_a_missing_row() {
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let c = build(&schema(), &rows(5));
    let mut s = KeptStore::with_regions(&schema(), &[8], cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert!(
        s.overwrite_bytes(addrs[0], 1, b"x", false, &mut mem)
            .is_err()
    );
    assert!(
        s.overwrite_bytes(addrs[0], 3, b"x", false, &mut mem)
            .is_err()
    );
    assert!(s.extreme_bytes(addrs[0], 3).is_err());
    let mut t = store(8);
    let addrs = append_all(&mut t, &c, &mut mem, &sp);
    assert!(
        t.overwrite_bytes(RowAddr::new(0, 60), 3, b"x", false, &mut mem)
            .is_err()
    );
    assert!(
        t.overwrite_bytes(RowAddr::new(9, 0), 3, b"x", false, &mut mem)
            .is_err()
    );
    let _ = addrs;
    s.release(&mut mem, &sp).unwrap();
    t.release(&mut mem, &sp).unwrap();
}
