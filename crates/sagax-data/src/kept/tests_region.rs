//! Unit tests of the state regions of `KeptStore`: zero on arrival, in-place writes that leave
//! every other cell as it gathered, and the guards on what a region call may reach.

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
                ScalarValue::Int64(i * 11),
                ScalarValue::String(text(5 + (i as usize % 30), i as u8)),
                if i % 4 == 3 {
                    ScalarValue::Null
                } else {
                    ScalarValue::Float64(i as f64 / 4.0)
                },
            ]
        })
        .collect()
}

fn word(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[test]
fn a_region_is_zero_on_arrival_and_a_write_in_place_changes_only_its_slot() {
    let (l, mut mem) = ledger();
    let sp = Spy::default();
    let data = rows(37);
    let c = build(&schema(), &data);
    let mut s = KeptStore::with_regions(&schema(), &[8, 24], cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert_eq!(s.width(), 3);
    assert_eq!(s.region_width(3).unwrap(), 8);
    assert_eq!(s.region_width(4).unwrap(), 24);
    for p in 0..s.page_count() {
        assert!(s.region(p, 3).unwrap().iter().all(|&b| b == 0));
        assert!(s.region(p, 4).unwrap().iter().all(|&b| b == 0));
    }
    let before = gather(&s, &addrs);
    // Write a distinct word to every slot of region 3 and to one slot of region 4.
    for (i, a) in addrs.iter().enumerate() {
        s.region_slot_mut(*a, 3)
            .unwrap()
            .copy_from_slice(&(i as u64 + 1).to_le_bytes());
    }
    let hit = addrs[17];
    s.region_slot_mut(hit, 4).unwrap()[8..16].copy_from_slice(&99u64.to_le_bytes());
    assert_eq!(gather(&s, &addrs), before, "a region write moved a value");
    for (i, a) in addrs.iter().enumerate() {
        let r = s.region(a.page(), 3).unwrap();
        assert_eq!(word(r, a.slot() * 8), i as u64 + 1);
        let r4 = s.region(a.page(), 4).unwrap();
        let w = word(r4, a.slot() * 24 + 8);
        assert_eq!(w, if *a == hit { 99 } else { 0 });
        assert_eq!(word(r4, a.slot() * 24), 0);
        assert_eq!(word(r4, a.slot() * 24 + 16), 0);
    }
    s.release(&mut mem, &sp).unwrap();
    assert_eq!(l.used_bytes(), mem.pool().charged());
}

#[test]
fn region_calls_refuse_a_value_column_a_missing_page_and_a_released_page() {
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let c = build(&schema(), &rows(5));
    let mut s = KeptStore::with_regions(&schema(), &[8], cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    assert!(s.region(0, 0).is_err());
    assert!(s.region_mut(0, 1).is_err());
    assert!(s.region_width(2).is_err());
    assert!(s.region_mut(9, 3).is_err());
    assert!(s.region_slot_mut(RowAddr::new(0, 40), 3).is_err());
    assert!(s.cell(addrs[0], 3).is_err());
    let mut out = crate::vector::DataChunk::empty();
    // SAFETY: the gather fails on the region column and `out` is not read afterwards.
    assert!(unsafe { s.gather(&addrs, &[3], &mut out) }.is_err());
    s.release_page(0, &mut mem).unwrap();
    s.fence(&mut mem, &sp).unwrap();
    assert!(s.region_mut(0, 3).is_err());
    s.release(&mut mem, &sp).unwrap();
}

#[test]
fn a_region_survives_a_spill_and_a_read_back_with_its_page() {
    let (_l, mut mem) = ledger();
    let sp = Spy::default();
    let c = build(&schema(), &rows(5));
    let mut s = KeptStore::with_regions(&schema(), &[8], cfg(8, 1 << 30)).unwrap();
    let addrs = append_all(&mut s, &c, &mut mem, &sp);
    for (i, a) in addrs.iter().enumerate() {
        s.region_slot_mut(*a, 3)
            .unwrap()
            .copy_from_slice(&(i as u64 + 7).to_le_bytes());
    }
    s.spill_page(0, &mut mem, &sp).unwrap();
    assert!(s.region(0, 3).is_err());
    s.read_page(0, &mut mem, &sp).unwrap();
    for (i, a) in addrs.iter().enumerate() {
        assert_eq!(word(s.region(0, 3).unwrap(), a.slot() * 8), i as u64 + 7);
    }
    s.release(&mut mem, &sp).unwrap();
}
