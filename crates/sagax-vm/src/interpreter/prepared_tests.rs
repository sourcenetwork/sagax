//! `IN` and `LIKE` tables against the reference evaluator's answers.

use sagax_core::{DataType, Dialect, ScalarValue, StandardDialect};
use sagax_data::{ChunkArena, ColumnVector};
use sagax_plan::reference::like_match;

use super::like::PreparedLike;
use super::prepared::{PreparedInList, PreparedParamTables, list_items};

fn s(v: &str) -> ScalarValue {
    ScalarValue::String(v.to_owned())
}

fn b(v: &[u8]) -> ScalarValue {
    ScalarValue::Bytes(v.to_vec())
}

/// The reference evaluator's `InList` rule.
fn reference_in(items: &[ScalarValue], probe: &ScalarValue, d: &dyn Dialect) -> Option<bool> {
    if probe.is_null() {
        return None;
    }
    let mut saw_null = false;
    for item in items {
        if item.is_null() {
            saw_null = true;
        } else if d.equals(probe, item, true) == Some(true) {
            return Some(true);
        }
    }
    if saw_null { None } else { Some(false) }
}

fn check_in(items: Vec<ScalarValue>, probes: &[ScalarValue]) {
    let d = StandardDialect::new();
    let list = ScalarValue::List(items);
    let items = list_items(&list);
    let mut tbl = PreparedInList::default();
    tbl.rebuild(&list, &d).unwrap();
    let mut tables = PreparedParamTables::default();
    let mut col = ColumnVector::with_capacity(DataType::String, probes.len());
    let mut arena = ChunkArena::default();
    for probe in probes {
        let want = reference_in(items, probe, &d);
        assert_eq!(tbl.contains(items, probe, &d), want, "probe {probe:?}");
        assert_eq!(
            tables.in_list_contains(3, &list, probe, &d).unwrap(),
            want,
            "probe {probe:?} through the tables"
        );
        if matches!(probe, ScalarValue::String(_) | ScalarValue::Null) {
            col.push_scalar(probe, &mut arena).unwrap();
            let row = col.len() - 1;
            // SAFETY: `arena` outlives the column reads in this test.
            let got = unsafe { tbl.contains_row(items, &col, row, &d) };
            assert_eq!(got, want, "probe {probe:?} through a column");
        }
    }
    assert_eq!(tables.builds(), 1, "one build per slot");
}

#[test]
fn in_list_duplicates() {
    check_in(
        vec![s("a"), s("a"), s("b"), s("a")],
        &[s("a"), s("b"), s("c"), ScalarValue::Null],
    );
}

#[test]
fn in_list_empty() {
    check_in(vec![], &[s("a"), ScalarValue::Int64(1), ScalarValue::Null]);
}

#[test]
fn in_list_null_items() {
    check_in(
        vec![s("a"), ScalarValue::Null, s("b")],
        &[s("a"), s("b"), s("c"), ScalarValue::Null],
    );
}

#[test]
fn in_list_strings_sharing_a_twelve_byte_prefix() {
    check_in(
        vec![s("abcdefghijkl-1"), s("abcdefghijkl-2"), s("abcdefghijkl")],
        &[
            s("abcdefghijkl-1"),
            s("abcdefghijkl-2"),
            s("abcdefghijkl-3"),
            s("abcdefghijkl"),
            s("abcdefghijk"),
        ],
    );
}

#[test]
fn in_list_bytes_against_string() {
    check_in(
        vec![b(b"ab"), s("cd"), b(b"ef")],
        &[
            s("ab"),
            b(b"ab"),
            s("cd"),
            b(b"cd"),
            s("ef"),
            b(b"ef"),
            b(b""),
        ],
    );
}

#[test]
fn in_list_of_ten_thousand_items() {
    let items: Vec<ScalarValue> = (0..10_000).map(|i| s(&format!("item-{i:05}"))).collect();
    let probes: Vec<ScalarValue> = (0..12_000)
        .step_by(7)
        .map(|i| s(&format!("item-{i:05}")))
        .collect();
    check_in(items, &probes);
}

#[test]
fn in_list_mixed_scalars() {
    check_in(
        vec![
            ScalarValue::Int64(7),
            ScalarValue::Float64(2.5),
            ScalarValue::Bool(true),
            s("x"),
        ],
        &[
            ScalarValue::Int64(7),
            ScalarValue::Float64(7.0),
            ScalarValue::Float64(2.5),
            ScalarValue::Int64(2),
            ScalarValue::Bool(true),
            ScalarValue::Bool(false),
            s("x"),
        ],
    );
}

#[test]
fn in_list_null_parameter_and_non_list_parameter() {
    let d = StandardDialect::new();
    let mut tables = PreparedParamTables::default();
    let null = ScalarValue::Null;
    assert_eq!(
        tables.in_list_contains(0, &null, &s("a"), &d).unwrap(),
        None
    );
    assert!(
        tables
            .in_list_contains(1, &ScalarValue::Int64(1), &s("a"), &d)
            .is_err()
    );
}

#[test]
fn in_list_rebuilds_when_the_storage_changes() {
    let d = StandardDialect::new();
    let mut tables = PreparedParamTables::default();
    let first = ScalarValue::List(vec![s("a")]);
    let second = ScalarValue::List(vec![s("b"), s("c")]);
    assert_eq!(
        tables.in_list_contains(0, &first, &s("a"), &d).unwrap(),
        Some(true)
    );
    assert_eq!(
        tables.in_list_contains(0, &second, &s("a"), &d).unwrap(),
        Some(false)
    );
    assert_eq!(tables.builds(), 2);
    tables.clear();
    assert_eq!(tables.builds(), 0);
}

const PATTERNS: &[&str] = &[
    "abc", "abc%", "%abc", "%abc%", "a%c", "a_c", "%", "%%", "%%%", "", "_", "%_%", "a\\%c",
    "a\\_c", "\\%", "ab%cd%ef", "%a%b%", "ÄB%", "%é_", "日_語", "%語", "i̇%", "_bc",
];
const HAYSTACKS: &[&str] = &[
    "",
    "abc",
    "xabcx",
    "ABC",
    "abcd",
    "a%c",
    "a_c",
    "a\\%c",
    "a\\bc",
    "äbc",
    "ÄBC",
    "日本語",
    "é",
    "éa",
    "éaa",
    "İ",
    "i̇",
    "abXcdYef",
    "aXbYc",
    "%",
];

#[test]
fn like_every_pattern_form_matches_the_reference() {
    let mut tables = PreparedParamTables::default();
    for (slot, pattern) in PATTERNS.iter().enumerate() {
        for ci in [false, true] {
            for hay in HAYSTACKS {
                let want = like_match(hay, pattern, ci);
                assert_eq!(
                    tables.like_matches(slot as u16, pattern, ci, hay),
                    want,
                    "{hay:?} {} {pattern:?}",
                    if ci { "ILIKE" } else { "LIKE" }
                );
                let mut chars = Vec::new();
                let like = PreparedLike::compile(pattern, ci, &mut chars);
                assert_eq!(
                    like.matches(pattern, &chars, &mut Vec::new(), hay),
                    want,
                    "{like:?} {hay:?} {pattern:?}"
                );
            }
        }
    }
    assert_eq!(tables.builds(), 2 * PATTERNS.len() as u64);
}
