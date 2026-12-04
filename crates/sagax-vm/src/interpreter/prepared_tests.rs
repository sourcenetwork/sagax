//! `IN` and `LIKE` tables against the reference evaluator's answers.

use sagax_core::{
    DataType, Dialect, Digest32, FuncId, FuncMeta, ParamValue, Result, ScalarValue, StandardDialect,
};
use sagax_data::vector::ColumnData;
use sagax_data::{ChunkArena, ColumnVector, StringView};
use sagax_plan::reference::like_match;
use sagax_simd::text::InTable;

use super::like::PreparedLike;
use super::prepared::{PreparedInList, PreparedParamTables, list_items};

/// The borrowed argument that holds the same value as `v` (a list borrows its items).
fn pv(v: &ScalarValue) -> ParamValue<'_> {
    match v {
        ScalarValue::List(items) => ParamValue::List(items),
        ScalarValue::Int64(i) => ParamValue::Int64(*i),
        _ => ParamValue::Null,
    }
}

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

/// `StandardDialect` under another digest: it declares the engine's order, so `IN` takes the hashed path all the same.
struct OtherDialect(StandardDialect);

impl Dialect for OtherDialect {
    fn digest(&self) -> Digest32 {
        Digest32([7; 32])
    }
    fn function_meta(&self, id: FuncId) -> Option<&FuncMeta> {
        self.0.function_meta(id)
    }
    fn eval_scalar(&self, id: FuncId, args: &[ScalarValue]) -> Result<ScalarValue> {
        self.0.eval_scalar(id, args)
    }
    fn equals(&self, a: &ScalarValue, b: &ScalarValue, coerce: bool) -> Option<bool> {
        self.0.equals(a, b, coerce)
    }
}

fn check_in(items: Vec<ScalarValue>, probes: &[ScalarValue]) {
    check_in_with(&StandardDialect::new(), items, probes);
}

fn check_in_with(d: &dyn Dialect, items: Vec<ScalarValue>, probes: &[ScalarValue]) {
    let list = ScalarValue::List(items);
    let items = list_items(&pv(&list));
    let mut tbl = PreparedInList::default();
    tbl.rebuild(&pv(&list), d).unwrap();
    let mut tables = PreparedParamTables::default();
    let mut str_col = ColumnVector::with_capacity(DataType::String, probes.len());
    let mut bytes_col = ColumnVector::with_capacity(DataType::Bytes, probes.len());
    let mut arena = ChunkArena::default();
    let mut pooled = ScalarValue::Null;
    for probe in probes {
        let want = reference_in(items, probe, d);
        assert_eq!(tbl.contains(items, probe, d), want, "probe {probe:?}");
        assert_eq!(
            tables.in_list_contains(3, &pv(&list), probe, d).unwrap(),
            want,
            "probe {probe:?} through the tables"
        );
        let col = match probe {
            ScalarValue::String(_) => &mut str_col,
            ScalarValue::Bytes(_) => &mut bytes_col,
            ScalarValue::Null => &mut str_col,
            _ => continue,
        };
        col.push_scalar(probe, &mut arena).unwrap();
        let row = col.len() - 1;
        // SAFETY: `arena` outlives the column reads in this test.
        let got = unsafe { tbl.contains_row(items, col, row, &mut pooled, d) };
        assert_eq!(got, want, "probe {probe:?} through a column");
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
fn in_list_bytes_column_probes() {
    let items = vec![
        b(b"ab"),
        s("cd"),
        ScalarValue::Null,
        b(b""),
        b(&[0xff, 0x00]),
    ];
    let probes = [
        b(b"ab"),
        b(b"cd"),
        b(b""),
        b(&[0xff, 0x00]),
        b(b"zz"),
        ScalarValue::Null,
    ];
    check_in(items.clone(), &probes);
    check_in_with(&OtherDialect(StandardDialect::new()), items, &probes);
}

#[test]
fn in_list_through_a_non_standard_dialect() {
    let d = OtherDialect(StandardDialect::new());
    check_in_with(
        &d,
        vec![
            s("a"),
            s("a"),
            ScalarValue::Null,
            s("long-enough-to-not-inline-1"),
        ],
        &[
            s("a"),
            s("b"),
            s("long-enough-to-not-inline-1"),
            s("long-enough-to-not-inline-2"),
            ScalarValue::Null,
        ],
    );
    check_in_with(&d, vec![], &[s("a"), ScalarValue::Null]);
    check_in_with(
        &d,
        vec![ScalarValue::Int64(1), ScalarValue::Float64(2.5), s("x")],
        &[
            ScalarValue::Int64(1),
            ScalarValue::Float64(1.0),
            ScalarValue::Float64(2.5),
            s("x"),
            s("y"),
        ],
    );
}

#[test]
fn string_table_resists_keys_crafted_against_the_default_secrets() {
    use rapidhash::v3::rapidhash_v3;
    const N: usize = 2000;
    const SLOTS: usize = 4096;
    // Keys whose unseeded hash lands in the first sixteenth of the table.
    let keys: Vec<String> = (0u64..)
        .map(|i| format!("crafted-{i}"))
        .filter(|k| rapidhash_v3(k.as_bytes()) as usize & (SLOTS - 1) < SLOTS / 16)
        .take(N)
        .collect();
    let mut table = InTable::default();
    table.reset(N);
    // SAFETY: `keys` outlives every use of the table in this test.
    for k in &keys {
        unsafe { table.insert_view(StringView::from_borrowed(k.as_bytes())) };
    }
    assert!(
        table.longest_run() < 100,
        "crafted keys cluster: run of {}",
        table.longest_run()
    );
    // SAFETY: as above, and the probe views borrow `keys` and a literal.
    unsafe {
        assert!(
            keys.iter()
                .all(|k| table.contains_view(&StringView::from_borrowed(k.as_bytes())))
        );
        assert!(!table.contains_view(&StringView::from_borrowed(b"absent")));
    }
}

/// Strings are equal ignoring ASCII case, and it says so: the engine's order is not its order.
struct CaseFold(StandardDialect);

impl Dialect for CaseFold {
    fn digest(&self) -> Digest32 {
        Digest32([9; 32])
    }
    fn function_meta(&self, id: FuncId) -> Option<&FuncMeta> {
        self.0.function_meta(id)
    }
    fn eval_scalar(&self, id: FuncId, args: &[ScalarValue]) -> Result<ScalarValue> {
        self.0.eval_scalar(id, args)
    }
    fn engine_order(&self, ty: &DataType) -> bool {
        *ty != DataType::String && self.0.engine_order(ty)
    }
    fn equals(&self, a: &ScalarValue, b: &ScalarValue, coerce: bool) -> Option<bool> {
        match (a, b) {
            (ScalarValue::String(x), ScalarValue::String(y)) => Some(x.eq_ignore_ascii_case(y)),
            _ => self.0.equals(a, b, coerce),
        }
    }
}

#[test]
fn a_type_the_dialect_orders_differently_takes_the_dialect_equality_and_no_table() {
    let items = vec![s("a"), s("B")];
    let list = ScalarValue::List(items.clone());
    let d = CaseFold(StandardDialect::new());
    let mut tbl = PreparedInList::default();
    tbl.rebuild(&pv(&list), &d).unwrap();
    // Strings go through the dialect, so the vector probe may not answer for them.
    assert!(tbl.probe_table(&ColumnData::String(Vec::new())).is_none());
    for (p, want) in [("A", true), ("b", true), ("c", false)] {
        assert_eq!(tbl.contains(list_items(&pv(&list)), &s(p), &d), Some(want));
    }
    // Other types still use their tables under the same dialect.
    let ints = ScalarValue::List(vec![ScalarValue::Int64(1)]);
    tbl.rebuild(&pv(&ints), &d).unwrap();
    assert!(
        tbl.probe_table(&ColumnData::Int64(Default::default()))
            .is_some()
    );
    assert_eq!(
        tbl.contains(list_items(&pv(&ints)), &ScalarValue::Int64(1), &d),
        Some(true)
    );
}

#[test]
fn in_list_does_not_keep_the_capacity_of_a_larger_earlier_list() {
    let d = StandardDialect::new();
    let big = ScalarValue::List((0..100_000).map(ScalarValue::Int64).collect());
    let small = ScalarValue::List(vec![
        ScalarValue::Int64(1),
        ScalarValue::Int64(2),
        ScalarValue::Int64(3),
    ]);
    let mut tbl = PreparedInList::default();
    tbl.rebuild(&pv(&big), &d).unwrap();
    assert!(tbl.set_capacity() >= 100_000);
    tbl.rebuild(&pv(&small), &d).unwrap();
    assert!(
        tbl.set_capacity() <= 3 * 4 + 64 + 64,
        "capacity {}",
        tbl.set_capacity()
    );
    let items = list_items(&pv(&small));
    for probe in [
        ScalarValue::Int64(2),
        ScalarValue::Int64(4),
        ScalarValue::Float64(2.0),
        ScalarValue::Float64(2.5),
        ScalarValue::Null,
    ] {
        assert_eq!(
            tbl.contains(items, &probe, &d),
            reference_in(items, &probe, &d)
        );
    }
    // A same-size rebuild keeps its allocation.
    let cap = tbl.set_capacity();
    tbl.rebuild(&pv(&small), &d).unwrap();
    assert_eq!(tbl.set_capacity(), cap);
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
        tables.in_list_contains(0, &pv(&null), &s("a"), &d).unwrap(),
        None
    );
    assert!(
        tables
            .in_list_contains(1, &ParamValue::Int64(1), &s("a"), &d)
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
        tables
            .in_list_contains(0, &pv(&first), &s("a"), &d)
            .unwrap(),
        Some(true)
    );
    assert_eq!(
        tables
            .in_list_contains(0, &pv(&second), &s("a"), &d)
            .unwrap(),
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
    "%x",
    "%xabc",
    "abc%d",
    "%%%",
    "a%xc",
    "_",
    "a_",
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
                let like = PreparedLike::compile(pattern, ci);
                assert_eq!(
                    like.matches(pattern, hay),
                    want,
                    "{like:?} {hay:?} {pattern:?}"
                );
            }
        }
    }
    assert_eq!(tables.builds(), 2 * PATTERNS.len() as u64);
}
