// Expected behaviour: docs/plans/perf/2-kept-rows-and-output.md section C. A bounded sort key
// (marker plus at most W body bytes per column, ending after the first cut column) with
// ties settled by the per-column compare orders every pair of rows exactly as the
// reference's per-column compare does; the default encoding is prefix-free.

use core::cmp::Ordering;

use ephyra::{Config, Source};
use sagax::{
    JsonValue, KeyWriter, NullOrder, ParamValue, ScalarValue, SortDir, StandardDialect,
    default_encode_sort_key, sort_cmp_column,
};
use sagax_pbt::check_source;

const NO_CUT: usize = usize::MAX;

#[derive(Clone, Copy, Debug)]
enum Kind {
    Bool,
    Int64,
    Float64,
    Numeric,
    Timestamp,
    String,
    Bytes,
    Json,
    List,
    FixedVector,
}

const KINDS: [Kind; 10] = [
    Kind::Bool,
    Kind::Int64,
    Kind::Float64,
    Kind::Numeric,
    Kind::Timestamp,
    Kind::String,
    Kind::Bytes,
    Kind::Json,
    Kind::List,
    Kind::FixedVector,
];

fn gen_bytes(g: &mut Source) -> Vec<u8> {
    const ALPHA: [u8; 5] = [0x00, 0x01, 0x7F, 0xFF, b'a'];
    let shared = g.bool_with(0.5);
    let mut out = if shared { vec![b'p'; 40] } else { Vec::new() };
    let len = if g.bool_with(0.2) {
        0
    } else {
        g.int(1usize..=60)
    };
    out.extend((0..len).map(|_| *g.pick(&ALPHA)));
    out
}

fn gen_string(g: &mut Source) -> String {
    gen_bytes(g)
        .into_iter()
        .map(|b| if b >= 0x80 { 'z' } else { b as char })
        .collect()
}

fn gen_json(g: &mut Source, depth: usize) -> JsonValue {
    match g.index(if depth == 0 { 5 } else { 7 }) {
        0 => JsonValue::Null,
        1 => JsonValue::Bool(g.bool()),
        2 => JsonValue::Int(*g.pick(&[i64::MIN, -1, 0, 1, i64::MAX])),
        3 => JsonValue::Float(*g.pick(&[-0.5, 0.0, 0.5, 1e30])),
        4 => JsonValue::String(gen_string(g)),
        5 => JsonValue::Array((0..g.index(6)).map(|_| gen_json(g, depth - 1)).collect()),
        _ => JsonValue::Object(
            (0..g.index(4))
                .map(|_| (gen_string(g), gen_json(g, depth - 1)))
                .collect(),
        ),
    }
}

/// An Int64 or a Float64 drawn from values that are equal across the two types or sit at
/// the edge of f64 precision, so a column of these mixes both kinds.
fn gen_numeric(g: &mut Source) -> ScalarValue {
    const TWO53: i64 = 1 << 53;
    if g.bool() {
        ScalarValue::Int64(*g.pick(&[
            i64::MIN,
            -1,
            0,
            1,
            2,
            TWO53,
            TWO53 + 1,
            i64::MAX - 1,
            i64::MAX,
        ]))
    } else {
        ScalarValue::Float64(*g.pick(&[
            f64::NEG_INFINITY,
            -9_223_372_036_854_775_808.0,
            -1.0,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.0,
            2.0,
            TWO53 as f64,
            (TWO53 + 2) as f64,
            9_223_372_036_854_775_808.0,
            1e30,
            f64::INFINITY,
            f64::NAN,
        ]))
    }
}

fn gen_value(g: &mut Source, kind: Kind) -> ScalarValue {
    if g.bool_with(0.15) {
        return ScalarValue::Null;
    }
    match kind {
        Kind::Bool => ScalarValue::Bool(g.bool()),
        Kind::Int64 => ScalarValue::Int64(*g.pick(&[i64::MIN, -100, -1, 0, 1, 42, i64::MAX])),
        Kind::Float64 => ScalarValue::Float64(if g.bool_with(0.3) {
            g.f64_bits()
        } else {
            *g.pick(&[-1e30, -0.5, -0.0, 0.0, 0.25, 0.5, 3.0, 1e30])
        }),
        Kind::Numeric => gen_numeric(g),
        Kind::Timestamp => ScalarValue::Timestamp(*g.pick(&[i64::MIN, -1, 0, 1, i64::MAX])),
        Kind::String => ScalarValue::String(gen_string(g)),
        Kind::Bytes => ScalarValue::Bytes(gen_bytes(g)),
        Kind::Json => ScalarValue::Json(gen_json(g, 2)),
        Kind::List => ScalarValue::List(
            (0..g.index(8))
                .map(|_| match g.index(4) {
                    0 => ScalarValue::Null,
                    1 => ScalarValue::Int64(*g.pick(&[-1, 0, 1])),
                    2 => gen_numeric(g),
                    _ => ScalarValue::String(gen_string(g)),
                })
                .collect(),
        ),
        Kind::FixedVector => ScalarValue::FixedVector(
            (0..g.int(0usize..=20))
                .map(|_| *g.pick(&[-1.0f32, -0.0, 0.0, 0.5, 2.0]))
                .collect(),
        ),
    }
}

fn gen_dir(g: &mut Source) -> (SortDir, NullOrder) {
    (
        if g.bool() {
            SortDir::Asc
        } else {
            SortDir::Desc
        },
        if g.bool() {
            NullOrder::NullsFirst
        } else {
            NullOrder::NullsLast
        },
    )
}

struct Key {
    bytes: Vec<u8>,
    cut: usize,
}

/// One key per row: a segment per column up to and including the first cut one.
fn build_key(row: &[ScalarValue], specs: &[(SortDir, NullOrder)], width: usize) -> Key {
    let mut buf = vec![0u8; row.len() * (1 + width)];
    let mut w = KeyWriter::new(&mut buf);
    let mut cut = NO_CUT;
    for (c, (v, &(dir, nulls))) in row.iter().zip(specs).enumerate() {
        w.begin_segment(width);
        default_encode_sort_key(v.as_param(), dir, nulls, &mut w);
        if w.cut() {
            cut = c;
            break;
        }
    }
    Key {
        bytes: w.written().to_vec(),
        cut,
    }
}

fn ref_cmp(
    d: &StandardDialect,
    specs: &[(SortDir, NullOrder)],
    a: &[ScalarValue],
    b: &[ScalarValue],
) -> Ordering {
    for (c, &(dir, nulls)) in specs.iter().enumerate() {
        let o = sort_cmp_column(d, dir, nulls, a[c].as_param(), b[c].as_param());
        if o != Ordering::Equal {
            return o;
        }
    }
    Ordering::Equal
}

fn key_cmp(
    d: &StandardDialect,
    specs: &[(SortDir, NullOrder)],
    (ka, a): (&Key, &[ScalarValue]),
    (kb, b): (&Key, &[ScalarValue]),
) -> (Ordering, bool) {
    let o = ka.bytes.cmp(&kb.bytes);
    if o != Ordering::Equal {
        return (o, true);
    }
    let o = ka.cut.cmp(&kb.cut);
    if o != Ordering::Equal {
        return (o, false);
    }
    let from = if ka.cut == NO_CUT {
        specs.len()
    } else {
        ka.cut
    };
    for (c, &(dir, nulls)) in specs.iter().enumerate().skip(from) {
        let o = sort_cmp_column(d, dir, nulls, a[c].as_param(), b[c].as_param());
        if o != Ordering::Equal {
            return (o, false);
        }
    }
    (Ordering::Equal, false)
}

#[test]
fn prop_bounded_key_with_tie_settling_equals_reference_order() {
    let d = StandardDialect::new();
    check_source(&Config::default().tests(400), |g: &mut Source| {
        let ncols = g.int(1usize..=3);
        let kinds: Vec<Kind> = (0..ncols).map(|_| *g.pick(&KINDS)).collect();
        let specs: Vec<_> = (0..ncols).map(|_| gen_dir(g)).collect();
        let width = g.int(1usize..=40);
        let rows: Vec<Vec<ScalarValue>> = (0..2)
            .map(|_| kinds.iter().map(|&k| gen_value(g, k)).collect())
            .collect();
        // Make ties likely: sometimes the second row repeats the first on a prefix of columns.
        let mut b = rows[1].clone();
        let same = g.index(ncols + 1);
        b[..same].clone_from_slice(&rows[0][..same]);
        let a = &rows[0];
        let (ka, kb) = (build_key(a, &specs, width), build_key(&b, &specs, width));
        let want = ref_cmp(&d, &specs, a, &b);
        let (got, by_bytes) = key_cmp(&d, &specs, (&ka, a), (&kb, &b));
        if got != want {
            return Err(format!(
                "W={width} {specs:?} {a:?} vs {b:?}: key order {got:?}, reference {want:?}"
            ));
        }
        let bytes = ka.bytes.cmp(&kb.bytes);
        if by_bytes && bytes != want {
            return Err(format!(
                "a cut key ordered rows against the reference: {a:?} vs {b:?}"
            ));
        }
        Ok(())
    })
    .assert_passed();
}

#[test]
fn prop_full_width_key_order_equals_column_order_and_is_prefix_free() {
    let d = StandardDialect::new();
    check_source(&Config::default().tests(400), |g: &mut Source| {
        let kind = *g.pick(&KINDS);
        let (dir, nulls) = gen_dir(g);
        let (a, b) = (gen_value(g, kind), gen_value(g, kind));
        let specs = [(dir, nulls)];
        let width = 1 << 14;
        let (ka, kb) = (
            build_key(std::slice::from_ref(&a), &specs, width),
            build_key(std::slice::from_ref(&b), &specs, width),
        );
        if ka.cut != NO_CUT || kb.cut != NO_CUT {
            return Err("test value exceeds the full width".into());
        }
        let want = sort_cmp_column(&d, dir, nulls, a.as_param(), b.as_param());
        if ka.bytes.cmp(&kb.bytes) != want {
            return Err(format!(
                "{a:?} vs {b:?} ({dir:?}, {nulls:?}): byte order differs"
            ));
        }
        let strict_prefix = |x: &[u8], y: &[u8]| x.len() < y.len() && y.starts_with(x);
        if strict_prefix(&ka.bytes, &kb.bytes) || strict_prefix(&kb.bytes, &ka.bytes) {
            return Err(format!(
                "{a:?} and {b:?}: one encoding is a prefix of the other"
            ));
        }
        Ok(())
    })
    .assert_passed();
}

/// Order of two numbers by exact integer arithmetic, written without `cmp_i64_f64`: an
/// integer part in i128 first, then the sign of the fraction. NaN sorts last, -0.0 equals 0.
fn numeric_oracle(a: &ScalarValue, b: &ScalarValue) -> Ordering {
    // (class, integer part, fraction sign): -1 below all, 1 above all (infinities, NaN last).
    fn key(v: &ScalarValue) -> (i8, i128, i8) {
        match v {
            ScalarValue::Int64(i) => (0, i128::from(*i), 0),
            ScalarValue::Float64(f) if f.is_nan() => (2, 0, 0),
            ScalarValue::Float64(f) if *f == f64::INFINITY => (1, 0, 0),
            ScalarValue::Float64(f) if *f == f64::NEG_INFINITY => (-1, 0, 0),
            ScalarValue::Float64(f) => {
                let fl = f.floor();
                (0, fl as i128, i8::from(*f > fl))
            }
            other => panic!("not a number: {other:?}"),
        }
    }
    key(a).cmp(&key(b))
}

#[test]
fn prop_numeric_total_cmp_matches_the_exact_oracle() {
    check_source(&Config::default().tests(400), |g: &mut Source| {
        let (a, b) = (gen_numeric(g), gen_numeric(g));
        let want = numeric_oracle(&a, &b);
        let (pa, pb): (ParamValue<'_>, ParamValue<'_>) = (a.as_param(), b.as_param());
        if pa.total_cmp(&pb) != want || a.total_cmp(&b) != want {
            return Err(format!("{a:?} vs {b:?}: want {want:?}"));
        }
        Ok(())
    })
    .assert_passed();
}
