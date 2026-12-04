// Expected behaviour: master plan 2.12 & 6.1 (plain byte ordering of SortKeyEncoder
// matches Dialect::compare for every type, direction, and null rule).

use core::cmp::Ordering;

use ephyra::{Config, Source};
use sagax::{
    Dialect, KeyRanker, NullOrder, ScalarValue, SortDir, SortKeyEncoder, StandardDialect,
    f64_order_word, i64_order_word,
};
use sagax_pbt::check_source;

fn gen_comparable_pair(g: &mut Source) -> (ScalarValue, ScalarValue) {
    match g.index(5) {
        0 => {
            let a = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::Bool(g.bool())
            };
            let b = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::Bool(g.bool())
            };
            (a, b)
        }
        1 => {
            let vals = [i64::MIN, -100, -1, 0, 1, 42, i64::MAX];
            let a = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(*g.pick(&vals))
            };
            let b = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::Int64(*g.pick(&vals))
            };
            (a, b)
        }
        2 => {
            let vals = [-1e10, -0.5, 0.0, 0.5, 1e10];
            let a = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::Float64(*g.pick(&vals))
            };
            let b = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::Float64(*g.pick(&vals))
            };
            (a, b)
        }
        3 => {
            let vals = ["", "\x00", "a", "ab", "abc", "b", "z\x00a"];
            let a = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::String((*g.pick(&vals)).to_owned())
            };
            let b = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::String((*g.pick(&vals)).to_owned())
            };
            (a, b)
        }
        _ => {
            let vals = [b"".as_slice(), b"\x00", b"\x00\x00", b"\x01", b"\xff"];
            let a = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::Bytes((*g.pick(&vals)).to_vec())
            };
            let b = if g.bool_with(0.15) {
                ScalarValue::Null
            } else {
                ScalarValue::Bytes((*g.pick(&vals)).to_vec())
            };
            (a, b)
        }
    }
}

#[test]
fn prop_sort_keys_match_dialect_total_order() {
    let dialect = StandardDialect::new();

    check_source(&Config::default().tests(200), |g: &mut Source| {
        let (a, b) = gen_comparable_pair(g);
        let dir = if g.bool() { SortDir::Asc } else { SortDir::Desc };
        let nulls = if g.bool() {
            NullOrder::NullsFirst
        } else {
            NullOrder::NullsLast
        };

        let mut ka = Vec::new();
        let mut kb = Vec::new();
        SortKeyEncoder::encode_one(&a, dir, nulls, &mut ka);
        SortKeyEncoder::encode_one(&b, dir, nulls, &mut kb);
        let byte_ord = ka.cmp(&kb);

        let expected = match (a.is_null(), b.is_null()) {
            (true, true) => Ordering::Equal,
            (true, false) => match nulls {
                NullOrder::NullsFirst => Ordering::Less,
                NullOrder::NullsLast => Ordering::Greater,
            },
            (false, true) => match nulls {
                NullOrder::NullsFirst => Ordering::Greater,
                NullOrder::NullsLast => Ordering::Less,
            },
            (false, false) => {
                let c = dialect.compare(a.as_param(), b.as_param());
                if dir == SortDir::Asc { c } else { c.reverse() }
            }
        };

        if byte_ord != expected {
            return Err(format!(
                "sort key order mismatch for {a:?} vs {b:?} ({dir:?}, {nulls:?}): {byte_ord:?} vs {expected:?}"
            ));
        }
        Ok(())
    })
    .assert_passed();
}

/// A fixed-width key's rank orders and equates exactly as its encoded bytes do.
#[test]
fn prop_key_rank_matches_key_bytes() {
    check_source(&Config::default().tests(2000), |g: &mut Source| {
        let kind = g.index(3);
        let dir = if g.bool() {
            SortDir::Asc
        } else {
            SortDir::Desc
        };
        let nulls = if g.bool() {
            NullOrder::NullsFirst
        } else {
            NullOrder::NullsLast
        };
        let ranker = KeyRanker::new(dir, nulls);
        let draw = |g: &mut Source| -> (ScalarValue, u128) {
            if g.bool_with(0.1) {
                return (ScalarValue::Null, ranker.null());
            }
            let bits = g.int::<u64>(..);
            match kind {
                0 => (
                    ScalarValue::Int64(bits as i64),
                    ranker.of_word(i64_order_word(bits as i64)),
                ),
                1 => (
                    ScalarValue::Timestamp(bits as i64),
                    ranker.of_word(i64_order_word(bits as i64)),
                ),
                _ => {
                    let f = f64::from_bits(bits);
                    (ScalarValue::Float64(f), ranker.of_word(f64_order_word(f)))
                }
            }
        };
        let (a, ra) = draw(g);
        let (b, rb) = draw(g);
        let (mut ka, mut kb) = (Vec::new(), Vec::new());
        SortKeyEncoder::encode_one(&a, dir, nulls, &mut ka);
        SortKeyEncoder::encode_one(&b, dir, nulls, &mut kb);
        if ra.cmp(&rb) != ka.cmp(&kb) {
            return Err(format!(
                "rank order mismatch for {a:?} vs {b:?} ({dir:?}, {nulls:?}): {:?} vs {:?}",
                ra.cmp(&rb),
                ka.cmp(&kb)
            ));
        }
        Ok(())
    })
    .assert_passed();
}
