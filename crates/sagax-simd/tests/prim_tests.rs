//! The selection-aware primitives against their element functions: every selection form (flat,
//! indices, bits), every validity offset on exact-length buffers, column and argument operands,
//! every output form, on every tier this machine has.

use sagax_core::SimdTier;
use sagax_core::types::canon_f64_cmp;
use sagax_core::vector::{BitsRef, CmpOut, NumIn, OverflowOp, PrimError, PrimErrorKind, Sel, SelOut};
use sagax_simd::{ArithKind, ArithOut, CmpKind, SimdTable, error_message, into_error, scalar};

const OPS: [CmpKind; 6] = [
    CmpKind::Eq,
    CmpKind::Ne,
    CmpKind::Lt,
    CmpKind::Le,
    CmpKind::Gt,
    CmpKind::Ge,
];
const ARITH: [ArithKind; 6] = [
    ArithKind::Add,
    ArithKind::Sub,
    ArithKind::Mul,
    ArithKind::Div,
    ArithKind::Rem,
    ArithKind::Neg,
];
const LENS: [usize; 11] = [0, 1, 2, 63, 64, 65, 127, 129, 1023, 1024, 1025];

fn tables() -> Vec<SimdTable> {
    [
        SimdTier::Scalar,
        SimdTier::Sse2,
        SimdTier::Avx2,
        SimdTier::Avx512,
        SimdTier::Neon,
        SimdTier::Simd128,
    ]
    .into_iter()
    .filter_map(SimdTable::for_tier)
    .collect()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// Validity flags and the exact-length byte buffer that holds them at `off` bits in. The bits
/// below the offset are ones, so a read that ignores the offset sees the wrong rows.
struct Valid {
    flags: Vec<bool>,
    bytes: Vec<u8>,
    off: u32,
}

impl Valid {
    fn all(n: usize) -> Self {
        Self {
            flags: vec![true; n],
            bytes: Vec::new(),
            off: 0,
        }
    }

    fn random(rng: &mut Rng, n: usize, off: u32, null_percent: u64) -> Self {
        let flags: Vec<bool> = (0..n).map(|_| rng.below(100) >= null_percent).collect();
        let mut bytes = vec![0u8; (off as usize + n).div_ceil(8)];
        for i in 0..off as usize {
            bytes[i / 8] |= 1 << (i % 8);
        }
        for (r, &f) in flags.iter().enumerate() {
            if f {
                let p = off as usize + r;
                bytes[p / 8] |= 1 << (p % 8);
            }
        }
        Self { flags, bytes, off }
    }

    fn bits(&self) -> BitsRef {
        if self.bytes.is_empty() {
            BitsRef::all_ones(self.flags.len() as u32)
        } else {
            BitsRef::from_bytes(&self.bytes, self.off, self.flags.len() as u32)
                .expect("exact-length window")
        }
    }
}

/// A selection over `n` rows in every form it can take.
struct SelCase {
    rows: Vec<u16>,
    words: Vec<u64>,
    n: usize,
}

impl SelCase {
    fn new(rows: Vec<u16>, n: usize) -> Self {
        let mut words = vec![0u64; n.div_ceil(64)];
        for &r in &rows {
            words[r as usize / 64] |= 1 << (r % 64);
        }
        Self { rows, words, n }
    }

    fn random(rng: &mut Rng, n: usize, percent: u64) -> Self {
        let rows = (0..n as u16).filter(|_| rng.below(100) < percent).collect();
        Self::new(rows, n)
    }

    fn forms(&self) -> Vec<Sel<'_>> {
        let mut v = vec![Sel::Idx(&self.rows), Sel::Bits(&self.words, self.n as u32)];
        if self.rows.len() == self.n {
            v.push(Sel::All(self.n as u32));
        }
        v
    }
}

fn selections(rng: &mut Rng, n: usize) -> Vec<SelCase> {
    let mut v = vec![
        SelCase::new((0..n as u16).collect(), n),
        SelCase::new(Vec::new(), n),
        SelCase::random(rng, n, 10),
        SelCase::random(rng, n, 50),
        SelCase::random(rng, n, 90),
    ];
    if n > 66 {
        // A selection that starts in the middle of a word and skips whole words.
        v.push(SelCase::new((65..n as u16).step_by(3).collect(), n));
    }
    v
}

fn word_bits(rows: impl IntoIterator<Item = usize>, n: usize) -> Vec<u64> {
    let mut w = vec![0u64; n.div_ceil(64)];
    for r in rows {
        w[r / 64] |= 1 << (r % 64);
    }
    w
}

/// Which operand is a column: `(true, true)`, `(true, false)` or `(false, true)`.
const SHAPES: [(bool, bool); 3] = [(true, true), (true, false), (false, true)];

#[allow(clippy::too_many_arguments)]
fn exercise_cmp<T: Copy + core::fmt::Debug>(
    call: &dyn Fn(CmpKind, NumIn<'_, T>, NumIn<'_, T>, Sel<'_>, CmpOut<'_>) -> sagax_core::Result<usize>,
    test: &dyn Fn(T, T, CmpKind) -> bool,
    av: &[T],
    bv: &[T],
    (sa, sb): (T, T),
    pa: &Valid,
    pb: &Valid,
    sel: &SelCase,
    tag: &str,
) {
    let n = sel.n;
    let wc = n.div_ceil(64);
    for op in OPS {
        for (a_col, b_col) in SHAPES {
            let a_in = if a_col {
                NumIn::Col(av, pa.bits())
            } else {
                NumIn::Scalar(sa)
            };
            let b_in = if b_col {
                NumIn::Col(bv, pb.bits())
            } else {
                NumIn::Scalar(sb)
            };
            let active = |r: usize| (!a_col || pa.flags[r]) && (!b_col || pb.flags[r]);
            let pick_a = |r: usize| if a_col { av[r] } else { sa };
            let pick_b = |r: usize| if b_col { bv[r] } else { sb };
            let rows: Vec<usize> = sel.rows.iter().map(|&r| r as usize).collect();
            let valid_rows: Vec<usize> = rows.iter().copied().filter(|&r| active(r)).collect();
            let pass: Vec<usize> = valid_rows
                .iter()
                .copied()
                .filter(|&r| test(pick_a(r), pick_b(r), op))
                .collect();
            for form in sel.forms() {
                let ctx = format!("{tag} op {op:?} cols {a_col}{b_col} n {n} sel {}", sel.rows.len());
                let mut idx = vec![u16::MAX; n];
                let k = call(op, a_in, b_in, form, CmpOut::Filter(SelOut::Idx(&mut idx))).unwrap();
                let got: Vec<usize> = idx[..k].iter().map(|&r| r as usize).collect();
                assert_eq!(got, pass, "idx out, {ctx}");

                let mut bits = vec![u64::MAX; wc];
                let k = call(op, a_in, b_in, form, CmpOut::Filter(SelOut::Bits(&mut bits))).unwrap();
                assert_eq!(bits, word_bits(pass.iter().copied(), n), "bits out, {ctx}");
                assert_eq!(k, pass.len(), "bits count, {ctx}");

                let mut vals = vec![u64::MAX; wc];
                let mut valid = vec![u64::MAX; wc];
                let k = call(
                    op,
                    a_in,
                    b_in,
                    form,
                    CmpOut::Bool {
                        vals: &mut vals,
                        valid: &mut valid,
                    },
                )
                .unwrap();
                assert_eq!(vals, word_bits(pass.iter().copied(), n), "bool vals, {ctx}");
                assert_eq!(valid, word_bits(valid_rows.iter().copied(), n), "bool valid, {ctx}");
                assert_eq!(k, pass.len(), "bool count, {ctx}");
            }
        }
    }
}

const I64_EDGES: [i64; 12] = [
    i64::MIN,
    i64::MIN + 1,
    -2,
    -1,
    0,
    1,
    2,
    (1 << 53) - 1,
    1 << 53,
    (1 << 53) + 1,
    i64::MAX - 1,
    i64::MAX,
];

const F64_EDGES: [f64; 14] = [
    0.0,
    -0.0,
    1.0,
    -1.0,
    f64::NAN,
    -f64::NAN,
    f64::INFINITY,
    f64::NEG_INFINITY,
    f64::MIN_POSITIVE / 2.0,
    5e-324,
    f64::MAX,
    f64::MIN,
    9007199254740993.0,
    0.1,
];

fn i64_col(rng: &mut Rng, n: usize) -> Vec<i64> {
    (0..n)
        .map(|_| {
            if rng.below(3) == 0 {
                I64_EDGES[rng.below(I64_EDGES.len() as u64) as usize]
            } else {
                rng.below(7) as i64 - 3
            }
        })
        .collect()
}

fn f64_col(rng: &mut Rng, n: usize) -> Vec<f64> {
    (0..n)
        .map(|_| {
            if rng.below(2) == 0 {
                F64_EDGES[rng.below(F64_EDGES.len() as u64) as usize]
            } else {
                rng.below(7) as f64 - 3.0
            }
        })
        .collect()
}

/// Every length, validity offset 0 to 7 and null share, with every selection form.
fn sweep(mut f: impl FnMut(&mut Rng, usize, &Valid, &Valid, &SelCase)) {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for n in LENS {
        for off in 0..8u32 {
            let pa = if off == 0 {
                Valid::all(n)
            } else {
                Valid::random(&mut rng, n, off, 10)
            };
            let pb = Valid::random(&mut rng, n, (off + 3) % 8, 30);
            for sel in selections(&mut rng, n) {
                f(&mut rng, n, &pa, &pb, &sel);
            }
        }
    }
}

#[test]
fn cmp_i64_equals_the_element_function() {
    for t in tables() {
        sweep(|rng, n, pa, pb, sel| {
            let (av, bv) = (i64_col(rng, n), i64_col(rng, n));
            let (sa, sb) = (I64_EDGES[rng.below(12) as usize], rng.below(5) as i64 - 2);
            exercise_cmp(
                &|op, a, b, s, o| t.cmp_i64(op, a, b, s, o),
                &|x, y, op| scalar::cmp_i64_op(x, y, op),
                &av,
                &bv,
                (sa, sb),
                pa,
                pb,
                sel,
                &format!("{:?} i64", t.tier),
            );
        });
    }
}

#[test]
fn cmp_f64_equals_the_canonical_order() {
    let canon = |x: f64, y: f64, op: CmpKind| {
        let ord = canon_f64_cmp(x, y);
        match op {
            CmpKind::Eq => ord.is_eq(),
            CmpKind::Ne => ord.is_ne(),
            CmpKind::Lt => ord.is_lt(),
            CmpKind::Le => ord.is_le(),
            CmpKind::Gt => ord.is_gt(),
            CmpKind::Ge => ord.is_ge(),
        }
    };
    for t in tables() {
        sweep(|rng, n, pa, pb, sel| {
            let (av, bv) = (f64_col(rng, n), f64_col(rng, n));
            let (sa, sb) = (F64_EDGES[rng.below(14) as usize], 0.0);
            exercise_cmp(
                &|op, a, b, s, o| t.cmp_f64(op, a, b, s, o),
                &canon,
                &av,
                &bv,
                (sa, sb),
                pa,
                pb,
                sel,
                &format!("{:?} f64", t.tier),
            );
        });
    }
}

fn ref_i64(op: ArithKind, a: i64, b: i64) -> Result<i64, PrimErrorKind> {
    match op {
        ArithKind::Add => a.checked_add(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Add)),
        ArithKind::Sub => a.checked_sub(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Sub)),
        ArithKind::Mul => a.checked_mul(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Mul)),
        ArithKind::Div if b == 0 => Err(PrimErrorKind::DivZero),
        ArithKind::Div => a.checked_div(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Div)),
        ArithKind::Rem if b == 0 => Err(PrimErrorKind::RemZero),
        ArithKind::Rem => a.checked_rem(b).ok_or(PrimErrorKind::Overflow(OverflowOp::Rem)),
        ArithKind::Neg => a.checked_neg().ok_or(PrimErrorKind::Overflow(OverflowOp::Neg)),
    }
}

fn ref_f64(op: ArithKind, a: f64, b: f64) -> Result<f64, PrimErrorKind> {
    Ok(match op {
        ArithKind::Add => a + b,
        ArithKind::Sub => a - b,
        ArithKind::Mul => a * b,
        ArithKind::Div => a / b,
        ArithKind::Rem => a % b,
        ArithKind::Neg => -a,
    })
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn exercise_arith<T: Copy + Default + core::fmt::Debug>(
    call: &dyn Fn(
        ArithKind,
        NumIn<'_, T>,
        NumIn<'_, T>,
        Sel<'_>,
        ArithOut<'_, T>,
    ) -> sagax_core::Result<Option<PrimError>>,
    elem: &dyn Fn(ArithKind, T, T) -> Result<T, PrimErrorKind>,
    same: &dyn Fn(T, T) -> bool,
    av: &[T],
    bv: &[T],
    (sa, sb): (T, T),
    pa: &Valid,
    pb: &Valid,
    sel: &SelCase,
    tag: &str,
) {
    let n = sel.n;
    let wc = n.div_ceil(64);
    for op in ARITH {
        for (a_col, b_col) in SHAPES {
            if op == ArithKind::Neg && !a_col {
                // A unary operation over an argument has no column to take its length from.
                continue;
            }
            let a_in = if a_col {
                NumIn::Col(av, pa.bits())
            } else {
                NumIn::Scalar(sa)
            };
            let b_in = if b_col {
                NumIn::Col(bv, pb.bits())
            } else {
                NumIn::Scalar(sb)
            };
            // Neg ignores the right operand, so its validity must not matter either.
            let b_counts = b_col && op != ArithKind::Neg;
            let active = |r: usize| (!a_col || pa.flags[r]) && (!b_counts || pb.flags[r]);
            let pick_a = |r: usize| if a_col { av[r] } else { sa };
            let pick_b = |r: usize| if b_col { bv[r] } else { sb };
            let mut want = vec![T::default(); n];
            let mut first_err = None;
            for &r in &sel.rows {
                let r = r as usize;
                if !active(r) {
                    continue;
                }
                match elem(op, pick_a(r), pick_b(r)) {
                    Ok(v) => want[r] = v,
                    Err(kind) if first_err.is_none() => {
                        first_err = Some(PrimError { row: r as u16, kind });
                    }
                    Err(_) => {}
                }
            }
            let valid_rows = sel.rows.iter().map(|&r| r as usize).filter(|&r| active(r));
            let want_valid = word_bits(valid_rows, n);
            for form in sel.forms() {
                let ctx = format!("{tag} op {op:?} cols {a_col}{b_col} n {n} sel {}", sel.rows.len());
                let mut vals = vec![T::default(); n];
                let mut valid = vec![u64::MAX; wc];
                let got = call(
                    op,
                    a_in,
                    b_in,
                    form,
                    ArithOut {
                        vals: &mut vals,
                        valid: &mut valid,
                    },
                )
                .unwrap();
                assert_eq!(got, first_err, "error, {ctx}");
                if first_err.is_none() {
                    assert_eq!(valid, want_valid, "validity, {ctx}");
                    for r in 0..n {
                        assert!(same(vals[r], want[r]), "row {r}: {:?} vs {:?}, {ctx}", vals[r], want[r]);
                    }
                }
            }
        }
    }
}

#[test]
fn arith_i64_equals_the_checked_element_function() {
    for t in tables() {
        sweep(|rng, n, pa, pb, sel| {
            let (av, bv) = (i64_col(rng, n), i64_col(rng, n));
            let (sa, sb) = (I64_EDGES[rng.below(12) as usize], rng.below(5) as i64 - 2);
            exercise_arith(
                &|op, a, b, s, o| t.arith_i64(op, a, b, s, o),
                &ref_i64,
                &|x, y| x == y,
                &av,
                &bv,
                (sa, sb),
                pa,
                pb,
                sel,
                &format!("{:?} i64", t.tier),
            );
        });
    }
}

#[test]
fn arith_f64_equals_ieee() {
    let same = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
    for t in tables() {
        sweep(|rng, n, pa, pb, sel| {
            let (av, bv) = (f64_col(rng, n), f64_col(rng, n));
            let (sa, sb) = (F64_EDGES[rng.below(14) as usize], 2.5);
            exercise_arith(
                &|op, a, b, s, o| t.arith_f64(op, a, b, s, o),
                &ref_f64,
                &same,
                &av,
                &bv,
                (sa, sb),
                pa,
                pb,
                sel,
                &format!("{:?} f64", t.tier),
            );
        });
    }
}

/// Run `op` over `a`, `b` with the given validity and selection; the first failure or `None`.
fn run_i64(
    t: &SimdTable,
    op: ArithKind,
    a: &[i64],
    b: &[i64],
    va: &Valid,
    vb: &Valid,
    sel: &SelCase,
) -> Option<PrimError> {
    let mut vals = vec![0i64; a.len()];
    let mut valid = vec![0u64; a.len().div_ceil(64)];
    t.arith_i64(
        op,
        NumIn::Col(a, va.bits()),
        NumIn::Col(b, vb.bits()),
        Sel::Idx(&sel.rows),
        ArithOut {
            vals: &mut vals,
            valid: &mut valid,
        },
    )
    .unwrap()
}

#[test]
fn errors_come_only_from_selected_valid_rows_and_report_the_lowest() {
    let n = 130usize;
    for t in tables() {
        // Row 3 divides by zero but is unselected, row 5 is selected with a NULL divisor, row 7
        // is MIN / -1 under a NULL numerator; the first real failure is row 70, then row 100.
        let mut a: Vec<i64> = vec![10; n];
        let mut b: Vec<i64> = vec![2; n];
        b[3] = 0;
        b[5] = 0;
        a[7] = i64::MIN;
        b[7] = -1;
        b[100] = 0;
        a[100] = 4;
        a[70] = i64::MIN;
        b[70] = -1;
        // Windows with rows 5 (divisor) and 7 (numerator) cleared.
        let clear = |v: &mut Valid, r: usize| {
            v.flags[r] = false;
            let p = v.off as usize + r;
            v.bytes[p / 8] &= !(1 << (p % 8));
        };
        let mut va = Valid::random(&mut Rng(7), n, 3, 0);
        let mut vb = Valid::random(&mut Rng(8), n, 5, 0);
        clear(&mut va, 7);
        clear(&mut vb, 5);
        let rows: Vec<u16> = (0..n as u16).filter(|&r| r != 3).collect();
        let sel = SelCase::new(rows, n);

        let div = run_i64(&t, ArithKind::Div, &a, &b, &va, &vb, &sel);
        assert_eq!(
            div,
            Some(PrimError {
                row: 70,
                kind: PrimErrorKind::Overflow(OverflowOp::Div)
            })
        );
        assert_eq!(into_error(div.unwrap()).to_string(), "execution error: integer div overflow");
        // Row 70 repaired: the next failure is the zero divisor at row 100.
        b[70] = 2;
        let rem = run_i64(&t, ArithKind::Rem, &a, &b, &va, &vb, &sel);
        assert_eq!(
            rem,
            Some(PrimError {
                row: 100,
                kind: PrimErrorKind::RemZero
            })
        );
        b[100] = 2;
        assert_eq!(run_i64(&t, ArithKind::Div, &a, &b, &va, &vb, &sel), None);
        a[70] = 1;
        // Neg of MIN fails only where the row is selected and valid.
        a[9] = i64::MIN;
        let neg = run_i64(&t, ArithKind::Neg, &a, &b, &va, &vb, &sel);
        assert_eq!(
            neg,
            Some(PrimError {
                row: 9,
                kind: PrimErrorKind::Overflow(OverflowOp::Neg)
            })
        );
        a[9] = 1;
        a[7] = i64::MIN; // NULL numerator: no failure
        assert_eq!(run_i64(&t, ArithKind::Neg, &a, &b, &va, &vb, &sel), None);
    }
}

#[test]
fn error_messages_are_the_reference_messages() {
    assert_eq!(error_message(PrimErrorKind::DivZero), "division by zero");
    assert_eq!(error_message(PrimErrorKind::RemZero), "remainder by zero");
    let ov = |op| error_message(PrimErrorKind::Overflow(op));
    assert_eq!(ov(OverflowOp::Add), "integer add overflow");
    assert_eq!(ov(OverflowOp::Sub), "integer sub overflow");
    assert_eq!(ov(OverflowOp::Mul), "integer mul overflow");
    assert_eq!(ov(OverflowOp::Div), "integer div overflow");
    assert_eq!(ov(OverflowOp::Rem), "integer rem overflow");
    assert_eq!(ov(OverflowOp::Neg), "negate overflow");
}

#[test]
fn mask_to_idx_and_validity_and_equal_bit_loops() {
    let mut rng = Rng(42);
    for t in tables() {
        for n in LENS {
            let sel = SelCase::random(&mut rng, n, 40);
            let mut out = vec![0u16; n];
            let k = t.mask_to_idx(&sel.words, n, &mut out).unwrap();
            assert_eq!(&out[..k], sel.rows.as_slice(), "n {n}");

            for off in 0..8u32 {
                let (va, vb) = (
                    Valid::random(&mut rng, n, off, 20),
                    Valid::random(&mut rng, n, (off + 1) % 8, 20),
                );
                let mut words = vec![u64::MAX; n.div_ceil(64)];
                let set = t.validity_and(va.bits(), vb.bits(), &mut words).unwrap();
                let want = word_bits((0..n).filter(|&r| va.flags[r] && vb.flags[r]), n);
                assert_eq!(words, want, "n {n} off {off}");
                assert_eq!(set, want.iter().map(|w| w.count_ones() as usize).sum::<usize>());
            }
        }
    }
}

#[test]
fn a_selection_past_the_chunk_or_a_short_output_is_an_error_not_a_panic() {
    let t = SimdTable::scalar();
    let a = vec![1i64; 10];
    let valid = BitsRef::all_ones(10);
    let mut idx = vec![0u16; 10];
    let past = [3u16, 10];
    assert!(
        t.cmp_i64(
            CmpKind::Eq,
            NumIn::Col(&a, valid),
            NumIn::Scalar(1),
            Sel::Idx(&past),
            CmpOut::Filter(SelOut::Idx(&mut idx)),
        )
        .is_err()
    );
    let mut short = vec![0u16; 9];
    assert!(
        t.cmp_i64(
            CmpKind::Eq,
            NumIn::Col(&a, valid),
            NumIn::Scalar(1),
            Sel::All(10),
            CmpOut::Filter(SelOut::Idx(&mut short)),
        )
        .is_err()
    );
    let b = vec![1i64; 9];
    assert!(
        t.cmp_i64(
            CmpKind::Eq,
            NumIn::Col(&a, valid),
            NumIn::Col(&b, BitsRef::all_ones(9)),
            Sel::All(9),
            CmpOut::Filter(SelOut::Idx(&mut idx)),
        )
        .is_err(),
        "operands of different lengths"
    );
}

/// Windows that start on a byte boundary take the 128-row path; every other word is `word_at`.
#[test]
fn validity_and_of_byte_aligned_windows_equals_the_bit_loop() {
    let mut rng = Rng(77);
    for t in tables() {
        for n in LENS {
            for (oa, ob) in [(0u32, 0u32), (0, 8), (8, 16), (16, 0), (0, 3)] {
                let (va, vb) = (
                    Valid::random(&mut rng, n, oa, 20),
                    Valid::random(&mut rng, n, ob, 20),
                );
                let mut words = vec![u64::MAX; n.div_ceil(64)];
                let set = t.validity_and(va.bits(), vb.bits(), &mut words).unwrap();
                let want = word_bits((0..n).filter(|&r| va.flags[r] && vb.flags[r]), n);
                assert_eq!(words, want, "{:?} n {n} offsets {oa} {ob}", t.tier);
                assert_eq!(set, want.iter().map(|w| w.count_ones() as usize).sum::<usize>());
            }
        }
    }
}

/// Operands around the limits at which a tier body decides a lane itself (both below 2^31 for
/// Mul, below 2^50 for Div and Rem) and just beyond them, so every body meets lanes of both kinds
/// in one vector.
const DECIDE_EDGES: [i64; 28] = [
    0,
    1,
    -1,
    2,
    -2,
    3,
    7,
    -7,
    (1 << 31) - 1,
    -(1 << 31),
    1 << 31,
    -(1 << 31) - 1,
    (1 << 32) + 5,
    (1 << 50) - 1,
    -(1 << 50),
    1 << 50,
    -(1 << 50) - 1,
    (1 << 50) + 3,
    (1 << 51) + 1,
    (1 << 53) + 1,
    1_000_000_007,
    -1_000_000_007,
    3_037_000_499,
    3_037_000_500,
    i64::MIN,
    i64::MIN + 1,
    i64::MAX - 1,
    i64::MAX,
];

fn decide_col(rng: &mut Rng, n: usize) -> Vec<i64> {
    (0..n)
        .map(|_| DECIDE_EDGES[rng.below(DECIDE_EDGES.len() as u64) as usize])
        .collect()
}

#[test]
fn arith_i64_equals_the_checked_element_function_around_the_decided_lane_limits() {
    for t in tables() {
        sweep(|rng, n, pa, pb, sel| {
            let (av, bv) = (decide_col(rng, n), decide_col(rng, n));
            let (sa, sb) = (
                DECIDE_EDGES[rng.below(28) as usize],
                DECIDE_EDGES[rng.below(28) as usize],
            );
            exercise_arith(
                &|op, a, b, s, o| t.arith_i64(op, a, b, s, o),
                &ref_i64,
                &|x, y| x == y,
                &av,
                &bv,
                (sa, sb),
                pa,
                pb,
                sel,
                &format!("{:?} i64 decided lanes", t.tier),
            );
        });
    }
}

#[test]
fn cmp_i64_equals_the_element_function_around_the_decided_lane_limits() {
    for t in tables() {
        sweep(|rng, n, pa, pb, sel| {
            let (av, bv) = (decide_col(rng, n), decide_col(rng, n));
            let (sa, sb) = (
                DECIDE_EDGES[rng.below(28) as usize],
                DECIDE_EDGES[rng.below(28) as usize],
            );
            exercise_cmp(
                &|op, a, b, s, o| t.cmp_i64(op, a, b, s, o),
                &|x, y, op| scalar::cmp_i64_op(x, y, op),
                &av,
                &bv,
                (sa, sb),
                pa,
                pb,
                sel,
                &format!("{:?} i64 decided lanes", t.tier),
            );
        });
    }
}
