//! Shared helpers of the primitive tests: tier tables, a seeded generator, validity windows with
//! offsets, every selection form, and the compare sweep over every operand and output form.
#![allow(dead_code)]

use sagax_core::SimdTier;
use sagax_core::vector::{BitsRef, CmpOut, NumIn, Sel, SelOut};
use sagax_simd::{ArithKind, CmpKind, SimdTable};

pub const OPS: [CmpKind; 6] = [
    CmpKind::Eq,
    CmpKind::Ne,
    CmpKind::Lt,
    CmpKind::Le,
    CmpKind::Gt,
    CmpKind::Ge,
];
pub const ARITH: [ArithKind; 6] = [
    ArithKind::Add,
    ArithKind::Sub,
    ArithKind::Mul,
    ArithKind::Div,
    ArithKind::Rem,
    ArithKind::Neg,
];
pub const LENS: [usize; 11] = [0, 1, 2, 63, 64, 65, 127, 129, 1023, 1024, 1025];

pub fn tables() -> Vec<SimdTable> {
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

pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// Validity flags and the exact-length byte buffer that holds them at `off` bits in. The bits
/// below the offset are ones, so a read that ignores the offset sees the wrong rows.
pub struct Valid {
    pub flags: Vec<bool>,
    pub bytes: Vec<u8>,
    pub off: u32,
}

impl Valid {
    pub fn all(n: usize) -> Self {
        Self {
            flags: vec![true; n],
            bytes: Vec::new(),
            off: 0,
        }
    }

    pub fn random(rng: &mut Rng, n: usize, off: u32, null_percent: u64) -> Self {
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

    pub fn bits(&self) -> BitsRef {
        if self.bytes.is_empty() {
            BitsRef::all_ones(self.flags.len() as u32)
        } else {
            BitsRef::from_bytes(&self.bytes, self.off, self.flags.len() as u32)
                .expect("exact-length window")
        }
    }
}

/// A selection over `n` rows in every form it can take.
pub struct SelCase {
    pub rows: Vec<u16>,
    pub words: Vec<u64>,
    pub n: usize,
}

impl SelCase {
    pub fn new(rows: Vec<u16>, n: usize) -> Self {
        let mut words = vec![0u64; n.div_ceil(64)];
        for &r in &rows {
            words[r as usize / 64] |= 1 << (r % 64);
        }
        Self { rows, words, n }
    }

    pub fn random(rng: &mut Rng, n: usize, percent: u64) -> Self {
        let rows = (0..n as u16).filter(|_| rng.below(100) < percent).collect();
        Self::new(rows, n)
    }

    pub fn forms(&self) -> Vec<Sel<'_>> {
        let mut v = vec![Sel::Idx(&self.rows), Sel::Bits(&self.words, self.n as u32)];
        if self.rows.len() == self.n {
            v.push(Sel::All(self.n as u32));
        }
        v
    }
}

pub fn selections(rng: &mut Rng, n: usize) -> Vec<SelCase> {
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

pub fn word_bits(rows: impl IntoIterator<Item = usize>, n: usize) -> Vec<u64> {
    let mut w = vec![0u64; n.div_ceil(64)];
    for r in rows {
        w[r / 64] |= 1 << (r % 64);
    }
    w
}

/// Which operand is a column: `(true, true)`, `(true, false)` or `(false, true)`.
pub const SHAPES: [(bool, bool); 3] = [(true, true), (true, false), (false, true)];

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn exercise_cmp<T: Copy + core::fmt::Debug>(
    call: &dyn Fn(
        CmpKind,
        NumIn<'_, T>,
        NumIn<'_, T>,
        Sel<'_>,
        CmpOut<'_>,
    ) -> sagax_core::Result<usize>,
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
                let ctx = format!(
                    "{tag} op {op:?} cols {a_col}{b_col} n {n} sel {}",
                    sel.rows.len()
                );
                let mut idx = vec![u16::MAX; n];
                let k = call(op, a_in, b_in, form, CmpOut::Filter(SelOut::Idx(&mut idx))).unwrap();
                let got: Vec<usize> = idx[..k].iter().map(|&r| r as usize).collect();
                assert_eq!(got, pass, "idx out, {ctx}");

                let mut bits = vec![u64::MAX; wc];
                let k = call(
                    op,
                    a_in,
                    b_in,
                    form,
                    CmpOut::Filter(SelOut::Bits(&mut bits)),
                )
                .unwrap();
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
                assert_eq!(
                    valid,
                    word_bits(valid_rows.iter().copied(), n),
                    "bool valid, {ctx}"
                );
                assert_eq!(k, pass.len(), "bool count, {ctx}");
            }
        }
    }
}
