// Expected behaviour: master plan 2.5, 2.12 & 6.1 (Cranelift compiled multi-part filter
// and fixed-decode kernels produce identical results to the interpreter and reference).

use ephyra::{Config, Source};
use sagax::jit::{NativeFilterTerm, NativeTermKind};
use sagax::{BinaryOp, ExecutableMapping, HelperTable, JitCompiler};
use sagax_pbt::check_source;

#[test]
fn prop_native_filter_and_decode_equal_reference() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let helpers = HelperTable::new();
    let ops = [
        BinaryOp::Eq,
        BinaryOp::Ne,
        BinaryOp::Lt,
        BinaryOp::Le,
        BinaryOp::Gt,
        BinaryOp::Ge,
    ];

    check_source(&Config::default().tests(80), |g: &mut Source| {
        let op0 = *g.pick(&ops);
        let op1 = *g.pick(&ops);
        let p0 = g.int(-50i64..=50);
        let p1 = g.int(-50i64..=50);
        let len = g.int(0usize..=64);
        let col0: Vec<i64> = (0..len).map(|_| g.int(-100i64..=100)).collect();
        let col1: Vec<i64> = (0..len).map(|_| g.int(-100i64..=100)).collect();

        let terms = [
            NativeFilterTerm {
                col_idx: 0,
                op: op0,
                param_idx: 0,
                kind: NativeTermKind::Int64,
            },
            NativeFilterTerm {
                col_idx: 1,
                op: op1,
                param_idx: 1,
                kind: NativeTermKind::Int64,
            },
        ];
        let kernel = comp
            .compile_multi_filter(&terms)
            .map_err(|e| e.to_string())?;
        let map = ExecutableMapping::from_copied_bytes(&kernel.code).map_err(|e| e.to_string())?;
        let f_fn: unsafe extern "C" fn(
            *const HelperTable,
            *const *const u8,
            *const [usize; 2],
            usize,
            *const u64,
            *mut u8,
        ) -> i32 = unsafe { core::mem::transmute(map.as_ptr()) };

        let cols = [col0.as_ptr().cast::<u8>(), col1.as_ptr().cast::<u8>()];
        let valids = [[0usize; 2]; 2];
        let params = [p0 as u64, p1 as u64];
        let mut mask = vec![0u8; len];
        let rc = unsafe {
            f_fn(
                &helpers,
                cols.as_ptr(),
                valids.as_ptr(),
                len,
                params.as_ptr(),
                mask.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("native filter returned error {rc}"));
        }

        for i in 0..len {
            let b0 = eval_cmp(op0, col0[i], p0);
            let b1 = eval_cmp(op1, col1[i], p1);
            let expected = u8::from(b0 && b1);
            if mask[i] != expected {
                return Err(format!("row {i} native {} != expected {expected}", mask[i]));
            }
        }
        Ok(())
    })
    .assert_passed();
}

fn eval_cmp(op: BinaryOp, a: i64, b: i64) -> bool {
    match op {
        BinaryOp::Eq => a == b,
        BinaryOp::Ne => a != b,
        BinaryOp::Lt => a < b,
        BinaryOp::Le => a <= b,
        BinaryOp::Gt => a > b,
        BinaryOp::Ge => a >= b,
        _ => false,
    }
}

// ---- FilterLoop ----

mod filter_loop {
    use core::cmp::Ordering;

    use ephyra::{Config, Source};
    use sagax::jit::{HelperTable, JitCompiler, StageShape};
    use sagax::{ExecutableMapping, KernelClass};
    use sagax_data::StringView;
    use sagax_data::native::{
        FORM_BITMAP, FORM_FLAT, FORM_INDICES, FilterArgs, FilterPart, FilterShape, NativePlan,
        NativeStage, NativeStageFn, PartKind, PartOp,
    };
    use sagax_pbt::check_source;

    const OPS: [PartOp; 6] = [
        PartOp::Eq,
        PartOp::Ne,
        PartOp::Lt,
        PartOp::Le,
        PartOp::Gt,
        PartOp::Ge,
    ];

    /// A compiled filter stage and the mapping its code lives in.
    struct Stage {
        _map: ExecutableMapping,
        entry: NativeStageFn,
    }

    fn compile(comp: &JitCompiler, shape: &FilterShape) -> Result<Stage, String> {
        let plan = NativePlan {
            entries: Box::new([NativeStage {
                op_index: 0,
                class: KernelClass::FilterLoop,
            }]),
        };
        let compiled = comp
            .compile_plan(&plan, &[StageShape::FilterLoop(shape)])
            .map_err(|e| e.to_string())?;
        let map = ExecutableMapping::from_copied_bytes(&compiled.code).map_err(|e| e.to_string())?;
        // SAFETY: the entry is the start of the single FilterLoop function of the blob, which has
        // the `NativeStageFn` signature; the mapping is kept next to it.
        let entry = unsafe {
            core::mem::transmute::<*const u8, NativeStageFn>(
                map.as_ptr().add(compiled.entries[0].offset as usize),
            )
        };
        Ok(Stage { _map: map, entry })
    }

    /// One column of the test chunk.
    enum Col {
        Int(Vec<i64>),
        Float(Vec<f64>),
        Bool(Vec<u8>),
        View(Vec<StringView>),
    }

    impl Col {
        fn ptr(&self) -> *const u8 {
            match self {
                Col::Int(v) => v.as_ptr().cast(),
                Col::Float(v) => v.as_ptr().cast(),
                Col::Bool(v) => v.as_ptr(),
                Col::View(v) => v.as_ptr().cast(),
            }
        }
    }

    /// The rows, in the `FORM_*` the selection is read in, that survive `shape` evaluated in
    /// `order`, in the asked form, with the per-part counters.
    struct Outcome {
        rows: Vec<u16>,
        drops: Vec<u64>,
        evals: Vec<u64>,
    }

    /// `valid[c]` is the validity bit per row of column `c`, `None` for all valid.
    #[allow(clippy::too_many_arguments)]
    fn run_native(
        stage: &Stage,
        helpers: &HelperTable,
        shape: &FilterShape,
        cols: &[Col],
        valid: &[Option<Vec<bool>>],
        params: &[u64],
        order: &[u32],
        rows: usize,
        selection: &[u16],
        in_form: u32,
        out_form: u32,
    ) -> Result<Outcome, String> {
        let ctx = helpers.native_ctx();
        let col_ptrs: Vec<*const u8> = cols.iter().map(Col::ptr).collect();
        // Validity bytes, with an odd bit offset to exercise the offset path.
        let bit_off = 3usize;
        let packed: Vec<Option<Vec<u8>>> = valid
            .iter()
            .map(|v| {
                v.as_ref().map(|bits| {
                    let mut bytes = vec![0u8; (bits.len() + bit_off).div_ceil(8) + 1];
                    for (i, &b) in bits.iter().enumerate() {
                        if b {
                            bytes[(i + bit_off) / 8] |= 1 << ((i + bit_off) % 8);
                        }
                    }
                    bytes
                })
            })
            .collect();
        let valids: Vec<[usize; 2]> = packed
            .iter()
            .map(|p| p.as_ref().map_or([0, 0], |b| [b.as_ptr() as usize, bit_off]))
            .collect();
        let words = rows.div_ceil(64);
        let mut in_bits = vec![0u64; words.max(1)];
        for &r in selection {
            in_bits[usize::from(r) >> 6] |= 1u64 << (r & 63);
        }
        let (in_ptr, in_count) = match in_form {
            FORM_FLAT => (core::ptr::null(), rows),
            FORM_INDICES => (selection.as_ptr().cast::<u8>(), selection.len()),
            _ => (in_bits.as_ptr().cast::<u8>(), 0),
        };
        let mut out_idx = vec![0u16; rows.max(1)];
        let mut out_bits = vec![u64::MAX; words.max(1)];
        let out_ptr = if out_form == FORM_BITMAP {
            out_bits.as_mut_ptr().cast::<u8>()
        } else {
            out_idx.as_mut_ptr().cast::<u8>()
        };
        let mut out_count = 0usize;
        let mut hist = vec![7u64; order.len() + 1];
        let mut drops = vec![0u64; shape.parts.len()];
        let mut evals = vec![0u64; shape.parts.len()];
        let args = FilterArgs {
            cols: col_ptrs.as_ptr(),
            valids: valids.as_ptr(),
            params: params.as_ptr(),
            order: order.as_ptr(),
            order_len: order.len(),
            rows,
            in_form,
            out_form,
            in_count,
            in_ptr,
            out_ptr,
            out_count: &mut out_count,
            hist: hist.as_mut_ptr(),
            drops: drops.as_mut_ptr(),
            evals: evals.as_mut_ptr(),
        };
        // SAFETY: every pointer in `args` refers to a live buffer sized as the argument block
        // documents, and `ctx` points at `helpers`, which outlives the call.
        let rc = unsafe { (stage.entry)(&ctx, (&raw const args).cast()) };
        if rc != 0 {
            return Err(format!("filter stage returned {rc}"));
        }
        let kept: Vec<u16> = if out_form == FORM_BITMAP {
            (0..rows as u16)
                .filter(|&r| out_bits[usize::from(r) >> 6] >> (r & 63) & 1 == 1)
                .collect()
        } else {
            out_idx[..out_count].to_vec()
        };
        Ok(Outcome {
            rows: kept,
            drops,
            evals,
        })
    }

    fn cmp_holds(op: PartOp, ord: Ordering) -> bool {
        match op {
            PartOp::Eq => ord == Ordering::Equal,
            PartOp::Ne => ord != Ordering::Equal,
            PartOp::Lt => ord == Ordering::Less,
            PartOp::Le => ord != Ordering::Greater,
            PartOp::Gt => ord == Ordering::Greater,
            PartOp::Ge => ord != Ordering::Less,
        }
    }

    /// The part-at-a-time result: each part over the survivors of the one before it.
    fn reference(
        shape: &FilterShape,
        cols: &[Col],
        valid: &[Option<Vec<bool>>],
        params: &[u64],
        order: &[u32],
        selection: &[u16],
        set_out: bool,
    ) -> Outcome {
        let mut live: Vec<u16> = selection.to_vec();
        let mut drops = vec![0u64; shape.parts.len()];
        let mut evals = vec![0u64; shape.parts.len()];
        for &id in order {
            let part: &FilterPart = &shape.parts[id as usize];
            let before = live.len();
            live.retain(|&r| {
                let r = usize::from(r);
                if valid[usize::from(part.col)]
                    .as_ref()
                    .is_some_and(|bits| !bits[r])
                {
                    return false;
                }
                let ord = match (&cols[usize::from(part.col)], part.kind) {
                    (Col::Int(v), PartKind::Int64) => v[r].cmp(&(params[usize::from(part.param)] as i64)),
                    (Col::Float(v), PartKind::Float64) => canon_cmp(
                        v[r],
                        f64::from_bits(params[usize::from(part.param)]),
                    ),
                    (Col::Bool(v), PartKind::Bool) => {
                        v[r].cmp(&(params[usize::from(part.param)] as u8))
                    }
                    (Col::View(v), _) => {
                        // SAFETY: the test keeps the bytes behind every pointed view alive.
                        let p = unsafe { &*(params[usize::from(part.param)] as *const StringView) };
                        unsafe { v[r].as_bytes().cmp(p.as_bytes()) }
                    }
                    _ => unreachable!("part kind matches its column"),
                };
                cmp_holds(part.op, ord)
            });
            evals[id as usize] += before as u64;
            drops[id as usize] += (before - live.len()) as u64;
        }
        if set_out {
            live.sort_unstable();
            live.dedup();
        }
        Outcome {
            rows: live,
            drops,
            evals,
        }
    }

    /// The canonical total order of `f64`: `-0.0 == 0.0`, every NaN equal and greatest.
    fn canon_cmp(a: f64, b: f64) -> Ordering {
        match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
            _ => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
        }
    }

    fn gen_bytes(g: &mut Source, pool: &[u8]) -> Vec<u8> {
        let len = *g.pick(&[0usize, 1, 3, 4, 5, 11, 12, 13, 14, 20]);
        (0..len).map(|_| *g.pick(pool)).collect()
    }

    #[test]
    fn prop_native_filter_loop_equals_part_at_a_time() {
        let Ok(comp) = JitCompiler::new() else {
            return;
        };
        let helpers = HelperTable::new();
        check_source(&Config::default().tests(150), |g: &mut Source| {
            let kinds = [
                PartKind::Int64,
                PartKind::Float64,
                PartKind::Bool,
                PartKind::String,
                PartKind::Bytes,
            ];
            let nparts = g.int(1usize..=5);
            let rows = g.int(0usize..=70);
            // One column per part, so every part has its own data and parameter.
            let mut parts = Vec::new();
            let mut cols = Vec::new();
            let mut valid = Vec::new();
            let mut params = Vec::new();
            let mut keep_alive: Vec<Vec<u8>> = Vec::new();
            let mut param_views: Vec<Box<StringView>> = Vec::new();
            let pool = [b'a', b'b', 0u8, 0xFF];
            for i in 0..nparts {
                let kind = *g.pick(&kinds);
                let op = *g.pick(&OPS);
                parts.push(FilterPart {
                    col: i as u16,
                    param: i as u16,
                    kind,
                    op,
                });
                valid.push(if g.bool() {
                    Some((0..rows).map(|_| g.bool_with(0.8)).collect())
                } else {
                    None
                });
                match kind {
                    PartKind::Int64 => {
                        cols.push(Col::Int((0..rows).map(|_| g.int(-3i64..=3)).collect()));
                        params.push(g.int(-3i64..=3) as u64);
                    }
                    PartKind::Float64 => {
                        let vals = [0.0, -0.0, 1.5, -1.5, f64::NAN, f64::INFINITY];
                        cols.push(Col::Float((0..rows).map(|_| *g.pick(&vals)).collect()));
                        params.push(g.pick(&vals).to_bits());
                    }
                    PartKind::Bool => {
                        cols.push(Col::Bool((0..rows).map(|_| u8::from(g.bool())).collect()));
                        params.push(u64::from(g.bool()));
                    }
                    PartKind::String | PartKind::Bytes => {
                        let mut views = Vec::with_capacity(rows);
                        for _ in 0..rows {
                            keep_alive.push(gen_bytes(g, &pool));
                        }
                        let base = keep_alive.len() - rows;
                        for k in 0..rows {
                            // SAFETY: `keep_alive` is not resized below its pointed views' use:
                            // each inner Vec's heap buffer is stable once pushed.
                            views.push(unsafe { StringView::from_borrowed(&keep_alive[base + k]) });
                        }
                        cols.push(Col::View(views));
                        keep_alive.push(gen_bytes(g, &pool));
                        let owner = keep_alive.len() - 1;
                        // SAFETY: as above, the buffer outlives every use of the view.
                        let v = Box::new(unsafe { StringView::from_borrowed(&keep_alive[owner]) });
                        params.push((&*v as *const StringView) as u64);
                        param_views.push(v);
                    }
                }
            }
            let shape = FilterShape { parts };
            let stage = compile(&comp, &shape)?;
            let mut order: Vec<u32> = (0..nparts as u32).collect();
            for i in (1..order.len()).rev() {
                order.swap(i, g.index(i + 1));
            }
            let all: Vec<u16> = (0..rows as u16).collect();
            let picked: Vec<u16> = all.iter().copied().filter(|_| g.bool()).collect();
            for (in_form, sel) in [(FORM_FLAT, &all), (FORM_INDICES, &picked), (FORM_BITMAP, &picked)] {
                for out_form in [FORM_INDICES, FORM_BITMAP] {
                    let want = reference(
                        &shape,
                        &cols,
                        &valid,
                        &params,
                        &order,
                        sel,
                        out_form == FORM_BITMAP,
                    );
                    let got = run_native(
                        &stage, &helpers, &shape, &cols, &valid, &params, &order, rows, sel,
                        in_form, out_form,
                    )?;
                    if got.rows != want.rows || got.drops != want.drops || got.evals != want.evals {
                        return Err(format!(
                            "form {in_form}->{out_form} order {order:?} parts {:?}: native rows {:?} drops {:?} evals {:?}, reference rows {:?} drops {:?} evals {:?}",
                            shape.parts, got.rows, got.drops, got.evals, want.rows, want.drops, want.evals
                        ));
                    }
                }
            }
            Ok(())
        })
        .assert_passed();
    }

    /// Each view lowering equals the element function over lengths 0, 4, 12, 13 and 14, prefixes
    /// equal and differing in each of the first four bytes, with inline and pointed views on
    /// either side.
    #[test]
    fn view_lowerings_equal_the_element_functions_over_the_edge_values() {
        let Ok(comp) = JitCompiler::new() else {
            return;
        };
        let helpers = HelperTable::new();
        let mut values: Vec<Vec<u8>> = vec![vec![]];
        for len in [1usize, 4, 5, 8, 12, 13, 14, 20] {
            let base: Vec<u8> = (0..len as u8).map(|i| b'a' + i).collect();
            values.push(base.clone());
            // differing in each byte of the prefix, and in the byte right after it and at the end
            for at in (0..4.min(len)).chain([len.saturating_sub(1)]) {
                for delta in [1u8, 0xFF] {
                    let mut v = base.clone();
                    v[at] = v[at].wrapping_add(delta);
                    values.push(v);
                }
            }
            // a zero tail, to tell a padded view from a longer one
            let mut z = base.clone();
            z.push(0);
            values.push(z);
        }
        values.sort();
        values.dedup();
        let col = Col::View(
            values
                .iter()
                // SAFETY: `values` outlives every use of the views.
                .map(|v| unsafe { StringView::from_borrowed(v) })
                .collect(),
        );
        for op in OPS {
            let shape = FilterShape {
                parts: vec![FilterPart {
                    col: 0,
                    param: 0,
                    kind: PartKind::String,
                    op,
                }],
            };
            let stage = compile(&comp, &shape).expect("compiles");
            for want_param in &values {
                // SAFETY: `want_param` outlives the call.
                let pv = Box::new(unsafe { StringView::from_borrowed(want_param) });
                let params = [(&*pv as *const StringView) as u64];
                let cols = [Col::View(match &col {
                    Col::View(v) => v.clone(),
                    _ => unreachable!(),
                })];
                let n = values.len();
                let sel: Vec<u16> = (0..n as u16).collect();
                let got = run_native(
                    &stage,
                    &helpers,
                    &shape,
                    &cols,
                    &[None],
                    &params,
                    &[0],
                    n,
                    &sel,
                    FORM_FLAT,
                    FORM_INDICES,
                )
                .expect("runs");
                let want = reference(&shape, &cols, &[None], &params, &[0], &sel, false);
                assert_eq!(
                    got.rows, want.rows,
                    "op {op:?} against {want_param:?} over the edge values"
                );
            }
        }
    }
}

// ---- KeyLoop ----

mod key_loop {
    use core::cmp::Ordering;

    use ephyra::{Config, Source};
    use sagax::jit::{HelperTable, JitCompiler, StageShape};
    use sagax::{
        ExecutableMapping, HASH_START, KernelClass, RawView, ScalarValue, SimdTable, ValidBits,
    };
    use sagax_data::StringView;
    use sagax_data::native::{
        FORM_BITMAP, FORM_FLAT, FORM_INDICES, KEY_MODE_EQ, KEY_MODE_HASH, KeyArgs, KeyKind,
        KeyShape, NativePlan, NativeStage, NativeStageFn,
    };
    use sagax_pbt::check_source;

    const KINDS: [KeyKind; 6] = [
        KeyKind::Int64,
        KeyKind::Timestamp,
        KeyKind::Float64,
        KeyKind::Bool,
        KeyKind::String,
        KeyKind::Bytes,
    ];
    const INTS: [i64; 9] = [-2, -1, 0, 1, 2, i64::MIN, i64::MAX, 1 << 53, (1 << 53) + 1];
    const FLOATS: [f64; 12] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        1.5,
        f64::NAN,
        f64::INFINITY,
        9_223_372_036_854_775_808.0,
        -9_223_372_036_854_775_808.0,
        9_007_199_254_740_992.0,
        -2.0,
    ];

    /// A compiled key stage and the mapping its code lives in.
    struct Stage {
        _map: ExecutableMapping,
        entry: NativeStageFn,
    }

    fn compile(comp: &JitCompiler, shape: &KeyShape) -> Result<Stage, String> {
        let plan = NativePlan {
            entries: Box::new([NativeStage {
                op_index: 0,
                class: KernelClass::KeyLoop,
            }]),
        };
        let compiled = comp
            .compile_plan(&plan, &[StageShape::KeyLoop(shape)])
            .map_err(|e| e.to_string())?;
        let map = ExecutableMapping::from_copied_bytes(&compiled.code).map_err(|e| e.to_string())?;
        // SAFETY: the entry is the start of the single KeyLoop function of the blob, which has
        // the `NativeStageFn` signature; the mapping is kept next to it.
        let entry = unsafe {
            core::mem::transmute::<*const u8, NativeStageFn>(
                map.as_ptr().add(compiled.entries[0].offset as usize),
            )
        };
        Ok(Stage { _map: map, entry })
    }

    /// One key column of the test chunk with its validity bit per row (`None`: all valid).
    struct Col {
        kind: KeyKind,
        ints: Vec<i64>,
        floats: Vec<f64>,
        bytes: Vec<u8>,
        views: Vec<StringView>,
        valid: Option<Vec<bool>>,
    }

    impl Col {
        fn ptr(&self) -> *const u8 {
            match self.kind {
                KeyKind::Int64 | KeyKind::Timestamp => self.ints.as_ptr().cast(),
                KeyKind::Float64 => self.floats.as_ptr().cast(),
                KeyKind::Bool => self.bytes.as_ptr(),
                KeyKind::String | KeyKind::Bytes => self.views.as_ptr().cast(),
            }
        }

        /// The cell of `row` as the reference sees it.
        fn scalar(&self, row: usize) -> ScalarValue {
            if self.valid.as_ref().is_some_and(|v| !v[row]) {
                return ScalarValue::Null;
            }
            match self.kind {
                KeyKind::Int64 => ScalarValue::Int64(self.ints[row]),
                KeyKind::Timestamp => ScalarValue::Timestamp(self.ints[row]),
                KeyKind::Float64 => ScalarValue::Float64(self.floats[row]),
                KeyKind::Bool => ScalarValue::Bool(self.bytes[row] != 0),
                // SAFETY: the test keeps the bytes behind every pointed view alive.
                KeyKind::String => ScalarValue::String(
                    String::from_utf8(unsafe { self.views[row].as_bytes() }.to_vec())
                        .unwrap_or_default(),
                ),
                KeyKind::Bytes => {
                    // SAFETY: as above.
                    ScalarValue::Bytes(unsafe { self.views[row].as_bytes() }.to_vec())
                }
            }
        }
    }

    /// Generate one column of `rows` cells; the bytes behind long views go into `keep`.
    fn gen_col(g: &mut Source, kind: KeyKind, rows: usize, keep: &mut Vec<Vec<u8>>) -> Col {
        let mut col = Col {
            kind,
            ints: Vec::new(),
            floats: Vec::new(),
            bytes: Vec::new(),
            views: Vec::new(),
            valid: g
                .bool()
                .then(|| (0..rows).map(|_| g.bool_with(0.8)).collect()),
        };
        match kind {
            KeyKind::Int64 | KeyKind::Timestamp => {
                col.ints = (0..rows).map(|_| *g.pick(&INTS)).collect();
            }
            KeyKind::Float64 => col.floats = (0..rows).map(|_| *g.pick(&FLOATS)).collect(),
            KeyKind::Bool => col.bytes = (0..rows).map(|_| u8::from(g.bool())).collect(),
            KeyKind::String | KeyKind::Bytes => {
                // Strings stay ASCII so a String cell is valid UTF-8.
                let pool: &[u8] = if kind == KeyKind::String {
                    &[b'a', b'b', b'c']
                } else {
                    &[b'a', 0, 0xFF]
                };
                for _ in 0..rows {
                    let len = *g.pick(&[0usize, 1, 3, 4, 5, 11, 12, 13, 14, 16, 17, 20]);
                    keep.push((0..len).map(|_| *g.pick(pool)).collect());
                }
                let base = keep.len() - rows;
                for k in 0..rows {
                    // SAFETY: `keep` is never dropped before the views' last use, and a pushed
                    // `Vec`'s heap buffer does not move when the outer `Vec` grows.
                    col.views
                        .push(unsafe { StringView::from_borrowed(&keep[base + k]) });
                }
            }
        }
        col
    }

    /// Validity bytes with a bit offset, so the offset path is exercised.
    fn pack(valid: &Option<Vec<bool>>, bit_off: usize) -> Option<Vec<u8>> {
        valid.as_ref().map(|bits| {
            let mut bytes = vec![0u8; (bits.len() + bit_off).div_ceil(8) + 1];
            for (i, &b) in bits.iter().enumerate() {
                if b {
                    bytes[(i + bit_off) / 8] |= 1 << ((i + bit_off) % 8);
                }
            }
            bytes
        })
    }

    fn valid_abi(packed: &[Option<Vec<u8>>], bit_off: usize) -> Vec<[usize; 2]> {
        packed
            .iter()
            .map(|p| p.as_ref().map_or([0, 0], |b| [b.as_ptr() as usize, bit_off]))
            .collect()
    }

    /// The interpreter's `hash_key_columns`: seed the selected rows, then one primitive per
    /// column. Also checks the primitive result against the scalar `key_hash` fold.
    fn interpreter_hash(cols: &[Col], sel: Option<&[u16]>, h: &mut [u64]) -> Result<(), String> {
        let simd = SimdTable::scalar();
        match sel {
            None => h.fill(HASH_START),
            Some(sel) => sel.iter().for_each(|&i| h[usize::from(i)] = HASH_START),
        }
        for col in cols {
            let packed = pack(&col.valid, 0);
            let valid = packed.as_ref().map(|bytes| ValidBits {
                bytes,
                bit_offset: 0,
            });
            match col.kind {
                KeyKind::Int64 => (simd.hash_i64)(&col.ints, valid, sel, h),
                KeyKind::Timestamp => (simd.hash_ts)(&col.ints, valid, sel, h),
                KeyKind::Float64 => (simd.hash_f64)(&col.floats, valid, sel, h),
                KeyKind::Bool => (simd.hash_bool)(&col.bytes, valid, sel, h),
                KeyKind::String | KeyKind::Bytes => {
                    // SAFETY: `StringView` and `RawView` are both 16 bytes, 8-aligned plain bytes
                    // with the same layout; the pointed bytes are alive (the test's `keep`).
                    unsafe {
                        let raw = core::slice::from_raw_parts(
                            col.views.as_ptr().cast::<RawView>(),
                            col.views.len(),
                        );
                        (simd.hash_view)(raw, valid, sel, h);
                    }
                }
            }
        }
        let rows: Vec<usize> = match sel {
            None => (0..h.len()).collect(),
            Some(s) => s.iter().map(|&i| usize::from(i)).collect(),
        };
        for row in rows {
            let fold = cols
                .iter()
                .fold(HASH_START, |acc, c| c.scalar(row).key_hash(acc));
            if h[row] != fold {
                return Err(format!("row {row}: primitive {:#x} != key_hash {fold:#x}", h[row]));
            }
        }
        Ok(())
    }

    /// Run hash mode: the native hash array, rows outside the selection holding `7`.
    fn run_hash(
        stage: &Stage,
        helpers: &HelperTable,
        cols: &[Col],
        rows: usize,
        selection: &[u16],
        in_form: u32,
    ) -> Result<Vec<u64>, String> {
        let ctx = helpers.native_ctx();
        let col_ptrs: Vec<*const u8> = cols.iter().map(Col::ptr).collect();
        let packed: Vec<Option<Vec<u8>>> = cols.iter().map(|c| pack(&c.valid, 3)).collect();
        let valids = valid_abi(&packed, 3);
        let mut in_bits = vec![0u64; rows.div_ceil(64).max(1)];
        for &r in selection {
            in_bits[usize::from(r) >> 6] |= 1u64 << (r & 63);
        }
        let (in_ptr, in_count) = match in_form {
            FORM_FLAT => (core::ptr::null(), rows),
            FORM_INDICES => (selection.as_ptr().cast::<u8>(), selection.len()),
            _ => (in_bits.as_ptr().cast::<u8>(), 0),
        };
        let mut hashes = vec![7u64; rows];
        let args = KeyArgs {
            mode: KEY_MODE_HASH,
            in_form,
            null_equal: 0,
            reserved: 0,
            cols: col_ptrs.as_ptr(),
            valids: valids.as_ptr(),
            rows,
            in_count,
            in_ptr,
            hashes: hashes.as_mut_ptr(),
            build_cols: core::ptr::null(),
            build_valids: core::ptr::null(),
            build_rows: 0,
            pairs: 0,
            probe_idx: core::ptr::null(),
            build_idx: core::ptr::null(),
            matches: core::ptr::null_mut(),
        };
        // SAFETY: every pointer in `args` refers to a live buffer sized as the argument block
        // documents, and `ctx` points at `helpers`, which outlives the call.
        let rc = unsafe { (stage.entry)(&ctx, (&raw const args).cast()) };
        if rc != 0 {
            return Err(format!("key stage returned {rc}"));
        }
        Ok(hashes)
    }

    /// Run equality mode over the pairs; one byte per pair.
    fn run_eq(
        stage: &Stage,
        helpers: &HelperTable,
        probe: &[Col],
        build: &[Col],
        pairs: &[(u32, u32)],
        null_equal: bool,
    ) -> Result<Vec<u8>, String> {
        let ctx = helpers.native_ctx();
        let pc: Vec<*const u8> = probe.iter().map(Col::ptr).collect();
        let bc: Vec<*const u8> = build.iter().map(Col::ptr).collect();
        let pp: Vec<Option<Vec<u8>>> = probe.iter().map(|c| pack(&c.valid, 5)).collect();
        let bp: Vec<Option<Vec<u8>>> = build.iter().map(|c| pack(&c.valid, 2)).collect();
        let pv = valid_abi(&pp, 5);
        let bv = valid_abi(&bp, 2);
        let a: Vec<u32> = pairs.iter().map(|p| p.0).collect();
        let b: Vec<u32> = pairs.iter().map(|p| p.1).collect();
        let rows = probe.first().map_or(0, |c| c.valid.as_ref().map_or(row_count(c), Vec::len));
        let build_rows = build.first().map_or(0, |c| c.valid.as_ref().map_or(row_count(c), Vec::len));
        let mut out = vec![9u8; pairs.len()];
        let args = KeyArgs {
            mode: KEY_MODE_EQ,
            in_form: FORM_FLAT,
            null_equal: u32::from(null_equal),
            reserved: 0,
            cols: pc.as_ptr(),
            valids: pv.as_ptr(),
            rows,
            in_count: 0,
            in_ptr: core::ptr::null(),
            hashes: core::ptr::null_mut(),
            build_cols: bc.as_ptr(),
            build_valids: bv.as_ptr(),
            build_rows,
            pairs: pairs.len(),
            probe_idx: a.as_ptr(),
            build_idx: b.as_ptr(),
            matches: out.as_mut_ptr(),
        };
        // SAFETY: as in `run_hash`; the pair arrays and the output hold `pairs.len()` cells.
        let rc = unsafe { (stage.entry)(&ctx, (&raw const args).cast()) };
        if rc != 0 {
            return Err(format!("key stage returned {rc}"));
        }
        Ok(out)
    }

    fn row_count(c: &Col) -> usize {
        match c.kind {
            KeyKind::Int64 | KeyKind::Timestamp => c.ints.len(),
            KeyKind::Float64 => c.floats.len(),
            KeyKind::Bool => c.bytes.len(),
            KeyKind::String | KeyKind::Bytes => c.views.len(),
        }
    }

    /// The reference key equality of two cells: NULL by the join or group rule, else `total_cmp`.
    fn cells_match(a: &ScalarValue, b: &ScalarValue, null_equal: bool) -> bool {
        match (a, b) {
            (ScalarValue::Null, ScalarValue::Null) => null_equal,
            (ScalarValue::Null, _) | (_, ScalarValue::Null) => false,
            _ => a.total_cmp(b) == Ordering::Equal,
        }
    }

    #[test]
    fn prop_native_key_loop_hash_equals_hash_key_columns() {
        let Ok(comp) = JitCompiler::new() else {
            return;
        };
        let helpers = HelperTable::new();
        check_source(&Config::default().tests(60), |g: &mut Source| {
            let ncols = g.int(1usize..=8);
            let rows = *g.pick(&[0usize, 1, 3, 63, 64, 65, 200, 1024, 4096]);
            let kinds: Vec<KeyKind> = (0..ncols).map(|_| *g.pick(&KINDS)).collect();
            let mut keep = Vec::new();
            let cols: Vec<Col> = kinds
                .iter()
                .map(|&k| gen_col(g, k, rows, &mut keep))
                .collect();
            let stage = compile(&comp, &KeyShape::same_sides(kinds.clone()))?;
            let all: Vec<u16> = (0..rows as u16).collect();
            let picked: Vec<u16> = all.iter().copied().filter(|_| g.bool()).collect();
            for (form, sel) in [
                (FORM_FLAT, &all),
                (FORM_INDICES, &picked),
                (FORM_BITMAP, &picked),
            ] {
                let mut want = vec![7u64; rows];
                interpreter_hash(&cols, (form != FORM_FLAT).then_some(sel.as_slice()), &mut want)?;
                let got = run_hash(&stage, &helpers, &cols, rows, sel, form)?;
                if got != want {
                    let at = got.iter().zip(&want).position(|(a, b)| a != b);
                    return Err(format!(
                        "form {form} shape {kinds:?} rows {rows}: first difference at {at:?}"
                    ));
                }
            }
            Ok(())
        })
        .assert_passed();
    }

    #[test]
    fn prop_native_key_loop_equality_equals_total_cmp() {
        let Ok(comp) = JitCompiler::new() else {
            return;
        };
        let helpers = HelperTable::new();
        check_source(&Config::default().tests(120), |g: &mut Source| {
            let ncols = g.int(1usize..=8);
            let probe_rows = g.int(1usize..=40);
            let build_rows = g.int(1usize..=40);
            let probe_kinds: Vec<KeyKind> = (0..ncols).map(|_| *g.pick(&KINDS)).collect();
            // Mostly the same kind on the build side; an Int64 or Float64 swaps to the other, and
            // any column may meet an unrelated kind, which never matches.
            let build_kinds: Vec<KeyKind> = probe_kinds
                .iter()
                .map(|&k| match (g.index(6), k) {
                    (0, KeyKind::Int64) => KeyKind::Float64,
                    (0, KeyKind::Float64) => KeyKind::Int64,
                    (1, _) => *g.pick(&KINDS),
                    _ => k,
                })
                .collect();
            let mut keep = Vec::new();
            let probe: Vec<Col> = probe_kinds
                .iter()
                .map(|&k| gen_col(g, k, probe_rows, &mut keep))
                .collect();
            let build: Vec<Col> = build_kinds
                .iter()
                .map(|&k| gen_col(g, k, build_rows, &mut keep))
                .collect();
            let shape = KeyShape {
                cols: probe_kinds,
                build_cols: build_kinds,
            };
            let stage = compile(&comp, &shape)?;
            let pairs: Vec<(u32, u32)> = (0..g.int(0usize..=60))
                .map(|_| {
                    (
                        g.int(0..=probe_rows as u32 - 1),
                        g.int(0..=build_rows as u32 - 1),
                    )
                })
                .collect();
            for null_equal in [false, true] {
                let got = run_eq(&stage, &helpers, &probe, &build, &pairs, null_equal)?;
                for (i, &(a, b)) in pairs.iter().enumerate() {
                    let want = (0..probe.len()).all(|c| {
                        cells_match(
                            &probe[c].scalar(a as usize),
                            &build[c].scalar(b as usize),
                            null_equal,
                        )
                    });
                    if got[i] != u8::from(want) {
                        return Err(format!(
                            "pair {i} ({a}, {b}) null_equal {null_equal} shape {shape:?}: native {} reference {want}",
                            got[i]
                        ));
                    }
                }
            }
            Ok(())
        })
        .assert_passed();
    }

    /// The view equality and view hash lowerings over lengths 0, 4, 12, 13 and 14, prefixes equal
    /// and differing in each of the first four bytes, with inline and pointed views on either
    /// side: equality is byte equality and the hash equals the interpreter's.
    #[test]
    fn view_lowerings_equal_the_element_functions_over_the_edge_values() {
        let Ok(comp) = JitCompiler::new() else {
            return;
        };
        let helpers = HelperTable::new();
        let mut values: Vec<Vec<u8>> = vec![vec![]];
        for len in [1usize, 4, 5, 8, 12, 13, 14, 16, 17, 20] {
            let base: Vec<u8> = (0..len as u8).map(|i| b'a' + i).collect();
            values.push(base.clone());
            for at in (0..4.min(len)).chain([len.saturating_sub(1)]) {
                for delta in [1u8, 0xFF] {
                    let mut v = base.clone();
                    v[at] = v[at].wrapping_add(delta);
                    values.push(v);
                }
            }
            let mut z = base.clone();
            z.push(0);
            values.push(z);
        }
        values.sort();
        values.dedup();
        let col = |values: &[Vec<u8>]| Col {
            kind: KeyKind::Bytes,
            ints: Vec::new(),
            floats: Vec::new(),
            bytes: Vec::new(),
            // SAFETY: `values` outlives every use of the views.
            views: values.iter().map(|v| unsafe { StringView::from_borrowed(v) }).collect(),
            valid: None,
        };
        let probe = [col(&values)];
        let build = [col(&values)];
        let stage = compile(&comp, &KeyShape::same_sides(vec![KeyKind::Bytes])).expect("compiles");
        let n = values.len() as u32;
        let pairs: Vec<(u32, u32)> = (0..n).flat_map(|a| (0..n).map(move |b| (a, b))).collect();
        let got = run_eq(&stage, &helpers, &probe, &build, &pairs, false).expect("runs");
        for (i, &(a, b)) in pairs.iter().enumerate() {
            let want = values[a as usize] == values[b as usize];
            assert_eq!(got[i] == 1, want, "{:?} against {:?}", values[a as usize], values[b as usize]);
        }
        let sel: Vec<u16> = Vec::new();
        let got = run_hash(&stage, &helpers, &probe, values.len(), &sel, FORM_FLAT).expect("runs");
        let mut want = vec![0u64; values.len()];
        interpreter_hash(&probe, None, &mut want).expect("oracle agrees");
        assert_eq!(got, want);
    }

    #[test]
    fn a_row_or_pair_outside_its_domain_is_a_bad_argument_block() {
        let Ok(comp) = JitCompiler::new() else {
            return;
        };
        let helpers = HelperTable::new();
        let mut keep = Vec::new();
        let mut g = Source::new(1, 100);
        let cols = [gen_col(&mut g, KeyKind::Int64, 4, &mut keep)];
        let stage = compile(&comp, &KeyShape::same_sides(vec![KeyKind::Int64])).expect("compiles");
        assert!(run_hash(&stage, &helpers, &cols, 4, &[9], FORM_INDICES).is_err());
        assert!(run_eq(&stage, &helpers, &cols, &cols, &[(0, 4)], false).is_err());
        assert!(run_eq(&stage, &helpers, &cols, &cols, &[(4, 0)], false).is_err());
    }
}
