//! Native tier bench: the staged row decode of pages of 256 documents, interpreter walk against
//! the generated `LayoutWalk` stage, for `DFV\x01`, tagged and fixed layouts. Each line first
//! checks that the two tiers leave the same columns. An optional argument filters line names.

use sagax::jit::{HelperTable, JitCompiler, StageShape};
use sagax::{
    ChunkArena, ColumnData, ColumnVector, DataType, ExecutableMapping, FieldId, KernelClass,
    LayoutDecoder, RowEntry,
};
use sagax_benches::row_shapes::{
    Kind, PAGE, PAGES, PlaceholderFallback, field_type, make_rows, make_spec,
};
use sagax_benches::run_bench;
use sagax_data::DecodeScratch;
use sagax_data::DecodeTarget;
use sagax_data::StringView;
use sagax_data::layout::{DecodeProgram, NativeWalk, SlotTable, Stage};
use sagax_data::native::{
    FORM_FLAT, FORM_INDICES, FilterArgs, FilterPart, FilterShape, KEY_MODE_HASH, KeyArgs, KeyKind,
    KeyShape, NativePlan, NativeStage, NativeStageFn, PartKind, PartOp,
};
use sagax::{HASH_START, RawView, SimdTable};

fn mix(h: u64, x: u64) -> u64 {
    h.wrapping_mul(31).wrapping_add(x)
}

/// Hashes validity and every value of the columns, string contents included.
fn checksum(cols: &[ColumnVector]) -> u64 {
    let mut h = 0u64;
    for c in cols {
        for i in 0..c.len() {
            h = mix(h, u64::from(c.validity.is_valid(i)));
        }
        match &c.data {
            ColumnData::Int64(v) => v.iter().for_each(|x| h = mix(h, *x as u64)),
            ColumnData::Float64(v) => v.iter().for_each(|x| h = mix(h, x.to_bits())),
            ColumnData::Bool(v) => v.iter().for_each(|x| h = mix(h, u64::from(*x))),
            ColumnData::String(v) | ColumnData::Bytes(v) => v.iter().for_each(|sv| {
                // SAFETY: the arena behind every view is reset only at the top of the next page.
                let bytes = unsafe { sv.as_bytes() };
                bytes.iter().for_each(|b| h = mix(h, u64::from(*b)));
            }),
            _ => {}
        }
    }
    h
}

/// One pass over every page, interpreter walk (`native` none) or generated walk.
fn run(
    spec: &sagax::LayoutSpec,
    program: &DecodeProgram,
    rows: &[Vec<u8>],
    types: &[DataType],
    fb: &PlaceholderFallback,
    native: Option<&NativeWalk<'_>>,
) -> u64 {
    let _ = spec;
    let mut scratch = DecodeScratch::default();
    let mut arena = ChunkArena::default();
    let mut table = SlotTable::default();
    let mut cols: Vec<ColumnVector> = types
        .iter()
        .map(|t| ColumnVector::with_capacity(t.clone(), PAGE))
        .collect();
    let mut acc = 0u64;
    for page in rows.chunks(PAGE) {
        let entries: Vec<RowEntry<'_>> = page
            .iter()
            .enumerate()
            .map(|(i, b)| RowEntry {
                key: &[],
                value: b,
                doc_id: None,
                deleted: false,
                version: i as u64,
            })
            .collect();
        arena.reset();
        let res = match native {
            Some(w) => LayoutDecoder::decode_staged_native(
                program,
                &entries,
                Stage::First,
                DecodeTarget::All,
                &mut cols,
                &mut arena,
                Some(fb),
                &mut table,
                &mut scratch,
                w,
            ),
            None => LayoutDecoder::decode_staged(
                program,
                &entries,
                Stage::First,
                DecodeTarget::All,
                &mut cols,
                &mut arena,
                Some(fb),
                &mut table,
                &mut scratch,
            ),
        };
        res.expect("decode page");
        acc = acc.wrapping_add(checksum(&cols));
    }
    acc
}

/// The filter loop over one page of `ROWS` string views against a string parameter, native stage
/// against the part-at-a-time Rust loop over the same views, for equality (the inline lowering)
/// and ordering (the prefix lowering), with short (inline) and long (pointed) values.
fn filter_lines(comp: &JitCompiler, helpers: &HelperTable, filter: &str) {
    const ROWS: usize = 2048;
    let ctx = helpers.native_ctx();
    for (label, len) in [("inline", 8usize), ("pointed", 40)] {
        let texts: Vec<Vec<u8>> = (0..ROWS)
            .map(|i| {
                let mut v = vec![b'a' + (i % 7) as u8; len];
                v[len - 1] = b'a' + (i % 26) as u8;
                v
            })
            .collect();
        // SAFETY: `texts` outlives every use of the views below.
        let views: Vec<StringView> = texts
            .iter()
            .map(|t| unsafe { StringView::from_borrowed(t) })
            .collect();
        let want = texts[ROWS / 2].clone();
        // SAFETY: `want` outlives the views.
        let param = Box::new(unsafe { StringView::from_borrowed(&want) });
        for op in [PartOp::Eq, PartOp::Lt] {
            let name = format!("native_tier/filter_loop/{label}/{op:?}");
            if !filter.is_empty() && !name.contains(filter) {
                continue;
            }
            let shape = FilterShape {
                parts: vec![FilterPart {
                    col: 0,
                    param: 0,
                    kind: PartKind::String,
                    op,
                }],
            };
            let plan = NativePlan {
                entries: Box::new([NativeStage {
                    op_index: 0,
                    class: KernelClass::FilterLoop,
                }]),
            };
            let compiled = comp
                .compile_plan(&plan, &[StageShape::FilterLoop(&shape)])
                .expect("compile the filter loop");
            let map =
                ExecutableMapping::from_copied_bytes(&compiled.code).expect("map the filter loop");
            // SAFETY: the entry is the single FilterLoop function of the blob; the mapping outlives the calls.
            let entry: NativeStageFn = unsafe {
                core::mem::transmute::<*const u8, NativeStageFn>(
                    map.as_ptr().add(compiled.entries[0].offset as usize),
                )
            };
            let cols = [views.as_ptr().cast::<u8>()];
            let valids = [[0usize; 2]];
            let params = [(&raw const *param) as u64];
            let order = [0u32];
            let mut out = vec![0u16; ROWS];
            let mut hist = [0u64; 2];
            let (mut drops, mut evals) = ([0u64; 1], [0u64; 1]);
            let mut native = || -> u64 {
                let mut out_count = 0usize;
                let args = FilterArgs {
                    cols: cols.as_ptr(),
                    valids: valids.as_ptr(),
                    params: params.as_ptr(),
                    order: order.as_ptr(),
                    order_len: 1,
                    rows: ROWS,
                    in_form: FORM_FLAT,
                    out_form: FORM_INDICES,
                    in_count: ROWS,
                    in_ptr: core::ptr::null(),
                    out_ptr: out.as_mut_ptr().cast(),
                    out_count: &mut out_count,
                    hist: hist.as_mut_ptr(),
                    drops: drops.as_mut_ptr(),
                    evals: evals.as_mut_ptr(),
                };
                // SAFETY: every pointer refers to a live buffer sized as the block documents.
                let rc = unsafe { entry(&ctx, (&raw const args).cast()) };
                assert_eq!(rc, 0);
                out_count as u64
            };
            let rust = || -> u64 {
                let mut kept = 0u64;
                for v in &views {
                    // SAFETY: the bytes behind `texts` and `want` are alive.
                    let ord = unsafe { v.as_bytes().cmp(param.as_bytes()) };
                    kept += u64::from(match op {
                        PartOp::Eq => ord.is_eq(),
                        _ => ord.is_lt(),
                    });
                }
                kept
            };
            assert_eq!(
                native(),
                rust(),
                "the filter loop disagrees with the Rust loop on {name}"
            );
            let nat: &'static str = Box::leak(format!("{name}/native").into_boxed_str());
            let rs: &'static str = Box::leak(format!("{name}/rust").into_boxed_str());
            run_bench(nat, ROWS as u64, 2, 9, 50, &mut native);
            run_bench(rs, ROWS as u64, 2, 9, 50, rust);
        }
    }
}

/// The key hash over one page of `ROWS` rows with 1 to 4 key columns of Int64, String and mixed
/// kinds: the generated `KeyLoop` stage (hash and view lowered inline) against the interpreter's
/// per-column primitives (a call per column). Each line first checks the two hash arrays agree.
fn key_lines(comp: &JitCompiler, helpers: &HelperTable, filter: &str) {
    const ROWS: usize = 2048;
    let ctx = helpers.native_ctx();
    let ints: Vec<i64> = (0..ROWS as i64).map(|i| i.wrapping_mul(0x9E37_79B9)).collect();
    let texts: Vec<Vec<u8>> = (0..ROWS).map(|i| format!("key-{:08}", i * 7).into_bytes()).collect();
    // SAFETY: `texts` outlives every use of the views below.
    let views: Vec<StringView> = texts.iter().map(|t| unsafe { StringView::from_borrowed(t) }).collect();
    let simd = SimdTable::scalar();
    for (label, mix_kind) in [("int64", 0u8), ("string", 1), ("mixed", 2)] {
        for ncols in 1usize..=4 {
            let name = format!("native_tier/key_loop/{label}/c{ncols}");
            if !filter.is_empty() && !name.contains(filter) {
                continue;
            }
            let kinds: Vec<KeyKind> = (0..ncols)
                .map(|c| match mix_kind {
                    0 => KeyKind::Int64,
                    1 => KeyKind::String,
                    _ if c % 2 == 0 => KeyKind::Int64,
                    _ => KeyKind::String,
                })
                .collect();
            let plan = NativePlan {
                entries: Box::new([NativeStage { op_index: 0, class: KernelClass::KeyLoop }]),
            };
            let shape = KeyShape::same_sides(kinds.clone());
            let compiled = comp
                .compile_plan(&plan, &[StageShape::KeyLoop(&shape)])
                .expect("compile the key loop");
            let map = ExecutableMapping::from_copied_bytes(&compiled.code).expect("map the key loop");
            // SAFETY: the entry is the single KeyLoop function of the blob; the mapping outlives the calls.
            let entry: NativeStageFn = unsafe {
                core::mem::transmute::<*const u8, NativeStageFn>(
                    map.as_ptr().add(compiled.entries[0].offset as usize),
                )
            };
            let cols: Vec<*const u8> = kinds
                .iter()
                .map(|k| match k {
                    KeyKind::Int64 => ints.as_ptr().cast::<u8>(),
                    _ => views.as_ptr().cast::<u8>(),
                })
                .collect();
            let valids = vec![[0usize; 2]; ncols];
            let mut hashes = vec![0u64; ROWS];
            let mut native = || -> u64 {
                let args = KeyArgs {
                    mode: KEY_MODE_HASH,
                    in_form: FORM_FLAT,
                    null_equal: 0,
                    reserved: 0,
                    cols: cols.as_ptr(),
                    valids: valids.as_ptr(),
                    rows: ROWS,
                    in_count: ROWS,
                    in_ptr: core::ptr::null(),
                    hashes: hashes.as_mut_ptr(),
                    build_cols: core::ptr::null(),
                    build_valids: core::ptr::null(),
                    build_rows: 0,
                    pairs: 0,
                    probe_idx: core::ptr::null(),
                    build_idx: core::ptr::null(),
                    matches: core::ptr::null_mut(),
                };
                // SAFETY: every pointer refers to a live buffer sized as the block documents.
                let rc = unsafe { entry(&ctx, (&raw const args).cast()) };
                assert_eq!(rc, 0);
                hashes.iter().fold(0u64, |a, &h| a ^ h)
            };
            let mut h2 = vec![0u64; ROWS];
            let mut call = || -> u64 {
                h2.fill(HASH_START);
                for k in &kinds {
                    match k {
                        KeyKind::Int64 => (simd.hash_i64)(&ints, None, None, &mut h2),
                        // SAFETY: `StringView` and `RawView` share one 16-byte layout; the bytes behind `texts` are alive.
                        _ => unsafe {
                            let raw = core::slice::from_raw_parts(views.as_ptr().cast::<RawView>(), ROWS);
                            (simd.hash_view)(raw, None, None, &mut h2);
                        },
                    }
                }
                h2.iter().fold(0u64, |a, &h| a ^ h)
            };
            assert_eq!(native(), call(), "the key loop disagrees with the primitives on {name}");
            let nat: &'static str = Box::leak(format!("{name}/native").into_boxed_str());
            let cl: &'static str = Box::leak(format!("{name}/call").into_boxed_str());
            run_bench(nat, ROWS as u64, 2, 9, 50, &mut native);
            run_bench(cl, ROWS as u64, 2, 9, 50, call);
        }
    }
}

fn main() {
    let filter = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .unwrap_or_default();
    let Ok(comp) = JitCompiler::new() else {
        eprintln!("native tier bench skipped: this build has no native compilation");
        return;
    };
    let helpers = HelperTable::new();
    filter_lines(&comp, &helpers, &filter);
    key_lines(&comp, &helpers, &filter);
    let ctx = helpers.native_ctx();
    for kind in [Kind::Dfv1, Kind::Tagged, Kind::Fixed] {
        for (n, k) in [(10usize, 3usize), (20, 10)] {
            let name = format!("native_tier/{}/f{n}/w{k}", kind.name());
            if !filter.is_empty() && !name.contains(&filter) {
                continue;
            }
            let spec = make_spec(kind, n);
            let rows = make_rows(kind, n, false, 0);
            let wanted: Vec<FieldId> = (n - k..n).map(|i| FieldId(i as u32)).collect();
            let types: Vec<DataType> = wanted.iter().map(|f| field_type(f.0 as usize)).collect();
            let program = DecodeProgram::build(&spec, &wanted, wanted.len()).expect("program");
            let shape = program.walk_shape();
            let plan = NativePlan {
                entries: Box::new([NativeStage {
                    op_index: 0,
                    class: KernelClass::LayoutWalk,
                }]),
            };
            let compiled = comp
                .compile_plan(&plan, &[StageShape::LayoutWalk(&shape)])
                .expect("compile the walk");
            let map = ExecutableMapping::from_copied_bytes(&compiled.code).expect("map the walk");
            // SAFETY: the entry is the single LayoutWalk function of the blob, and the mapping
            // outlives every call.
            let entry: NativeStageFn = unsafe {
                core::mem::transmute::<*const u8, NativeStageFn>(
                    map.as_ptr().add(compiled.entries[0].offset as usize),
                )
            };
            let native = NativeWalk { ctx: &ctx, entry };
            let fb = PlaceholderFallback(n);
            assert_eq!(
                run(&spec, &program, &rows, &types, &fb, None),
                run(&spec, &program, &rows, &types, &fb, Some(&native)),
                "the two tiers disagree on {name}"
            );
            let items = (PAGES * PAGE) as u64;
            let interp: &'static str = Box::leak(format!("{name}/interpreter").into_boxed_str());
            let nat: &'static str = Box::leak(format!("{name}/native").into_boxed_str());
            run_bench(interp, items, 2, 9, 3, || {
                run(&spec, &program, &rows, &types, &fb, None)
            });
            run_bench(nat, items, 2, 9, 3, || {
                run(&spec, &program, &rows, &types, &fb, Some(&native))
            });
        }
    }
}
