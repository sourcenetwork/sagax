//! Native tier bench: the staged row decode of pages of 256 documents, interpreter walk against
//! the generated `LayoutWalk` stage, for `DFV\x01`, tagged and fixed layouts. Each line first
//! checks that the two tiers leave the same columns. An optional argument filters line names.

use sagax::jit::{HelperTable, JitCompiler, StageShape};
use sagax::{
    ChunkArena, ColumnData, ColumnVector, DataType, ExecutableMapping, FieldId, KernelClass,
    LayoutDecoder, RowEntry,
};
use sagax_benches::row_shapes::{Kind, PAGE, PAGES, PlaceholderFallback, field_type, make_rows, make_spec};
use sagax_benches::run_bench;
use sagax_data::DecodeScratch;
use sagax_data::DecodeTarget;
use sagax_data::layout::{DecodeProgram, NativeWalk, SlotTable, Stage};
use sagax_data::native::{NativePlan, NativeStage, NativeStageFn};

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
        .map(|t| ColumnVector::with_capacity(*t, PAGE))
        .collect();
    let mut acc = 0u64;
    for page in rows.chunks(PAGE) {
        let entries: Vec<RowEntry<'_>> = page
            .iter()
            .enumerate()
            .map(|(i, b)| RowEntry { key: &[], value: b, doc_id: None, deleted: false, version: i as u64 })
            .collect();
        arena.reset();
        let res = match native {
            Some(w) => LayoutDecoder::decode_staged_native(
                program, &entries, Stage::First, DecodeTarget::All, &mut cols, &mut arena,
                Some(fb), &mut table, &mut scratch, w,
            ),
            None => LayoutDecoder::decode_staged(
                program, &entries, Stage::First, DecodeTarget::All, &mut cols, &mut arena,
                Some(fb), &mut table, &mut scratch,
            ),
        };
        res.expect("decode page");
        acc = acc.wrapping_add(checksum(&cols));
    }
    acc
}

fn main() {
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-')).unwrap_or_default();
    let Ok(comp) = JitCompiler::new() else {
        eprintln!("native tier bench skipped: this build has no native compilation");
        return;
    };
    let helpers = HelperTable::new();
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
                entries: Box::new([NativeStage { op_index: 0, class: KernelClass::LayoutWalk }]),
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
            run_bench(interp, items, 2, 9, 3, || run(&spec, &program, &rows, &types, &fb, None));
            run_bench(nat, items, 2, 9, 3, || run(&spec, &program, &rows, &types, &fb, Some(&native)));
        }
    }
}
