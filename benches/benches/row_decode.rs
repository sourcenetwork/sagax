//! Row decode bench: staged decode (predicate field, survivors, output fields) over pages of 256
//! documents, for `DFV\x01`, tagged and fixed layouts, production decoder against the reference
//! decoder kept behind the `reference-decoder` feature. An optional argument filters line names.

use sagax::{
    ChunkArena, ColumnData, FieldEncoding, LayoutEncoder, LayoutEncoding, ColumnVector, DataType, FallbackDecoder, FieldId, LayoutDecoder,
    LayoutSpec, RowEntry, SelectionVector,
};
use sagax_benches::FastRng;
use sagax_benches::row_shapes::{Kind, row_values, PAGE, PAGES, PlaceholderFallback, field_type, make_rows, make_spec};
use sagax_benches::run_bench;
use sagax_data::DecodeScratch;
use sagax_data::DecodeTarget;
use sagax_data::layout::reference::{ReferenceDecoder, ReferenceScratch};


type DecodeFn<S> = fn(
    &LayoutSpec,
    &[RowEntry<'_>],
    &[FieldId],
    DecodeTarget<'_>,
    &mut [ColumnVector],
    &mut ChunkArena,
    Option<&dyn FallbackDecoder>,
    &mut S,
) -> sagax::Result<()>;

fn mix(h: u64, x: u64) -> u64 {
    h.wrapping_mul(31).wrapping_add(x)
}

/// Hashes lengths, validity words and every value, including string and bytes contents.
///
/// # Safety
/// Every string view in `cols` must point into `arena` or be inline, and `arena` must not
/// have been reset since the columns were decoded; `run_staged` upholds this per page.
unsafe fn checksum(cols: &[ColumnVector]) -> u64 {
    let mut h = 0u64;
    for c in cols {
        h = mix(h, c.len() as u64 + c.validity.count_valid() as u64);
        for w in c.validity.words().into_iter().flatten() {
            h = mix(h, *w);
        }
        for i in 0..c.len() {
            h = mix(h, u64::from(c.validity.is_valid(i)));
        }
        match &c.data {
            ColumnData::Int64(v) => v.iter().for_each(|x| h = mix(h, *x as u64)),
            ColumnData::Float64(v) => v.iter().for_each(|x| h = mix(h, x.to_bits())),
            ColumnData::Bool(v) => v.iter().for_each(|x| h = mix(h, u64::from(*x))),
            ColumnData::String(v) | ColumnData::Bytes(v) => v.iter().for_each(|sv| {
                // SAFETY: the caller guarantees the arena behind every view is still alive.
                let bytes = unsafe { sv.as_bytes() };
                bytes.iter().for_each(|b| h = mix(h, u64::from(*b)));
                h = mix(h, bytes.len() as u64);
            }),
            _ => {}
        }
    }
    h
}

struct Case {
    spec: LayoutSpec,
    rows: Vec<Vec<u8>>,
    pred: [FieldId; 1],
    out: Vec<FieldId>,
    survivor_pct: u64,
    fallback: PlaceholderFallback,
}

impl Case {
    fn out_types(&self) -> Vec<DataType> {
        self.out.iter().map(|f| field_type(f.0 as usize)).collect()
    }
}

/// One staged run over every page: stage 1 decodes the predicate field of all rows, the
/// survivors' output fields are decoded in stage 2. Returns a checksum.
fn run_staged<S: Default>(case: &Case, dec: DecodeFn<S>, with_filter: bool) -> u64 {
    let mut scratch = S::default();
    let mut arena = ChunkArena::default();
    let mut pred_cols = [ColumnVector::with_capacity(DataType::Int64, PAGE)];
    let mut out_cols: Vec<ColumnVector> = case
        .out_types()
        .into_iter()
        .map(|t| ColumnVector::with_capacity(t, PAGE))
        .collect();
    let mut sel = SelectionVector::new_flat(0);
    let mut idx: Vec<u16> = Vec::with_capacity(PAGE);
    let fb: &dyn FallbackDecoder = &case.fallback;
    let mut acc = 0u64;
    for page in case.rows.chunks(PAGE) {
        let entries: Vec<RowEntry<'_>> = page
            .iter()
            .enumerate()
            .map(|(i, b)| RowEntry { key: &[], value: b, doc_id: None, deleted: false, version: i as u64 })
            .collect();
        arena.reset();
        let target = if with_filter {
            dec(&case.spec, &entries, &case.pred, DecodeTarget::All, &mut pred_cols, &mut arena, Some(fb), &mut scratch)
                .expect("stage 1");
            idx.clear();
            if let ColumnData::Int64(v) = &pred_cols[0].data {
                for (i, x) in v.iter().enumerate() {
                    if (*x as u64) < case.survivor_pct && pred_cols[0].validity.is_valid(i) {
                        idx.push(i as u16);
                    }
                }
            }
            if idx.is_empty() {
                continue;
            }
            sel.set_indices(&idx);
            // SAFETY: `arena` is reset only at the top of the next page.
            acc = acc.wrapping_add(unsafe { checksum(&pred_cols) });
            DecodeTarget::AtSelectedRows { selection: &sel, row_count: entries.len() }
        } else {
            DecodeTarget::All
        };
        dec(&case.spec, &entries, &case.out, target, &mut out_cols, &mut arena, Some(fb), &mut scratch)
            .expect("stage 2");
        // SAFETY: `arena` is reset only at the top of the next page.
        acc = acc.wrapping_add(unsafe { checksum(&out_cols) });
    }
    acc
}

const PRODUCTION: DecodeFn<DecodeScratch> = LayoutDecoder::decode_stage_with_scratch;
const REFERENCE: DecodeFn<ReferenceScratch> = ReferenceDecoder::decode_stage_with_scratch;

fn wanted_fields(n: usize, k: usize) -> Vec<FieldId> {
    (n - k..n).map(|i| FieldId(i as u32)).collect()
}

fn bench_case(filter: &str, name: String, case: &Case, with_filter: bool) {
    let name: &'static str = Box::leak(name.into_boxed_str());
    if !filter.is_empty() && !name.contains(filter) {
        return;
    }
    assert_eq!(
        run_staged(case, PRODUCTION, with_filter),
        run_staged(case, REFERENCE, with_filter),
        "production and reference decoders disagree on {name}"
    );
    let items = (PAGES * PAGE) as u64;
    let prod: &'static str = Box::leak(format!("{name}/production").into_boxed_str());
    let refe: &'static str = Box::leak(format!("{name}/reference").into_boxed_str());
    run_bench(prod, items, 2, 9, 3, || run_staged(case, PRODUCTION, with_filter));
    run_bench(refe, items, 2, 9, 3, || run_staged(case, REFERENCE, with_filter));
}

/// Fixed tuples of `n` fields in the usual type mix, with the integer field encoded as `int`:
/// `FixedI64Le` takes the gather pass, `VarIntSigned` the staged path.
fn tuple_case(int: FieldEncoding, n: usize, out: Vec<FieldId>) -> Case {
    let mut spec = make_spec(Kind::Fixed, n);
    for f in spec.fields.iter_mut().filter(|f| f.field_id.0 % 4 == 0) {
        f.encoding = int;
    }
    debug_assert!(matches!(spec.encoding, LayoutEncoding::FixedTuple));
    let mut rng = FastRng::new(0xD0C0_DEC0_DE00 + n as u64);
    let rows = (0..PAGES * PAGE)
        .map(|_| {
            let mut buf = Vec::with_capacity(n * 24);
            LayoutEncoder::encode_row(&spec, &row_values(n, &mut rng), &mut buf).expect("encode row");
            buf
        })
        .collect();
    Case { spec, rows, pred: [FieldId(0)], out, survivor_pct: 100, fallback: PlaceholderFallback(n) }
}

fn main() {
    let filter = std::env::args().skip(1).find(|a| !a.starts_with('-')).unwrap_or_default();
    for kind in [Kind::Dfv1, Kind::Tagged, Kind::Fixed] {
        for n in [3usize, 10, 20] {
            let mut ks = vec![1usize, 3, n];
            ks.retain(|&k| k <= n);
            ks.dedup();
            for k in ks {
                let orders: &[bool] = if kind == Kind::Dfv1 { &[false, true] } else { &[false] };
                let legacies: &[usize] = if kind == Kind::Fixed { &[0] } else { &[0, 1] };
                for &shuffled in orders {
                    for &legacy in legacies {
                        let rows = make_rows(kind, n, shuffled, legacy);
                        for survivors in [1u64, 10, 100] {
                            let case = Case {
                                spec: make_spec(kind, n),
                                rows: rows.clone(),
                                pred: [FieldId(0)],
                                out: wanted_fields(n, k),
                                survivor_pct: survivors,
                                fallback: PlaceholderFallback(n),
                            };
                            bench_case(
                                &filter,
                                format!(
                                    "row_decode/{}/f{n}/w{k}/s{survivors}/{}/legacy{legacy}",
                                    kind.name(),
                                    if shuffled { "shuffled" } else { "stable" }
                                ),
                                &case,
                                true,
                            );
                        }
                    }
                }
                // Decode only: walk plus conversion of the wanted fields, no filter stage.
                let case = Case {
                    spec: make_spec(kind, n),
                    rows: make_rows(kind, n, false, 0),
                    pred: [FieldId(0)],
                    out: wanted_fields(n, k),
                    survivor_pct: 100,
                    fallback: PlaceholderFallback(n),
                };
                bench_case(&filter, format!("row_decode/{}/f{n}/w{k}/decode_only", kind.name()), &case, false);
            }
        }
    }
    // Fixed-width integer and float columns (gather pass) against string and varint columns
    // (staged path), decode only.
    let ids = |v: &[u32]| v.iter().map(|&i| FieldId(i)).collect::<Vec<_>>();
    let fixed_width = tuple_case(FieldEncoding::FixedI64Le, 8, ids(&[0, 2, 4, 6]));
    bench_case(&filter, "row_decode/fixed_width/f8/w4/decode_only".to_owned(), &fixed_width, false);
    let string_varint = tuple_case(FieldEncoding::VarIntSigned, 8, ids(&[0, 1, 4, 5]));
    bench_case(&filter, "row_decode/string_varint/f8/w4/decode_only".to_owned(), &string_varint, false);
}
