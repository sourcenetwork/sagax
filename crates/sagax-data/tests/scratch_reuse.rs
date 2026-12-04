//! One `DecodeScratch` reused across layouts and targets: nothing allocates once it is warm, and a
//! dense selection that names a row twice decodes each position on its own.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

use sagax_core::{CollectionId, DataType, FieldId, ScalarValue};
use sagax_data::layout::reference::{ReferenceDecoder, ReferenceScratch};
use sagax_data::{
    DataChunk, DecodeScratch, DecodeTarget, FallbackDecoder, FieldEncoding, LayoutDecoder,
    LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutSpec, RowEntry, SelectionVector,
    TaggedPartHeader,
};

struct Counting;

thread_local! {
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: every call forwards to the system allocator unchanged; the counter is thread local.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

fn allocs() -> usize {
    ALLOCS.with(Cell::get)
}

const WANTED: [FieldId; 2] = [FieldId(1), FieldId(2)];

fn spec(encoding: LayoutEncoding) -> LayoutSpec {
    let dfv1 = matches!(encoding, LayoutEncoding::DefraDfv1(_));
    let enc = |plain| {
        if dfv1 {
            FieldEncoding::DefraCborScalar
        } else {
            plain
        }
    };
    LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding,
        fields: vec![
            LayoutField {
                field_id: FieldId(1),
                wire_tag: 1,
                data_type: DataType::Int64,
                encoding: enc(FieldEncoding::VarIntSigned),
            },
            LayoutField {
                field_id: FieldId(2),
                wire_tag: 2,
                data_type: DataType::String,
                encoding: enc(FieldEncoding::LengthPrefixedString),
            },
        ],
    }
}

fn tagged() -> LayoutSpec {
    spec(LayoutEncoding::TaggedPartList(TaggedPartHeader {
        magic: b"TPL\x01".to_vec(),
        has_priority: true,
        has_name: false,
    }))
}

fn dfv1() -> LayoutSpec {
    spec(LayoutEncoding::DefraDfv1(vec![
        "age".to_owned(),
        "name".to_owned(),
    ]))
}

fn encode(spec: &LayoutSpec, int: i64, text: &str) -> Vec<u8> {
    let mut raw = Vec::new();
    let vals = [
        ScalarValue::Int64(int),
        ScalarValue::String(text.to_owned()),
    ];
    LayoutEncoder::encode_row(spec, &vals, &mut raw).unwrap();
    raw
}

fn entry(raw: &[u8]) -> RowEntry<'_> {
    RowEntry {
        key: &[],
        value: raw,
        doc_id: None,
        deleted: false,
        version: 1,
    }
}

#[test]
fn a_scratch_alternating_tagged_and_dfv1_pages_allocates_nothing_once_warm() {
    let (t, d) = (tagged(), dfv1());
    let tagged_rows: Vec<Vec<u8>> = (0..16)
        .map(|i| encode(&t, i, "a long text value"))
        .collect();
    let dfv1_rows: Vec<Vec<u8>> = (0..16)
        .map(|i| encode(&d, i, "a long text value"))
        .collect();
    let tagged_entries: Vec<RowEntry<'_>> = tagged_rows.iter().map(|r| entry(r)).collect();
    let dfv1_entries: Vec<RowEntry<'_>> = dfv1_rows.iter().map(|r| entry(r)).collect();
    let mut chunk = sagax_data::layout::empty_chunk_for_fields(&t, &WANTED, 16).unwrap();
    let mut scratch = DecodeScratch::default();
    let mut pair = |chunk: &mut DataChunk| {
        for (spec, entries) in [(&t, &tagged_entries), (&d, &dfv1_entries)] {
            LayoutDecoder::decode_stage_with_scratch(
                spec,
                entries,
                &WANTED,
                DecodeTarget::All,
                &mut chunk.columns,
                &mut chunk.arena,
                None,
                &mut scratch,
            )
            .unwrap();
        }
    };
    for _ in 0..3 {
        pair(&mut chunk);
    }
    let before = allocs();
    for _ in 0..8 {
        pair(&mut chunk);
    }
    assert_eq!(
        allocs() - before,
        0,
        "allocations on a warm alternating scratch"
    );
}

/// Per field fallback values, counting its calls.
struct CountingFallback(AtomicUsize);

impl FallbackDecoder for CountingFallback {
    fn decode_fallback(
        &self,
        _: LayoutId,
        _: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax_core::Result<Vec<ScalarValue>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(wanted
            .iter()
            .map(|f| {
                if *f == FieldId(1) {
                    ScalarValue::Int64(7)
                } else {
                    ScalarValue::String("fallback".to_owned())
                }
            })
            .collect())
    }
}

#[test]
fn a_dense_selection_naming_a_row_twice_sends_each_position_to_the_fallback() {
    let spec = tagged();
    let mut raw = encode(&spec, 5, "abc");
    // The string payload is the end of the row: make it invalid UTF-8, a miss in field 2 only.
    let n = raw.len();
    raw[n - 3..].copy_from_slice(&[0xff, 0xfe, 0xfd]);
    let entries = [entry(&raw)];
    let mut sel = SelectionVector::default();
    sel.reset_flat(1);
    sel.set_indices(&[0, 0]);

    let fb = CountingFallback(AtomicUsize::new(0));
    let mut out = sagax_data::layout::empty_chunk_for_fields(&spec, &WANTED, 2).unwrap();
    LayoutDecoder::decode_stage_with_scratch(
        &spec,
        &entries,
        &WANTED,
        DecodeTarget::Dense(&sel),
        &mut out.columns,
        &mut out.arena,
        Some(&fb),
        &mut DecodeScratch::default(),
    )
    .unwrap();

    let ref_fb = CountingFallback(AtomicUsize::new(0));
    let mut want = sagax_data::layout::empty_chunk_for_fields(&spec, &WANTED, 2).unwrap();
    ReferenceDecoder::decode_stage_with_scratch(
        &spec,
        &entries,
        &WANTED,
        DecodeTarget::Dense(&sel),
        &mut want.columns,
        &mut want.arena,
        Some(&ref_fb),
        &mut ReferenceScratch::default(),
    )
    .unwrap();

    assert_eq!(ref_fb.0.load(Ordering::Relaxed), 2);
    assert_eq!(
        fb.0.load(Ordering::Relaxed),
        2,
        "one fallback call per position"
    );
    for (ci, (got, exp)) in out.columns.iter().zip(&want.columns).enumerate() {
        for row in 0..2 {
            // SAFETY: both chunks are alive and `raw` outlives every view.
            let (a, b) = unsafe { (got.get_scalar(row), exp.get_scalar(row)) };
            assert_eq!(a, b, "col {ci} row {row}");
        }
    }
    // SAFETY: as above.
    assert_eq!(
        unsafe { out.columns[1].get_scalar(1) },
        ScalarValue::String("fallback".to_owned())
    );
}

#[test]
fn a_warm_fixed_width_page_runs_the_gather_pass_without_allocating() {
    let field = |id: u32, data_type, encoding| LayoutField {
        field_id: FieldId(id),
        wire_tag: id,
        data_type,
        encoding,
    };
    let spec = LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::FixedTuple,
        fields: vec![
            field(1, DataType::Int64, FieldEncoding::FixedI64Le),
            field(2, DataType::Float64, FieldEncoding::FixedF64Le),
        ],
    };
    let blobs: Vec<Vec<u8>> = (0..100)
        .map(|i| {
            let mut raw = Vec::new();
            let vals = [ScalarValue::Int64(i), ScalarValue::Float64(i as f64)];
            LayoutEncoder::encode_row(&spec, &vals, &mut raw).unwrap();
            raw
        })
        .collect();
    let entries: Vec<RowEntry<'_>> = blobs.iter().map(|r| entry(r)).collect();
    let mut chunk = sagax_data::layout::empty_chunk_for_fields(&spec, &WANTED, 100).unwrap();
    let mut scratch = DecodeScratch::default();
    let mut run = |chunk: &mut DataChunk| {
        LayoutDecoder::decode_stage_with_scratch(
            &spec,
            &entries,
            &WANTED,
            DecodeTarget::All,
            &mut chunk.columns,
            &mut chunk.arena,
            None,
            &mut scratch,
        )
        .unwrap();
    };
    for _ in 0..3 {
        run(&mut chunk);
    }
    let before = allocs();
    run(&mut chunk);
    assert_eq!(
        allocs() - before,
        0,
        "allocations on a warm fixed-width page"
    );
}
