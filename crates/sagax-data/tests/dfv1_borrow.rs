//! DFV1 text and bytes stay in the page: a warm decode of long strings allocates nothing per row
//! and takes no arena bytes, and the views equal the reference decoder's values.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use sagax_core::{CollectionId, DataType, FieldId, ScalarValue};
use sagax_data::layout::reference::{ReferenceDecoder, ReferenceScratch};
use sagax_data::{
    DecodeScratch, DecodeTarget, FieldEncoding, LayoutDecoder, LayoutEncoder, LayoutEncoding,
    LayoutField, LayoutId, LayoutSpec, RowEntry,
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

const FIELDS: u32 = 10;

fn spec() -> LayoutSpec {
    LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding: LayoutEncoding::DefraDfv1((0..FIELDS).map(|i| format!("f{i}")).collect()),
        fields: (0..FIELDS)
            .map(|i| LayoutField {
                field_id: FieldId(i),
                wire_tag: i + 1,
                data_type: if i % 2 == 0 {
                    DataType::String
                } else {
                    DataType::Bytes
                },
                encoding: FieldEncoding::DefraCborScalar,
            })
            .collect(),
    }
}

fn long(row: usize, field: u32) -> String {
    format!("row {row} field {field} holds a value well past twelve bytes")
}

#[test]
fn long_dfv1_values_are_borrowed_from_the_page() {
    let spec = spec();
    let blobs: Vec<Vec<u8>> = (0..256)
        .map(|r| {
            let vals: Vec<ScalarValue> = (0..FIELDS)
                .map(|f| {
                    if f % 2 == 0 {
                        ScalarValue::String(long(r, f))
                    } else {
                        ScalarValue::Bytes(long(r, f).into_bytes())
                    }
                })
                .collect();
            let mut raw = Vec::new();
            LayoutEncoder::encode_row(&spec, &vals, &mut raw).unwrap();
            raw
        })
        .collect();
    let entries: Vec<RowEntry<'_>> = blobs
        .iter()
        .map(|b| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: 1,
        })
        .collect();
    let wanted = [FieldId(8), FieldId(1), FieldId(4)];
    let mut out = sagax_data::layout::empty_chunk_for_fields(&spec, &wanted, 256).unwrap();
    let mut scratch = DecodeScratch::default();
    let mut run = |out: &mut sagax_data::DataChunk| {
        LayoutDecoder::decode_stage_with_scratch(
            &spec,
            &entries,
            &wanted,
            DecodeTarget::All,
            &mut out.columns,
            &mut out.arena,
            None,
            &mut scratch,
        )
        .unwrap();
    };
    run(&mut out);
    run(&mut out);
    let arena_before = out.arena.capacity_bytes();
    let before = allocs();
    for _ in 0..8 {
        run(&mut out);
    }
    assert_eq!(allocs() - before, 0, "allocations on a warm DFV1 page");
    assert_eq!(
        out.arena.capacity_bytes(),
        arena_before,
        "the arena must take no bytes for DFV1 values"
    );

    let mut want = sagax_data::layout::empty_chunk_for_fields(&spec, &wanted, 256).unwrap();
    ReferenceDecoder::decode_stage_with_scratch(
        &spec,
        &entries,
        &wanted,
        DecodeTarget::All,
        &mut want.columns,
        &mut want.arena,
        None,
        &mut ReferenceScratch::default(),
    )
    .unwrap();
    for (ci, (got, exp)) in out.columns.iter().zip(&want.columns).enumerate() {
        for row in 0..256 {
            // SAFETY: both chunks are alive and `blobs` outlives every view.
            let (a, b) = unsafe { (got.get_scalar(row), exp.get_scalar(row)) };
            assert_eq!(a, b, "col {ci} row {row}");
        }
    }
}
