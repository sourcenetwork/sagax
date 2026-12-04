//! Shared row shapes of the decode benches: layout specs, encoded pages of mixed-type documents
//! (`DFV\x01`, tagged and fixed), legacy blobs and a placeholder host fallback.

use sagax::{
    CollectionId, CollectionSchema, DataType, FallbackDecoder, FieldEncoding, FieldId, FieldSchema,
    LayoutEncoder, LayoutEncoding, LayoutField, LayoutId, LayoutSpec, MemoryCatalog, RowEntry,
    ScalarValue, TaggedPartHeader,
};

use crate::FastRng;

/// Row entries over encoded documents, versioned by position.
pub fn row_entries(rows: &[Vec<u8>]) -> Vec<RowEntry<'_>> {
    rows.iter()
        .enumerate()
        .map(|(i, b)| RowEntry {
            key: &[],
            value: b,
            doc_id: None,
            deleted: false,
            version: i as u64,
        })
        .collect()
}

/// Rows per decoded page.
pub const PAGE: usize = 256;
/// Pages per generated row set.
pub const PAGES: usize = 16;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Dfv1,
    Tagged,
    Fixed,
}

impl Kind {
    /// Short name used in bench line names.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Dfv1 => "dfv1",
            Kind::Tagged => "tagged",
            Kind::Fixed => "fixed",
        }
    }
}

/// Type of field `i`: the mix every shape uses (int, string, float, bool).
pub fn field_type(i: usize) -> DataType {
    match i % 4 {
        0 => DataType::Int64,
        1 => DataType::String,
        2 => DataType::Float64,
        _ => DataType::Bool,
    }
}

pub fn field_encoding(kind: Kind, i: usize) -> FieldEncoding {
    if kind == Kind::Dfv1 {
        return FieldEncoding::DefraCborScalar;
    }
    match i % 4 {
        0 => FieldEncoding::VarIntSigned,
        1 => FieldEncoding::LengthPrefixedString,
        2 => FieldEncoding::FixedF64Le,
        _ => FieldEncoding::BoolByte,
    }
}

pub fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("field_{i:02}")).collect()
}

pub fn make_spec(kind: Kind, n: usize) -> LayoutSpec {
    let encoding = match kind {
        Kind::Dfv1 => LayoutEncoding::DefraDfv1(names(n)),
        Kind::Tagged => LayoutEncoding::TaggedPartList(TaggedPartHeader {
            magic: b"TPL\x01".to_vec(),
            has_priority: true,
            has_name: false,
        }),
        Kind::Fixed => LayoutEncoding::FixedTuple,
    };
    LayoutSpec {
        id: LayoutId::CollectionValue(CollectionId(1)),
        encoding,
        fields: (0..n)
            .map(|i| LayoutField {
                field_id: FieldId(i as u32),
                wire_tag: i as u32 + 1,
                data_type: field_type(i),
                encoding: field_encoding(kind, i),
            })
            .collect(),
    }
}

pub fn row_values(n: usize, rng: &mut FastRng) -> Vec<ScalarValue> {
    (0..n)
        .map(|i| match i % 4 {
            0 => ScalarValue::Int64(if i == 0 {
                rng.bound(100) as i64
            } else {
                rng.bound(1_000_000) as i64
            }),
            1 => {
                // Strings of 5 bytes (inline view) and 40 bytes (arena copy), alternating.
                let len = if i % 8 == 1 { 5 } else { 40 };
                ScalarValue::String(
                    (0..len)
                        .map(|_| (b'a' + rng.bound(26) as u8) as char)
                        .collect(),
                )
            }
            2 => ScalarValue::Float64(rng.bound(10_000) as f64 * 0.25),
            _ => ScalarValue::Bool(rng.bound(2) == 0),
        })
        .collect()
}

/// Encoded rows of `PAGES * PAGE` documents. A shuffled DFV1 row is encoded through a spec with
/// its fields permuted, so the bytes carry the parts in another order than the declared one.
pub fn make_rows(kind: Kind, n: usize, shuffled: bool, legacy_pct: usize) -> Vec<Vec<u8>> {
    let spec = make_spec(kind, n);
    let mut rng = FastRng::new(0xD0C0_DEC0_DE00 + n as u64);
    (0..PAGES * PAGE)
        .map(|r| {
            if legacy_pct > 0 && r % (100 / legacy_pct) == 0 {
                // A legacy blob: no DFV magic, so the layout misses and the host fallback runs.
                return legacy_blob();
            }
            let vals = row_values(n, &mut rng);
            let mut buf = Vec::with_capacity(n * 24);
            if shuffled {
                let mut perm: Vec<usize> = (0..n).collect();
                for i in (1..n).rev() {
                    perm.swap(i, rng.bound(i + 1));
                }
                let mut s = spec.clone();
                s.fields = perm.iter().map(|&p| spec.fields[p].clone()).collect();
                let nm = names(n);
                s.encoding =
                    LayoutEncoding::DefraDfv1(perm.iter().map(|&p| nm[p].clone()).collect());
                let v: Vec<ScalarValue> = perm.iter().map(|&p| vals[p].clone()).collect();
                LayoutEncoder::encode_row(&s, &v, &mut buf).expect("encode shuffled row");
            } else {
                LayoutEncoder::encode_row(&spec, &vals, &mut buf).expect("encode row");
            }
            buf
        })
        .collect()
}

/// Host fallback for legacy rows: a typed placeholder per wanted field.
pub struct PlaceholderFallback(pub usize);

impl FallbackDecoder for PlaceholderFallback {
    fn decode_fallback(
        &self,
        _layout_id: LayoutId,
        _entry: &RowEntry<'_>,
        wanted: &[FieldId],
    ) -> sagax::Result<Vec<ScalarValue>> {
        Ok(wanted
            .iter()
            .map(|f| match (f.0 as usize % self.0) % 4 {
                0 => ScalarValue::Int64(0),
                1 => ScalarValue::String("legacy".to_owned()),
                2 => ScalarValue::Float64(0.0),
                _ => ScalarValue::Bool(false),
            })
            .collect())
    }
}

/// Bytes of a legacy blob: no `DFV` magic, so the layout misses and the host fallback runs.
pub fn legacy_blob() -> Vec<u8> {
    vec![
        0xA6, 0x61, 0x61, 0x01, 0x61, 0x62, 0x02, 0x61, 0x63, 0x03, 0x61, 0x64,
    ]
}

/// Catalog with one collection (id 1) of `n` fields typed by [`field_type`].
pub fn make_catalog(n: usize) -> MemoryCatalog {
    let mut catalog = MemoryCatalog::new(1);
    catalog.insert_collection(CollectionSchema {
        id: CollectionId(1),
        name: "docs".to_owned(),
        fields: names(n)
            .into_iter()
            .enumerate()
            .map(|(i, name)| FieldSchema {
                id: FieldId(i as u32),
                name,
                data_type: field_type(i),
                nullable: false,
            })
            .collect(),
    });
    catalog
}
