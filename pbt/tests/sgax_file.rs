// Expected behaviour: master plan 2.6 & 6.1 (written .sgax segment records decode back
// identically; a single-edit mangled record never passes its digest check).

use ephyra::{Config, Source};
use sagax::cache::record::EntryRef;
use sagax::cache::sgax_file::SegmentNativeRef;
use sagax::cache::{SegmentHeader, SegmentRecord};
use sagax::jit::{CodeTag, KernelClass};
use sagax_data::native::{FramingKind, InputForm};
use sagax::{
    CollectionId, DataType, Digest32, FieldId, PlanKey, PlanNode, PlanSpec, SGAX_FORMAT_VERSION,
    StandardDialect, encode_plan,
};
use sagax_pbt::{check_source, mangle, sample_catalog};

#[test]
fn prop_sgax_file_record_roundtrip_and_tamper_rejection() {
    let cat = sample_catalog(1);
    let dialect = StandardDialect::new();

    check_source(&Config::default().tests(120), |g: &mut Source| {
        let seg_id = g.int(1u64..=1000);
        let offset = g.int(4096u64..=65536);
        let use_mac = g.bool();
        let use_enc = g.bool();
        let mac_key = if use_mac { Some([5u8; 32]) } else { None };
        let enc_key = if use_enc { Some([11u8; 32]) } else { None };

        let hdr = SegmentHeader {
            format_version: SGAX_FORMAT_VERSION,
            endianness: 0,
            segment_id: seg_id,
            page_size: 4096,
            segment_size: 128 * 1024,
        };
        let hdr_bytes = hdr.encode(mac_key.as_ref());
        let decoded_hdr =
            SegmentHeader::decode(&hdr_bytes, mac_key.as_ref()).map_err(|e| e.to_string())?;
        if decoded_hdr != hdr {
            return Err("header mismatch".to_owned());
        }

        let plan = PlanSpec {
            param_types: vec![DataType::Int64],
            root: PlanNode::Scan {
                collection: CollectionId(1),
                projection: vec![FieldId(0), FieldId(1)],
                reverse: g.bool(),
                include_meta: g.bool(),
            },
        };
        let mut plan_bytes = Vec::new();
        encode_plan(&plan, &mut plan_bytes).map_err(|e| e.to_string())?;
        let mut key_bytes = Vec::new();
        PlanKey::write_into(
            &mut key_bytes,
            1,
            Digest32::ZERO,
            Digest32::ZERO,
            &plan_bytes,
        );
        let prog = sagax::PlanLowerer::lower(&plan, &cat, &dialect).map_err(|e| e.to_string())?;
        let mut bc = Vec::new();
        prog.encode(&mut bc).map_err(|e| e.to_string())?;

        let rec = SegmentRecord {
            segment_id: seg_id,
            record_offset: offset,
            plan_key: PlanKey::from_bytes(&key_bytes),
            plan_bytes: plan_bytes.clone(),
            bytecode_bytes: bc.clone(),
            native: None,
            code_dropped: false,
        };
        let encoded = rec
            .encode(mac_key.as_ref(), enc_key.as_ref())
            .map_err(|e| e.to_string())?;
        let decoded =
            SegmentRecord::decode_at(&encoded, seg_id, offset, mac_key.as_ref(), enc_key.as_ref())
                .map_err(|e| e.to_string())?;

        if decoded.plan_bytes != plan_bytes || decoded.bytecode_bytes != bc {
            return Err("record payload mismatch".to_owned());
        }
        // Wrong offset or wrong segment id must fail even with intact bytes!
        if SegmentRecord::decode_at(
            &encoded,
            seg_id + 1,
            offset,
            mac_key.as_ref(),
            enc_key.as_ref(),
        )
        .is_ok()
        {
            return Err("accepted record with wrong segment_id".to_owned());
        }

        // Single-edit mangle must never pass digest verification.
        let corrupted = mangle(&encoded, g);
        if corrupted != encoded
            && SegmentRecord::decode_at(
                &corrupted,
                seg_id,
                offset,
                mac_key.as_ref(),
                enc_key.as_ref(),
            )
            .is_ok()
        {
            return Err("accepted mangled SegmentRecord".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}

#[test]
fn prop_entry_tables_of_any_size_round_trip_and_a_flipped_byte_never_loads() {
    const FORMS: [InputForm; 5] = [
        InputForm::LentBatch,
        InputForm::RowPage(FramingKind::Dfv1),
        InputForm::RowPage(FramingKind::Tagged),
        InputForm::RowPage(FramingKind::Fixed),
        InputForm::RowPage(FramingKind::Key),
    ];
    check_source(&Config::default().tests(200), |g: &mut Source| {
        let n = g.int(0usize..=64);
        let code_len = g.int(1u32..=1 << 20);
        let entries: Vec<EntryRef> = (0..n)
            .map(|_| EntryRef {
                op_index: g.int(0u16..=u16::MAX),
                class: *g.pick(&KernelClass::ALL),
                form: *g.pick(&FORMS),
                offset: g.int(0u32..=code_len - 1),
            })
            .collect();
        let rec = SegmentRecord {
            segment_id: 7,
            record_offset: 4096,
            plan_key: PlanKey::from_bytes(b"key"),
            plan_bytes: b"plan".to_vec(),
            bytecode_bytes: b"bytecode".to_vec(),
            native: Some(SegmentNativeRef {
                tag: CodeTag::current("opt=speed", "x86_64-unknown-linux-gnu", "avx2"),
                entries: entries.clone(),
                code_offset: 4096,
                code_len,
                code_digest: Digest32::of(b"code"),
            }),
            code_dropped: false,
        };
        let encoded = rec.encode(None, None).map_err(|e| e.to_string())?;
        let decoded = SegmentRecord::decode_at(&encoded, 7, 4096, None, None)
            .map_err(|e| e.to_string())?;
        let native = decoded.native.ok_or("the table was dropped")?;
        if native.entries != entries || native.code_len != code_len || decoded.code_dropped {
            return Err("entry table mismatch".to_owned());
        }
        let corrupted = mangle(&encoded, g);
        if corrupted != encoded && SegmentRecord::decode_at(&corrupted, 7, 4096, None, None).is_ok()
        {
            return Err("accepted a mangled entry table".to_owned());
        }
        Ok(())
    })
    .assert_passed();
}
