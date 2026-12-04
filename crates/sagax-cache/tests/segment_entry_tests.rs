//! A record whose stored entry table cannot be used here loses its code and keeps its bytecode,
//! and never the older records of its segment.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use sagax_cache::{
    CacheConfig, EntryRef, FileOps, OsFileOps, SegmentHeader, SegmentRecord, SegmentStore,
};
use sagax_core::SGAX_FORMAT_VERSION;
use sagax_data::native::{InputForm, KernelClass};
use sagax_jit::CodeTag;
use sagax_plan::PlanKey;

const SEG_SIZE: u64 = 32 * 1024;
const CODE_AT: u64 = 4096;
const CODE_LEN: usize = 16;

fn config(dir: &Path) -> CacheConfig {
    CacheConfig::dir(dir)
        .segment_size(SEG_SIZE as usize)
        .max_bytes(4 * SEG_SIZE)
        .max_memory(1024 * 1024)
        .job_queue_cap(16)
        .build()
        .unwrap()
}

fn record(i: u8, tag: &CodeTag, code_digest: sagax_core::Digest32) -> SegmentRecord {
    SegmentRecord {
        segment_id: 1,
        record_offset: 0,
        plan_key: PlanKey::from_bytes(&[i; 40]),
        plan_bytes: vec![i; 8],
        bytecode_bytes: vec![i; 24],
        native: Some(sagax_cache::sgax_file::SegmentNativeRef {
            tag: tag.clone(),
            entries: vec![EntryRef {
                op_index: 0,
                class: KernelClass::MultiFilter,
                form: InputForm::LentBatch,
                offset: 0,
            }],
            code_offset: CODE_AT,
            code_len: CODE_LEN as u32,
            code_digest,
        }),
        code_dropped: false,
    }
}

/// Rewrite the class byte and the offset of the last entry of an encoded record that holds one
/// entry (the entry ends the body: class, form, offset, then the 36-byte trailer), and its digest
/// (no integrity key).
fn patch_entry(mut enc: Vec<u8>, class: u8, offset: u32) -> Vec<u8> {
    let at = enc.len() - 36 - 4 - 1 - 1;
    enc[at] = class;
    enc[at + 2..at + 6].copy_from_slice(&offset.to_le_bytes());
    let end = enc.len() - 32;
    let digest = sagax_cache::sgax_file::compute_digest(None, &enc[..end]);
    enc[end..].copy_from_slice(digest.as_bytes());
    enc
}

/// A segment of three records, the middle one patched by `patch`; the store reads them back
/// newest first.
fn recover(
    name: &str,
    patch: &dyn Fn(Vec<u8>) -> Vec<u8>,
) -> Vec<sagax_cache::store::RecoveredRecord> {
    let dir = std::env::temp_dir().join(format!("sagax_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tag = CodeTag::current("", "", "");
    let code = [0xC3u8; CODE_LEN];
    let digest = sagax_cache::sgax_file::compute_digest(None, &code);
    let path = dir.join(sagax_cache::segment_filename(1));
    let fops = OsFileOps;
    fops.create_preallocated(&path, SEG_SIZE).unwrap();
    let hdr = SegmentHeader {
        format_version: SGAX_FORMAT_VERSION,
        endianness: 0,
        segment_id: 1,
        page_size: 4096,
        segment_size: SEG_SIZE,
    }
    .encode(None);
    fops.write_at(&path, 0, &hdr).unwrap();
    fops.write_at(&path, CODE_AT, &code).unwrap();
    let mut cursor = SEG_SIZE;
    for i in 0..3u8 {
        let mut rec = record(i, &tag, digest);
        let len = rec.encode(None, None).unwrap().len() as u64;
        rec.record_offset = cursor - len;
        let enc = rec.encode(None, None).unwrap();
        let enc = if i == 1 { patch(enc) } else { enc };
        fops.write_at(&path, rec.record_offset, &enc).unwrap();
        cursor = rec.record_offset;
    }
    fops.sync_file(&path).unwrap();
    let mut store = SegmentStore::open(
        config(&dir),
        Arc::new(OsFileOps),
        sagax_jit::LoadMode::Copied,
        Arc::new(kovan_queue::array_queue::ArrayQueue::new(16)),
        Arc::new(AtomicU64::new(0)),
    )
    .unwrap();
    let mut out = Vec::new();
    while let Some(rec) = store.next_recovered() {
        out.push(rec);
    }
    drop(store);
    let _ = std::fs::remove_dir_all(&dir);
    out
}

#[test]
fn an_entry_offset_outside_the_code_drops_that_records_code_and_no_other_record() {
    let got = recover("bad_offset", &|enc| {
        patch_entry(enc, KernelClass::MultiFilter as u8, CODE_LEN as u32)
    });
    assert_eq!(got.len(), 3, "every record of the segment is recovered");
    let middle = &got[1];
    assert_eq!(middle.record.plan_key.as_bytes(), &[1u8; 40][..]);
    assert!(middle.record.code_dropped);
    assert!(middle.disk_loc.is_none());
    assert_eq!(middle.record.bytecode_bytes, vec![1u8; 24]);
    assert!(got[0].disk_loc.is_some() && got[2].disk_loc.is_some());
}

#[test]
fn a_retired_key_hash_entry_loads_its_record_with_its_bytecode_and_no_code() {
    // Class byte 2 is the retired key hash class.
    let got = recover("retired_class", &|enc| patch_entry(enc, 2, 0));
    assert_eq!(got.len(), 3);
    let middle = &got[1];
    assert!(middle.record.code_dropped);
    assert!(middle.disk_loc.is_none());
    assert_eq!(middle.record.bytecode_bytes, vec![1u8; 24]);
    assert_eq!(middle.record.plan_bytes, vec![1u8; 8]);
    assert!(got[0].disk_loc.is_some() && got[2].disk_loc.is_some());
}
