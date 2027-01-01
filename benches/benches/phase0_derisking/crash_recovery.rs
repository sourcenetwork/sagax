use core::sync::atomic::{AtomicBool, Ordering};
use std::path::Path;
use std::sync::Arc;

use sagax::cache::sgax_file::RECORD_TRAILER_BYTES;
use sagax::cache::{CacheMetrics, FileOps, OsFileOps, QueryCache};
use sagax::jit::JitCompiler;
use sagax::{
    CacheConfig, Engine, NoopNotifier, ParamValue, SagaxError, SegmentHeader, SegmentRecord,
    StandardDialect, UnlimitedLedger,
};
use sagax_benches::{DfvUserDataset, build_user_filter_plan};

use super::dfv_entries;

/// What one E3 check injected, how many of those the record or code digest refused, and how many
/// got through. The middle count shows when a check stops reaching the digest.
#[derive(Default)]
struct Tally {
    faults: usize,
    digest_rejects: usize,
    accepted: usize,
}

impl Tally {
    fn add(&mut self, digest_reject: bool, accepted: bool) {
        self.faults += 1;
        self.digest_rejects += usize::from(digest_reject);
        self.accepted += usize::from(accepted);
    }
}

fn is_digest_mismatch(rec: &sagax::Result<SegmentRecord>) -> bool {
    matches!(rec, Err(SagaxError::CacheCorrupt(m)) if m == "record digest mismatch")
}

/// Notes whether the engine read the range a digest covers.
struct WatchedRead {
    offset: u64,
    len: usize,
    seen: AtomicBool,
}

impl FileOps for WatchedRead {
    fn create_preallocated(&self, path: &Path, size: u64) -> sagax::Result<()> {
        OsFileOps.create_preallocated(path, size)
    }
    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> sagax::Result<()> {
        OsFileOps.write_at(path, offset, data)
    }
    fn sync_file(&self, path: &Path) -> sagax::Result<()> {
        OsFileOps.sync_file(path)
    }
    fn read_at(&self, path: &Path, offset: u64, len: usize) -> sagax::Result<Vec<u8>> {
        if offset == self.offset && len == self.len {
            self.seen.store(true, Ordering::Release);
        }
        OsFileOps.read_at(path, offset, len)
    }
    fn file_len(&self, path: &Path) -> sagax::Result<u64> {
        OsFileOps.file_len(path)
    }
    fn remove_file(&self, path: &Path) -> sagax::Result<()> {
        OsFileOps.remove_file(path)
    }
}

pub(super) fn run_e3() {
    println!("\n=== E3: Crash-Resistant Recovery Fault Injection (Torn/Zeroed/Reordered/Flipped) ===");
    let dir = std::env::temp_dir().join(format!("sagax_e3_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let ds = DfvUserDataset::generate(8);
    let dialect = Arc::new(StandardDialect::new());
    let seg_sz = 256 * 1024;
    let cfg = CacheConfig::dir(&dir)
        .max_bytes(4 * seg_sz as u64)
        .max_memory(4 * 1024 * 1024)
        .segment_size(seg_sz)
        .warm_on_open(true)
        .build()
        .expect("cfg");

    let mut target_seg = None;
    {
        let eng = Engine::builder()
            .catalog(Arc::clone(&ds.catalog) as Arc<dyn sagax::Catalog>)
            .dialect(Arc::clone(&dialect) as Arc<dyn sagax::Dialect>)
            .layouts(Arc::clone(&ds.layouts))
            .cache(cfg.clone())
            .compile_policy(sagax::CompilePolicy::FirstRun)
            .build()
            .expect("eng");
        let mut ws = eng.workspace();
        let p = build_user_filter_plan(0, 1, 2);
        let _ = eng.prepare(&mut ws, &p).expect("prep");
        while eng.run_job() {}
        let prepared = eng.prepare(&mut ws, &p).expect("prep2");
        let mut run = prepared.start(&ws, &[ParamValue::Int64(10), ParamValue::Float64(1.0), ParamValue::String("US")]).expect("start");
        // A plan asks for native code only after a run that filtered at least one row.
        sagax_benches::drive_dfv_pages(&mut run, &dfv_entries(&ds), 1024);
        while eng.run_job() {}
    }
    for e in std::fs::read_dir(&dir).expect("readdir") {
        let p = e.expect("ent").path();
        if p.extension().and_then(|s| s.to_str()) == Some("sgax") {
            target_seg = Some(p);
        }
    }
    let seg_path = target_seg.expect("segment file written");
    let orig_bytes = std::fs::read(&seg_path).expect("read seg");
    // The trailer is the body length, then the digest.
    let len_at = orig_bytes.len() - RECORD_TRAILER_BYTES;
    let body_len = u32::from_le_bytes(orig_bytes[len_at..len_at + 4].try_into().expect("u32"));
    let rec_len = body_len as usize + RECORD_TRAILER_BYTES;
    let rec_start = orig_bytes.len() - rec_len;
    let decode =
        |bytes: &[u8], at: usize| SegmentRecord::decode_at(bytes, 1, at as u64, None, None);

    // A) Torn writes: the record zeroed from each cut to its end, then the same with the length
    // field kept, because a zeroed length stops the walk before the decoder.
    let mut zeroed = Tally::default();
    // The length-kept cuts again on their own: they are the ones that must all reach the digest.
    let mut length_kept = Tally::default();
    for cut in (rec_start..orig_bytes.len())
        .step_by((rec_len / 64).max(1))
        // Zeroing bytes that are all zero already is no damage.
        .filter(|&cut| orig_bytes[cut..].iter().any(|&b| b != 0))
    {
        // With no nonzero length byte cut, keeping the length would give the same file again.
        let len_zeroed = (cut.max(len_at)..len_at + 4).any(|i| orig_bytes[i] != 0);
        for keep_len in [false, true] {
            if keep_len && !len_zeroed {
                continue;
            }
            let mut corrupted = orig_bytes.clone();
            corrupted[cut..].fill(0);
            if keep_len {
                corrupted[len_at..len_at + 4].copy_from_slice(&orig_bytes[len_at..len_at + 4]);
            }
            let mut mismatch = false;
            let mut accepted = false;
            if let Ok(hdr) = SegmentHeader::decode(&corrupted[..64], None) {
                let mut cur = corrupted.len();
                while cur > hdr.page_size as usize + RECORD_TRAILER_BYTES {
                    let trailer = cur - RECORD_TRAILER_BYTES;
                    let b_len = u32::from_le_bytes(
                        corrupted[trailer..trailer + 4].try_into().expect("u32"),
                    ) as usize;
                    if b_len == 0 || b_len > trailer - hdr.page_size as usize {
                        break;
                    }
                    let rs = trailer - b_len;
                    let rec = decode(&corrupted[rs..cur], rs);
                    mismatch |= is_digest_mismatch(&rec);
                    accepted |= rec.is_ok();
                    cur = rs;
                }
            }
            zeroed.add(mismatch, accepted);
            if keep_len {
                length_kept.add(mismatch, accepted);
            }
        }
    }

    // B) Bit-flips in the segment header and in the record body and trailer.
    let mut flips = Tally::default();
    for pos in (0..64).chain((rec_start..orig_bytes.len()).step_by((rec_len / 128).max(1))) {
        let mut flipped = orig_bytes.clone();
        flipped[pos] ^= 0x01;
        if SegmentHeader::decode(&flipped[..64], None).is_err() {
            flips.add(false, false);
            continue;
        }
        let rec = decode(&flipped[rec_start..], rec_start);
        flips.add(is_digest_mismatch(&rec), rec.is_ok());
    }

    // C) A misplaced record: the same bytes 8 bytes nearer the front, so only the stored offset
    // disagrees.
    let mut moved = Tally::default();
    {
        let mut reordered = orig_bytes.clone();
        let moved_start = rec_start - 8;
        reordered.copy_within(rec_start.., moved_start);
        let rec = decode(&reordered[moved_start..moved_start + rec_len], moved_start);
        moved.add(is_digest_mismatch(&rec), rec.is_ok());
    }

    // D and E go through the engine, each file recovered from its own directory. `watch` is the
    // range whose digest the engine has to get as far as reading.
    let recover = |name: &str,
                   bytes: &[u8],
                   compiler: Option<&JitCompiler>,
                   watch: (u64, usize)|
     -> (CacheMetrics, bool) {
        let sub = dir.join(name);
        std::fs::create_dir_all(&sub).expect("mkdir");
        std::fs::write(sub.join(format!("{:016x}.sgax", 1)), bytes).expect("write seg");
        let rec_cfg = CacheConfig::dir(&sub)
            .max_bytes(4 * seg_sz as u64)
            .max_memory(4 * 1024 * 1024)
            .segment_size(seg_sz)
            .warm_on_open(true)
            .build()
            .expect("rec cfg");
        let watch = Arc::new(WatchedRead {
            offset: watch.0,
            len: watch.1,
            seen: AtomicBool::new(false),
        });
        let qc = QueryCache::open(
            rec_cfg,
            Arc::new(UnlimitedLedger::new()),
            Arc::new(NoopNotifier),
            Some(Arc::clone(&watch) as Arc<dyn FileOps>),
        )
        .expect("recover");
        let dialect = Arc::clone(&dialect) as Arc<dyn sagax::Dialect>;
        // A record is only taken back under the catalog and layouts it was made with.
        let version = sagax::Catalog::version(&*ds.catalog);
        while qc.run_job(compiler, version, &dialect, &ds.layouts) {}
        (qc.metrics(), watch.seen.load(Ordering::Acquire))
    };

    // D) Damaged record: the intact segment gives its record back, a damaged one does not.
    let record = (rec_start as u64, rec_len);
    let (control, read) = recover("control", &orig_bytes, None, record);
    assert!(
        read && control.index_len == 1,
        "the intact segment must be recovered, or the damaged ones prove nothing"
    );
    let mut damaged = Tally::default();
    // An intact trailer takes a torn body to the digest; a tear through the trailer stops at the
    // length.
    let mid = rec_start + rec_len / 2;
    let mut torn_body = orig_bytes.clone();
    torn_body[mid..len_at].fill(0xAA);
    let mut torn_tail = orig_bytes.clone();
    torn_tail[mid..].fill(0xAA);
    // The last digest byte alone: the body still parses, so only the digest can refuse it.
    let mut bad_digest = orig_bytes.clone();
    *bad_digest.last_mut().expect("bytes") ^= 1;
    for (name, bytes) in [
        ("torn_body", torn_body),
        ("torn_tail", torn_tail),
        ("bad_digest", bad_digest),
    ] {
        let (metrics, read) = recover(name, &bytes, None, record);
        damaged.add(
            read && is_digest_mismatch(&decode(&bytes[rec_start..], rec_start)),
            metrics.index_len != 0,
        );
    }

    // E) A flipped code byte: the record is still taken back, but the engine's digest check must
    // keep the code from loading.
    let comp = JitCompiler::new().expect("jit");
    let native = decode(&orig_bytes[rec_start..], rec_start)
        .expect("orig dec")
        .native
        .expect("orig native");
    let code = (native.code_offset, native.code_len as usize);
    let (control, read) = recover("code_control", &orig_bytes, Some(&comp), code);
    assert!(
        read && control.disk_verifications == 1,
        "the intact code must load, or the flipped one proves nothing"
    );
    let mut bad_code = orig_bytes.clone();
    bad_code[native.code_offset as usize] ^= 0x01;
    let (metrics, read) = recover("code_flip", &bad_code, Some(&comp), code);
    assert_eq!(
        metrics.index_len, 1,
        "the record with flipped code must still be recovered"
    );
    let mut code_flip = Tally::default();
    code_flip.add(
        read && metrics.disk_verifications == 0,
        metrics.disk_verifications != 0,
    );

    let (mut faults_tested, mut accepted_bad) = (0, 0);
    for (check, t) in [
        ("A zeroed tail", &zeroed),
        ("B bit flips", &flips),
        ("C misplaced record", &moved),
        ("D damaged record, engine recovery", &damaged),
        ("E flipped code byte, engine load", &code_flip),
    ] {
        println!(
            "E3 {check}: faults={} digest_mismatch={} accepted={}",
            t.faults, t.digest_rejects, t.accepted
        );
        faults_tested += t.faults;
        accepted_bad += t.accepted;
    }
    println!(
        "E3 total injected faults tested: {faults_tested}, accepted corrupted records: {accepted_bad}"
    );
    assert_eq!(
        accepted_bad, 0,
        "E3 KILL CRITERION FAILED: corrupted record accepted"
    );
    assert!(
        length_kept.faults > 0 && length_kept.digest_rejects == length_kept.faults,
        "E3 A: {} of {} cuts with the length kept reach the digest check",
        length_kept.digest_rejects,
        length_kept.faults
    );
    for (check, t) in [
        ("A", &zeroed),
        ("B", &flips),
        ("D", &damaged),
        ("E", &code_flip),
    ] {
        assert!(
            t.digest_rejects > 0,
            "E3 {check} no longer reaches the digest check"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
