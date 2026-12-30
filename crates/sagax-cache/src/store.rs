//! `.sgax` segment storage engine: pre-allocated segment creation, batch writes,
//! single-VMA virtual reservations, crash-safe backward recovery, and carry-over eviction.

use core::sync::atomic::{AtomicU64, Ordering};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};

use sagax_core::{Digest32, Ledger, Result, SGAX_FORMAT_VERSION, SagaxError};
use sagax_jit::loader::os_page_size;
use sagax_jit::{ExecutableMapping, LoadMode, SegmentReservation};

use crate::config::CacheConfig;
use crate::record::{
    DiskCodeLoc, LoadedKernel, PlanCode, PlanRecord, ReleaseQueue, SegmentDiskRetirement,
    SegmentMapping,
};
use crate::sgax_file::{
    DirLock, FileOps, RECORD_TRAILER_BYTES, SegmentHeader, SegmentRecord, compute_digest,
    parse_segment_filename, segment_filename,
};

/// Active writable `.sgax` segment tracking forward code cursor and backward record cursor.
#[derive(Debug)]
struct ActiveSegment {
    id: u64,
    path: PathBuf,
    code_cursor: u64,
    record_cursor: u64,
    mappings: Vec<Arc<SegmentMapping>>,
    mapped_by_offset: HashMap<(u64, usize), Weak<SegmentMapping>>,
    records_written: Vec<Arc<PlanRecord>>,
    reservation: Option<Arc<SegmentReservation>>,
    disk_retirement: Arc<SegmentDiskRetirement>,
}

/// Sealed read-only `.sgax` segment awaiting eviction when disk cap is reached.
#[derive(Debug)]
struct SealedSegment {
    id: u64,
    path: PathBuf,
    /// Format version of the segment's header: its records are read as that version.
    format_version: u32,
    size: u64,
    mappings: Vec<Arc<SegmentMapping>>,
    mapped_by_offset: HashMap<(u64, usize), Weak<SegmentMapping>>,
    records: Vec<Arc<PlanRecord>>,
    reservation: Option<Arc<SegmentReservation>>,
    disk_retirement: Arc<SegmentDiskRetirement>,
}

/// Recovered record read from disk during startup scan.
#[derive(Debug)]
pub struct RecoveredRecord {
    /// Segment record payload.
    pub record: SegmentRecord,
    /// Optional disk native code location (not yet verified/mapped unless `warm_on_open`).
    pub disk_loc: Option<DiskCodeLoc>,
}

/// Extracted hot entry saved prior to segment unlink for carry-over into the next segment.
struct CarryOverItem {
    record: Arc<PlanRecord>,
    kernel: PlanCode,
}

/// Disk segment manager owned exclusively by background jobs.
pub struct SegmentStore {
    dir: PathBuf,
    _lock: DirLock,
    config: CacheConfig,
    file_ops: Arc<dyn FileOps>,
    load_mode: LoadMode,
    release_queue: Arc<ReleaseQueue>,
    allocated_bytes: Arc<AtomicU64>,
    active: Option<ActiveSegment>,
    sealed: Vec<SealedSegment>,
    next_seg_id: u64,
    stray_files: u64,
    evicted_segments: u64,
    carried_over_records: u64,
    page_size: u64,
    /// Ids of the sealed segments whose records recovery has not read yet; the newest is last.
    to_recover: Vec<u64>,
    /// The records of the segment recovery read last, newest last: at most one segment's worth.
    recovering: Vec<RecoveredRecord>,
}

/// Read the intact records of one sealed segment, walking backward from its end until the first
/// corrupt or zeroed record: newest first.
fn read_segment_records(
    file_ops: &dyn FileOps,
    config: &CacheConfig,
    seg_id: u64,
    format_version: u32,
    path: &Path,
    len: u64,
    page_size: u64,
) -> Vec<RecoveredRecord> {
    let mut recovered = Vec::new();
    let mut cursor = len;
    while cursor > page_size + RECORD_TRAILER_BYTES as u64 {
        let trailer_off = cursor - RECORD_TRAILER_BYTES as u64;
        let Ok(trailer) = file_ops.read_at(path, trailer_off, RECORD_TRAILER_BYTES) else {
            break;
        };
        let body_len = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]) as u64;
        if body_len == 0 || body_len > cursor - page_size {
            break;
        }
        let rec_start = trailer_off - body_len;
        let total_rec_len = (body_len + RECORD_TRAILER_BYTES as u64) as usize;
        let Ok(rec_slice) = file_ops.read_at(path, rec_start, total_rec_len) else {
            break;
        };
        match SegmentRecord::decode_at_version(
            &rec_slice,
            format_version,
            seg_id,
            rec_start,
            config.integrity_key.as_ref(),
            config.plan_encryption_key.as_ref(),
        ) {
            Ok(rec) => {
                let disk_loc = rec.native.as_ref().map(|n| DiskCodeLoc {
                    segment_id: seg_id,
                    code_offset: n.code_offset,
                    code_len: n.code_len as usize,
                    code_digest: n.code_digest,
                    code_tag: n.tag.clone(),
                    entries: n.entries.clone().into_boxed_slice(),
                    verified: false,
                });
                recovered.push(RecoveredRecord {
                    record: rec,
                    disk_loc,
                });
                cursor = rec_start;
            }
            Err(_) => break,
        }
    }
    recovered
}

impl SegmentStore {
    /// Open and lock `config.dir` and list its `.sgax` segments, checking each header. The records
    /// of a segment are read later, one segment at a time, by [`SegmentStore::next_recovered`].
    pub fn open(
        config: CacheConfig,
        file_ops: Arc<dyn FileOps>,
        load_mode: LoadMode,
        release_queue: Arc<ReleaseQueue>,
        allocated_bytes: Arc<AtomicU64>,
    ) -> Result<Self> {
        let dir = config
            .dir
            .clone()
            .ok_or_else(|| SagaxError::InvalidCacheConfig("missing directory".to_owned()))?;
        let lock = DirLock::acquire(&dir)?;
        let page_size = u64::from(os_page_size()).max(4096);

        let mut seg_files: Vec<(u64, PathBuf)> = Vec::new();
        let mut stray_files = 0u64;

        for entry in std::fs::read_dir(&dir).map_err(|e| SagaxError::CacheIo(e.to_string()))? {
            let entry = entry.map_err(|e| SagaxError::CacheIo(e.to_string()))?;
            let path = entry.path();
            let Some(fname) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if fname == ".sgax.lock" || fname.starts_with(".sgax_probe.") {
                continue;
            }
            if let Some(seg_id) = parse_segment_filename(fname) {
                seg_files.push((seg_id, path));
            } else {
                // Never delete unrecognized user/stray files; count metric cleanly.
                stray_files += 1;
            }
        }

        // Scan newest segments first so newest records enter the index first.
        seg_files.sort_by_key(|a| std::cmp::Reverse(a.0));
        let max_id = seg_files.first().map_or(0, |(id, _)| *id);

        let mut sealed = Vec::new();
        let mut total_disk = 0u64;

        for (seg_id, path) in seg_files {
            let Ok(len) = file_ops.file_len(&path) else {
                continue;
            };
            if len < page_size {
                let _ = file_ops.remove_file(&path);
                continue;
            }
            let Ok(hdr_bytes) = file_ops.read_at(&path, 0, 64) else {
                let _ = file_ops.remove_file(&path);
                continue;
            };
            let Ok(hdr) = SegmentHeader::decode(&hdr_bytes, config.integrity_key.as_ref()) else {
                let _ = file_ops.remove_file(&path);
                continue;
            };
            if hdr.segment_id != seg_id || hdr.segment_size != len {
                let _ = file_ops.remove_file(&path);
                continue;
            }
            total_disk += len;

            let reservation = if load_mode == LoadMode::FromFile && len > page_size {
                SegmentReservation::reserve((len - page_size) as usize)
                    .ok()
                    .map(Arc::new)
            } else {
                None
            };
            sealed.push(SealedSegment {
                id: seg_id,
                path,
                format_version: hdr.format_version,
                size: len,
                mappings: Vec::new(),
                mapped_by_offset: HashMap::new(),
                records: Vec::new(),
                reservation,
                disk_retirement: Arc::new(SegmentDiskRetirement::new(Arc::clone(&allocated_bytes))),
            });
        }

        // `sealed` is newest-first here; recovery pops the newest from the end of its list.
        let to_recover: Vec<u64> = sealed.iter().rev().map(|s| s.id).collect();
        // Order `sealed` oldest-first for FIFO eviction.
        sealed.reverse();
        allocated_bytes.store(total_disk, Ordering::Release);

        Ok(Self {
            dir,
            _lock: lock,
            config,
            file_ops,
            load_mode,
            release_queue,
            allocated_bytes,
            active: None,
            sealed,
            next_seg_id: max_id + 1,
            stray_files,
            evicted_segments: 0,
            carried_over_records: 0,
            page_size,
            to_recover,
            recovering: Vec::new(),
        })
    }

    /// The next recovered record, newest segment first and newest record first within a segment.
    /// When the segment last read is used up, this reads the next one (one segment's records, never
    /// the whole store); a segment eviction removed before its turn is skipped.
    pub fn next_recovered(&mut self) -> Option<RecoveredRecord> {
        loop {
            if let Some(rec) = self.recovering.pop() {
                return Some(rec);
            }
            let id = self.to_recover.pop()?;
            let Some(seg) = self.sealed.iter().find(|s| s.id == id) else {
                continue;
            };
            let mut records = read_segment_records(
                &*self.file_ops,
                &self.config,
                id,
                seg.format_version,
                &seg.path,
                seg.size,
                self.page_size,
            );
            // Read newest-first; `pop` takes from the end.
            records.reverse();
            self.recovering = records;
        }
    }

    /// Records read from the segment recovery is in, not yet handed out.
    pub fn recovering_len(&self) -> usize {
        self.recovering.len()
    }

    /// Register a recovered `PlanRecord` onto its owning sealed segment for clean eviction tracking.
    pub fn register_recovered_record(&mut self, seg_id: u64, rec: Arc<PlanRecord>) {
        if let Some(seg) = self.sealed.iter_mut().find(|s| s.id == seg_id) {
            seg.records.push(rec);
        }
    }

    /// Number of unrecognized non-`.sgax` files found in the cache directory at startup.
    pub fn stray_files(&self) -> u64 {
        self.stray_files
    }

    /// Total segments evicted since open.
    pub fn evicted_segments(&self) -> u64 {
        self.evicted_segments
    }

    /// Total hot records carried forward across segment evictions.
    pub fn carried_over_records(&self) -> u64 {
        self.carried_over_records
    }

    /// Load and verify a kernel from `loc` on disk, mapping or copying it into executable memory.
    /// Reuses any live mapping already created for `(loc.segment_id, loc.code_offset, loc.code_len)`
    /// so duplicate verification never issues overlapping `MAP_FIXED` over live executable pages.
    pub fn load_from_disk(
        &mut self,
        loc: &DiskCodeLoc,
        ledger: &Arc<dyn Ledger>,
    ) -> Result<LoadedKernel> {
        let path = self.dir.join(segment_filename(loc.segment_id));
        self.file_ops.sync_file(&path)?;
        let code_bytes = self
            .file_ops
            .read_at(&path, loc.code_offset, loc.code_len)?;
        let actual_digest = compute_digest(self.config.integrity_key.as_ref(), &code_bytes);
        if actual_digest != loc.code_digest {
            return Err(SagaxError::CacheCorrupt(
                "persisted native code digest mismatch".to_owned(),
            ));
        }

        let offset_key = (loc.code_offset, loc.code_len);
        let existing = self
            .sealed
            .iter()
            .find(|s| s.id == loc.segment_id)
            .and_then(|s| s.mapped_by_offset.get(&offset_key).and_then(Weak::upgrade))
            .or_else(|| {
                self.active
                    .as_ref()
                    .filter(|a| a.id == loc.segment_id)
                    .and_then(|a| a.mapped_by_offset.get(&offset_key).and_then(Weak::upgrade))
            });
        let mapping = if let Some(reused) = existing {
            reused
        } else {
            let (reservation, disk_retirement) = self
                .sealed
                .iter()
                .find(|s| s.id == loc.segment_id)
                .map(|s| (s.reservation.as_ref(), Some(Arc::clone(&s.disk_retirement))))
                .or_else(|| {
                    self.active
                        .as_ref()
                        .filter(|a| a.id == loc.segment_id)
                        .map(|a| (a.reservation.as_ref(), Some(Arc::clone(&a.disk_retirement))))
                })
                .unwrap_or((None, None));
            let created = self.map_or_copy_code(
                &path,
                loc.segment_id,
                loc.code_offset,
                &code_bytes,
                reservation,
                disk_retirement,
                ledger,
            )?;

            if let Some(seg) = self.sealed.iter_mut().find(|s| s.id == loc.segment_id) {
                seg.mappings.push(Arc::clone(&created));
                seg.mapped_by_offset
                    .insert(offset_key, Arc::downgrade(&created));
            } else if let Some(act) = &mut self.active
                && act.id == loc.segment_id
            {
                act.mappings.push(Arc::clone(&created));
                act.mapped_by_offset
                    .insert(offset_key, Arc::downgrade(&created));
            }
            created
        };

        Ok(LoadedKernel::new(
            mapping,
            loc.code_len,
            loc.code_tag.clone(),
            loc.entries.clone(),
        ))
    }

    /// Persist a batch of newly compiled kernels + their records into `.sgax` segments,
    /// syncing once per segment touched and returning loaded kernels.
    pub fn write_batch(
        &mut self,
        batch: &[(Arc<PlanRecord>, PlanCode)],
        ledger: &Arc<dyn Ledger>,
        live_keys: &dyn Fn(&[u8]) -> bool,
    ) -> Result<Vec<(Arc<PlanRecord>, LoadedKernel)>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let mut results = Vec::with_capacity(batch.len());
        let mut touched_paths: HashSet<PathBuf> = HashSet::new();
        for (rec, kernel) in batch {
            let (path, loaded) = self.write_single_no_sync(rec, kernel, ledger, live_keys)?;
            touched_paths.insert(path);
            results.push((Arc::clone(rec), loaded));
        }
        for path in touched_paths {
            self.file_ops.sync_file(&path)?;
        }
        Ok(results)
    }

    fn write_single_no_sync(
        &mut self,
        rec: &Arc<PlanRecord>,
        kernel: &PlanCode,
        ledger: &Arc<dyn Ledger>,
        live_keys: &dyn Fn(&[u8]) -> bool,
    ) -> Result<(PathBuf, LoadedKernel)> {
        let mut bc_bytes = Vec::new();
        rec.program.encode(&mut bc_bytes)?;
        let code_aligned = align_up_u64(kernel.code.len() as u64, self.page_size);
        let code_digest = compute_digest(self.config.integrity_key.as_ref(), &kernel.code);

        let dummy_rec = segment_record(rec, bc_bytes.clone(), 0, 0, kernel, 0, code_digest);
        let estimated_rec_len = dummy_rec
            .encode(
                self.config.integrity_key.as_ref(),
                self.config.plan_encryption_key.as_ref(),
            )?
            .len() as u64;

        let carry_items = self.ensure_space(code_aligned + estimated_rec_len, live_keys)?;
        if !carry_items.is_empty() {
            for item in carry_items {
                let carried = self
                    .write_raw_into_active(&item.record, &item.kernel, ledger)
                    .and_then(|(_, lk)| item.record.publish_kernel(lk));
                if carried.is_ok() {
                    self.carried_over_records += 1;
                }
            }
        }
        // Re-check active segment space after carry-over writes.
        let still_fits = self
            .active
            .as_ref()
            .is_some_and(|a| a.code_cursor + code_aligned + estimated_rec_len <= a.record_cursor);
        if !still_fits {
            let _ = self.ensure_space(code_aligned + estimated_rec_len, live_keys)?;
        }

        let (path, loaded) = self.write_raw_into_active(rec, kernel, ledger)?;
        Ok((path, loaded))
    }

    fn write_raw_into_active(
        &mut self,
        rec: &Arc<PlanRecord>,
        kernel: &PlanCode,
        ledger: &Arc<dyn Ledger>,
    ) -> Result<(PathBuf, LoadedKernel)> {
        let mut bc_bytes = Vec::new();
        rec.program.encode(&mut bc_bytes)?;
        let code_aligned = align_up_u64(kernel.code.len() as u64, self.page_size);
        let code_digest = compute_digest(self.config.integrity_key.as_ref(), &kernel.code);

        let dummy_rec = segment_record(rec, bc_bytes.clone(), 0, 0, kernel, 0, code_digest);
        let rec_len = dummy_rec
            .encode(
                self.config.integrity_key.as_ref(),
                self.config.plan_encryption_key.as_ref(),
            )?
            .len() as u64;

        let act = self
            .active
            .as_mut()
            .ok_or_else(|| SagaxError::CacheIo("no active segment".to_owned()))?;
        if act.code_cursor + code_aligned + rec_len > act.record_cursor {
            return Err(SagaxError::CacheIo(
                "record does not fit inside active segment".to_owned(),
            ));
        }

        let code_offset = act.code_cursor;
        let rec_offset = act.record_cursor - rec_len;
        let seg_id = act.id;
        let path = act.path.clone();

        let mut padded_code = vec![0u8; code_aligned as usize];
        padded_code[..kernel.code.len()].copy_from_slice(&kernel.code);

        let real_rec = segment_record(
            rec,
            bc_bytes,
            seg_id,
            rec_offset,
            kernel,
            code_offset,
            code_digest,
        );
        let rec_bytes = real_rec.encode(
            self.config.integrity_key.as_ref(),
            self.config.plan_encryption_key.as_ref(),
        )?;

        self.file_ops.write_at(&path, code_offset, &padded_code)?;
        self.file_ops.write_at(&path, rec_offset, &rec_bytes)?;

        act.code_cursor += code_aligned;
        act.record_cursor = rec_offset;
        act.records_written.push(Arc::clone(rec));

        let loc = DiskCodeLoc {
            segment_id: seg_id,
            code_offset,
            code_len: kernel.code.len(),
            code_digest,
            code_tag: kernel.tag.clone(),
            entries: kernel.entries.clone(),
            verified: true,
        };
        rec.disk_loc.store_some(loc);

        let disk_retirement = self.active.as_ref().map(|a| Arc::clone(&a.disk_retirement));
        let mapping = self.map_or_copy_code(
            &path,
            seg_id,
            code_offset,
            &kernel.code,
            self.active.as_ref().and_then(|a| a.reservation.as_ref()),
            disk_retirement,
            ledger,
        )?;
        if let Some(a) = &mut self.active {
            a.mappings.push(Arc::clone(&mapping));
            a.mapped_by_offset
                .insert((code_offset, kernel.code.len()), Arc::downgrade(&mapping));
        }

        Ok((
            path,
            LoadedKernel::new(
                mapping,
                kernel.code.len(),
                kernel.tag.clone(),
                kernel.entries.clone(),
            ),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn map_or_copy_code(
        &self,
        path: &PathBuf,
        seg_id: u64,
        code_offset: u64,
        code_bytes: &[u8],
        reservation: Option<&Arc<SegmentReservation>>,
        disk_retirement: Option<Arc<SegmentDiskRetirement>>,
        ledger: &Arc<dyn Ledger>,
    ) -> Result<Arc<SegmentMapping>> {
        match self.load_mode {
            LoadMode::FromFile => {
                let ro = File::open(path).map_err(|e| SagaxError::CacheIo(e.to_string()))?;
                let map = match reservation {
                    Some(res) if code_offset >= self.page_size => {
                        let res_off = (code_offset - self.page_size) as usize;
                        match res.map_readonly_file_at(
                            &ro,
                            code_offset,
                            res_off,
                            code_bytes.len(),
                            self.config.lock_memory,
                        ) {
                            Ok(m) => m,
                            Err(_) => ExecutableMapping::from_readonly_file_with_lock(
                                &ro,
                                code_offset,
                                code_bytes.len(),
                                self.config.lock_memory,
                            )?,
                        }
                    }
                    _ => ExecutableMapping::from_readonly_file_with_lock(
                        &ro,
                        code_offset,
                        code_bytes.len(),
                        self.config.lock_memory,
                    )?,
                };
                Ok(Arc::new(SegmentMapping::new(
                    map,
                    seg_id,
                    disk_retirement,
                    Arc::clone(&self.release_queue),
                )))
            }
            LoadMode::Copied => {
                let aligned = align_up_u64(code_bytes.len() as u64, self.page_size) as usize;
                ledger.try_reserve(aligned)?;
                let map = match ExecutableMapping::from_copied_bytes_with_lock(
                    code_bytes,
                    self.config.lock_memory,
                ) {
                    Ok(m) => m,
                    Err(e) => {
                        ledger.release(aligned);
                        return Err(e);
                    }
                };
                Ok(Arc::new(SegmentMapping::new_with_copied(
                    map,
                    0,
                    aligned,
                    Arc::clone(ledger),
                    Arc::clone(&self.release_queue),
                )))
            }
            LoadMode::InterpreterOnly => Err(SagaxError::Unsupported(
                "executable loading disabled".to_owned(),
            )),
        }
    }

    fn ensure_space(
        &mut self,
        needed: u64,
        live_keys: &dyn Fn(&[u8]) -> bool,
    ) -> Result<Vec<CarryOverItem>> {
        let fits = self
            .active
            .as_ref()
            .is_some_and(|a| a.code_cursor + needed <= a.record_cursor);
        if fits {
            return Ok(Vec::new());
        }
        if let Some(old_act) = self.active.take() {
            let _ = self.file_ops.sync_file(&old_act.path);
            self.sealed.push(SealedSegment {
                id: old_act.id,
                path: old_act.path,
                format_version: SGAX_FORMAT_VERSION,
                size: self.config.segment_size as u64,
                mappings: old_act.mappings,
                mapped_by_offset: old_act.mapped_by_offset,
                records: old_act.records_written,
                reservation: old_act.reservation,
                disk_retirement: old_act.disk_retirement,
            });
        }

        let seg_size = self.config.segment_size as u64;
        let mut carried = Vec::new();
        while self.allocated_bytes.load(Ordering::Acquire) + seg_size > self.config.max_bytes {
            let extra = self.evict_oldest_segment(seg_size / 2, live_keys)?;
            carried.extend(extra);
        }

        let seg_id = self.next_seg_id;
        self.next_seg_id += 1;
        let path = self.dir.join(segment_filename(seg_id));
        self.file_ops.create_preallocated(&path, seg_size)?;
        let hdr = SegmentHeader {
            format_version: SGAX_FORMAT_VERSION,
            endianness: 0,
            segment_id: seg_id,
            page_size: self.page_size as u32,
            segment_size: seg_size,
        };
        let hdr_bytes = hdr.encode(self.config.integrity_key.as_ref());
        self.file_ops.write_at(&path, 0, &hdr_bytes)?;
        self.file_ops.sync_file(&path)?;
        self.allocated_bytes.fetch_add(seg_size, Ordering::AcqRel);

        let reservation = if self.load_mode == LoadMode::FromFile && seg_size > self.page_size {
            SegmentReservation::reserve((seg_size - self.page_size) as usize)
                .ok()
                .map(Arc::new)
        } else {
            None
        };
        self.active = Some(ActiveSegment {
            id: seg_id,
            path,
            code_cursor: self.page_size,
            record_cursor: seg_size,
            mappings: Vec::new(),
            mapped_by_offset: HashMap::new(),
            records_written: Vec::new(),
            reservation,
            disk_retirement: Arc::new(SegmentDiskRetirement::new(Arc::clone(
                &self.allocated_bytes,
            ))),
        });
        Ok(carried)
    }

    /// Evict the oldest sealed segment, saving up to `carry_budget_bytes` of hottest live
    /// records into memory first so they are carried forward into the new segment.
    fn evict_oldest_segment(
        &mut self,
        carry_budget_bytes: u64,
        live_keys: &dyn Fn(&[u8]) -> bool,
    ) -> Result<Vec<CarryOverItem>> {
        if self.sealed.is_empty() {
            return Err(SagaxError::CacheIo(
                "disk cap reached with no sealed segment to evict".to_owned(),
            ));
        }
        let oldest = self.sealed.remove(0);

        // Identify hottest live records inside `oldest` worth carrying forward.
        let mut hot_candidates: Vec<(u64, Arc<PlanRecord>, DiskCodeLoc)> = Vec::new();
        for rec in &oldest.records {
            if !live_keys(rec.key.as_bytes()) {
                continue;
            }
            if let Some(loc_g) = rec.disk_loc.load()
                && loc_g.segment_id == oldest.id
            {
                let uses = rec.counts.use_count.load(Ordering::Relaxed);
                if uses > 0 {
                    hot_candidates.push((uses, Arc::clone(rec), (*loc_g).clone()));
                }
            }
        }
        hot_candidates.sort_by_key(|a| std::cmp::Reverse(a.0));

        let mut carried = Vec::new();
        let mut used_carry = 0u64;
        for (_, rec, loc) in hot_candidates {
            let aligned = align_up_u64(loc.code_len as u64, self.page_size);
            let est = aligned + rec.plan_bytes.len() as u64 + 128;
            if used_carry + est > carry_budget_bytes {
                continue;
            }
            if let Ok(code) = self
                .file_ops
                .read_at(&oldest.path, loc.code_offset, loc.code_len)
            {
                let digest = compute_digest(self.config.integrity_key.as_ref(), &code);
                if digest == loc.code_digest {
                    carried.push(CarryOverItem {
                        record: rec,
                        kernel: PlanCode {
                            tag: loc.code_tag,
                            code,
                            entries: loc.entries,
                        },
                    });
                    used_carry += est;
                }
            }
        }

        for rec in &oldest.records {
            let should_clear = rec
                .native_slot
                .load()
                .is_some_and(|k| oldest.mappings.iter().any(|m| Arc::ptr_eq(m, &k.mapping)));
            if should_clear {
                rec.native_slot.store_none();
                rec.clear_disk_loc();
                rec.release_compile_claim();
            }
        }
        let _ = self.file_ops.remove_file(&oldest.path);
        // Every file-backed mapping of `oldest` shares `oldest.disk_retirement` (and its
        // `Arc<SegmentReservation>`). Marking the segment unlinked here subtracts `oldest.size`
        // from `allocated_bytes` immediately, even while mappings of the old segment are still
        // draining through kovan, so a full cache can evict one segment and take the next write.
        oldest.disk_retirement.mark_unlinked(oldest.size);
        self.evicted_segments += 1;
        Ok(carried)
    }
}

/// The segment record that stores `rec` with the code of `kernel` written at `code_offset` of
/// segment `seg_id`, the record itself at `record_offset`.
fn segment_record(
    rec: &PlanRecord,
    bytecode_bytes: Vec<u8>,
    seg_id: u64,
    record_offset: u64,
    kernel: &PlanCode,
    code_offset: u64,
    code_digest: Digest32,
) -> SegmentRecord {
    SegmentRecord {
        segment_id: seg_id,
        record_offset,
        plan_key: rec.key.clone(),
        plan_bytes: rec.plan_bytes.to_vec(),
        bytecode_bytes,
        native: Some(crate::sgax_file::SegmentNativeRef {
            tag: kernel.tag.clone(),
            entries: kernel.entries.to_vec(),
            code_offset,
            code_len: kernel.code.len() as u32,
            code_digest,
        }),
        code_dropped: false,
    }
}

fn align_up_u64(n: u64, align: u64) -> u64 {
    let a = align.max(1);
    (n + a - 1) & !(a - 1)
}
