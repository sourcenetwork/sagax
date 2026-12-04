//! `.sgax` segment file format, backward crash-safe record framing, and file abstraction.
//!
//! Layout of a fixed-size `<id>.sgax` segment:
//! - Page 0: `SegmentHeader` (`magic: b"SGAX"`, format version, endianness, segment_id,
//!   page_size, segment_size, header digest).
//! - Pages 1..code_cursor: machine code pages written once sequentially from front.
//! - End backward to record_cursor: variable-length `SegmentRecord`s, each followed by
//!   `[record_len: u32 LE][record_digest: 32B]` so startup scans cleanly from the end
//!   and stops at the first invalid or corrupted record.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use sagax_core::{Digest32, Result, SGAX_FORMAT_VERSION, SagaxError};
use sagax_jit::{CodeTag, KernelClass};
use sagax_plan::PlanKey;

/// 4-byte segment magic.
pub const SGAX_MAGIC: [u8; 4] = *b"SGAX";
/// 4-byte record magic.
pub const RECORD_MAGIC: [u8; 4] = *b"SGRC";
/// Fixed size of [`SegmentHeader`] in bytes.
pub const SEGMENT_HEADER_BYTES: usize = 64;
/// Fixed size of trailing `[len: u32 | digest: 32B]` per record.
pub const RECORD_TRAILER_BYTES: usize = 36;

/// Header written on page 0 of every `.sgax` segment file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentHeader {
    /// Format version (`SGAX_FORMAT_VERSION`).
    pub format_version: u32,
    /// `0` = little-endian.
    pub endianness: u8,
    /// Monotonic segment identifier.
    pub segment_id: u64,
    /// Target OS page size used when writing code pages.
    pub page_size: u32,
    /// Total allocated size of this segment file in bytes.
    pub segment_size: u64,
}

impl SegmentHeader {
    /// Encode header + BLAKE3 header digest into a 64-byte buffer.
    pub fn encode(&self, integrity_key: Option<&[u8; 32]>) -> [u8; SEGMENT_HEADER_BYTES] {
        let mut buf = [0u8; SEGMENT_HEADER_BYTES];
        buf[0..4].copy_from_slice(&SGAX_MAGIC);
        buf[4..8].copy_from_slice(&self.format_version.to_le_bytes());
        buf[8] = self.endianness;
        buf[12..20].copy_from_slice(&self.segment_id.to_le_bytes());
        buf[20..24].copy_from_slice(&self.page_size.to_le_bytes());
        buf[24..32].copy_from_slice(&self.segment_size.to_le_bytes());
        let digest = compute_digest(integrity_key, &buf[..32]);
        buf[32..64].copy_from_slice(digest.as_bytes());
        buf
    }

    /// Decode and verify a 64-byte segment header.
    pub fn decode(buf: &[u8], integrity_key: Option<&[u8; 32]>) -> Result<Self> {
        if buf.len() < SEGMENT_HEADER_BYTES {
            return Err(SagaxError::CacheCorrupt(
                "segment header truncated".to_owned(),
            ));
        }
        if buf[0..4] != SGAX_MAGIC {
            return Err(SagaxError::CacheCorrupt("bad segment magic".to_owned()));
        }
        let expected = compute_digest(integrity_key, &buf[..32]);
        if expected.as_bytes() != &buf[32..64] {
            return Err(SagaxError::CacheCorrupt(
                "segment header digest mismatch".to_owned(),
            ));
        }
        let format_version = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
        if format_version != SGAX_FORMAT_VERSION {
            return Err(SagaxError::CacheCorrupt(format!(
                "unsupported .sgax format version {format_version}"
            )));
        }
        let endianness = buf[8];
        if endianness != 0 {
            return Err(SagaxError::CacheCorrupt(
                "unsupported non-little-endian .sgax segment".to_owned(),
            ));
        }
        let segment_id = u64::from_le_bytes([
            buf[12], buf[13], buf[14], buf[15], buf[16], buf[17], buf[18], buf[19],
        ]);
        let page_size = u32::from_le_bytes([buf[20], buf[21], buf[22], buf[23]]);
        if page_size == 0 || !page_size.is_power_of_two() {
            return Err(SagaxError::CacheCorrupt(
                "invalid page_size in segment header".to_owned(),
            ));
        }
        let segment_size = u64::from_le_bytes([
            buf[24], buf[25], buf[26], buf[27], buf[28], buf[29], buf[30], buf[31],
        ]);
        Ok(Self {
            format_version,
            endianness,
            segment_id,
            page_size,
            segment_size,
        })
    }
}

/// Complete self-contained query record appended from the back of a `.sgax` segment.
#[derive(Clone, Debug)]
pub struct SegmentRecord {
    /// Segment id this record belongs to (verified inside the digest).
    pub segment_id: u64,
    /// Exact byte offset where this record starts in the file (verified inside the digest).
    pub record_offset: u64,
    /// Plan key.
    pub plan_key: PlanKey,
    /// Canonical plan bytes (decrypted in memory).
    pub plan_bytes: Vec<u8>,
    /// Serialized `BytecodeProgram` bytes.
    pub bytecode_bytes: Vec<u8>,
    /// Optional native code tag + range + digest.
    pub native: Option<SegmentNativeRef>,
}

/// Native code metadata inside a [`SegmentRecord`].
#[derive(Clone, Debug)]
pub struct SegmentNativeRef {
    /// Code tag.
    pub tag: CodeTag,
    /// Kernel class.
    pub class: KernelClass,
    /// File offset where machine code pages begin.
    pub code_offset: u64,
    /// Length of machine code bytes.
    pub code_len: u32,
    /// Digest of the machine code bytes.
    pub code_digest: Digest32,
}

impl SegmentRecord {
    /// Encode record payload + `[total_len: u32 LE | digest: 32B]` trailer for `record_offset`.
    pub fn encode(
        &self,
        integrity_key: Option<&[u8; 32]>,
        plan_enc_key: Option<&[u8; 32]>,
    ) -> Result<Vec<u8>> {
        let mut body = Vec::new();
        body.extend_from_slice(&RECORD_MAGIC);
        body.extend_from_slice(&self.segment_id.to_le_bytes());
        body.extend_from_slice(&self.record_offset.to_le_bytes());
        write_bytes(&mut body, self.plan_key.as_bytes());
        let stored_plan = match plan_enc_key {
            Some(k) => xor_plan_bytes(k, self.segment_id, self.record_offset, &self.plan_bytes),
            None => self.plan_bytes.clone(),
        };
        write_bytes(&mut body, &stored_plan);
        write_bytes(&mut body, &self.bytecode_bytes);
        match &self.native {
            Some(n) => {
                body.push(1);
                n.tag.encode(&mut body);
                body.push(n.class as u8);
                body.extend_from_slice(&n.code_offset.to_le_bytes());
                body.extend_from_slice(&n.code_len.to_le_bytes());
                body.extend_from_slice(n.code_digest.as_bytes());
            }
            None => body.push(0),
        }

        let body_len = u32::try_from(body.len())
            .map_err(|_| SagaxError::CacheIo("record exceeds u32::MAX".to_owned()))?;
        body.extend_from_slice(&body_len.to_le_bytes());
        let digest = compute_digest(integrity_key, &body);
        body.extend_from_slice(digest.as_bytes());
        Ok(body)
    }

    /// Decode and verify a record whose body+trailer slice ends at `record_end`, checking
    /// `expected_segment_id` and `expected_offset`.
    pub fn decode_at(
        slice: &[u8],
        expected_segment_id: u64,
        expected_offset: u64,
        integrity_key: Option<&[u8; 32]>,
        plan_enc_key: Option<&[u8; 32]>,
    ) -> Result<Self> {
        if slice.len() < RECORD_TRAILER_BYTES {
            return Err(SagaxError::CacheCorrupt(
                "record trailer truncated".to_owned(),
            ));
        }
        let digest_start = slice.len() - 32;
        let len_start = digest_start - 4;
        let body_len = u32::from_le_bytes([
            slice[len_start],
            slice[len_start + 1],
            slice[len_start + 2],
            slice[len_start + 3],
        ]) as usize;
        if body_len != len_start {
            return Err(SagaxError::CacheCorrupt(
                "record length mismatch".to_owned(),
            ));
        }
        let expected_digest = compute_digest(integrity_key, &slice[..digest_start]);
        if expected_digest.as_bytes() != &slice[digest_start..] {
            return Err(SagaxError::CacheCorrupt(
                "record digest mismatch".to_owned(),
            ));
        }

        let mut pos = 0usize;
        let body = &slice[..len_start];
        if body.get(0..4) != Some(&RECORD_MAGIC) {
            return Err(SagaxError::CacheCorrupt("bad record magic".to_owned()));
        }
        pos += 4;
        let segment_id = read_u64(body, &mut pos)?;
        let record_offset = read_u64(body, &mut pos)?;
        if segment_id != expected_segment_id || record_offset != expected_offset {
            return Err(SagaxError::CacheCorrupt(
                "record segment_id or offset mismatch".to_owned(),
            ));
        }
        let key_bytes = read_bytes(body, &mut pos)?;
        let raw_plan = read_bytes(body, &mut pos)?;
        let plan_bytes = match plan_enc_key {
            Some(k) => xor_plan_bytes(k, segment_id, record_offset, raw_plan),
            None => raw_plan.to_vec(),
        };
        let bytecode_bytes = read_bytes(body, &mut pos)?.to_vec();
        let has_native = *body
            .get(pos)
            .ok_or_else(|| SagaxError::CacheCorrupt("EOF native flag".to_owned()))?;
        pos += 1;
        let native = if has_native == 1 {
            let (tag, consumed) = CodeTag::decode(&body[pos..])?;
            pos += consumed;
            let class_byte = *body
                .get(pos)
                .ok_or_else(|| SagaxError::CacheCorrupt("EOF kernel class".to_owned()))?;
            pos += 1;
            // A retired class keeps its framing but its code is never loaded: the record stays
            // with its bytecode and earns code again.
            let class = KernelClass::from_byte(class_byte);
            if class.is_none() && !KernelClass::RETIRED_BYTES.contains(&class_byte) {
                return Err(SagaxError::CacheCorrupt(format!(
                    "bad KernelClass {class_byte}"
                )));
            }
            let code_offset = read_u64(body, &mut pos)?;
            let code_len = read_u32(body, &mut pos)?;
            let d_slice = body
                .get(pos..pos + 32)
                .ok_or_else(|| SagaxError::CacheCorrupt("EOF code digest".to_owned()))?;
            pos += 32;
            let mut d = [0u8; 32];
            d.copy_from_slice(d_slice);
            class.map(|class| SegmentNativeRef {
                tag,
                class,
                code_offset,
                code_len,
                code_digest: Digest32(d),
            })
        } else {
            None
        };
        if pos != body.len() {
            return Err(SagaxError::CacheCorrupt(
                "trailing bytes inside segment record".to_owned(),
            ));
        }

        Ok(Self {
            segment_id,
            record_offset,
            plan_key: PlanKey::from_bytes(key_bytes),
            plan_bytes,
            bytecode_bytes,
            native,
        })
    }
}

/// Format `<segment_id:016x>.sgax`.
pub fn segment_filename(id: u64) -> String {
    format!("{id:016x}.sgax")
}

/// Parse `<16 hex>.sgax` filename back into its segment id.
pub fn parse_segment_filename(name: &str) -> Option<u64> {
    let hex = name.strip_suffix(".sgax")?;
    if hex.len() != 16 {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// Compute BLAKE3 digest or keyed MAC.
pub fn compute_digest(integrity_key: Option<&[u8; 32]>, data: &[u8]) -> Digest32 {
    match integrity_key {
        Some(k) => Digest32::keyed(k, data),
        None => Digest32::of(data),
    }
}

/// Deterministic BLAKE3-XOF stream cipher for plan bytes encrypted at rest (D8).
fn xor_plan_bytes(key: &[u8; 32], seg_id: u64, offset: u64, input: &[u8]) -> Vec<u8> {
    let mut h = blake3::Hasher::new_keyed(key);
    h.update(&seg_id.to_le_bytes());
    h.update(&offset.to_le_bytes());
    let mut reader = h.finalize_xof();
    let mut pad = vec![0u8; input.len()];
    reader.fill(&mut pad);
    input.iter().zip(pad.iter()).map(|(&a, &b)| a ^ b).collect()
}

fn write_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    let s = bytes
        .get(*pos..*pos + 4)
        .ok_or_else(|| SagaxError::CacheCorrupt("EOF u32".to_owned()))?;
    *pos += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let s = bytes
        .get(*pos..*pos + 8)
        .ok_or_else(|| SagaxError::CacheCorrupt("EOF u64".to_owned()))?;
    *pos += 8;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn read_bytes<'a>(bytes: &'a [u8], pos: &mut usize) -> Result<&'a [u8]> {
    let len = read_u32(bytes, pos)? as usize;
    let end = (*pos)
        .checked_add(len)
        .ok_or_else(|| SagaxError::CacheCorrupt("length overflow".to_owned()))?;
    let s = bytes
        .get(*pos..end)
        .ok_or_else(|| SagaxError::CacheCorrupt("EOF bytes".to_owned()))?;
    *pos = end;
    Ok(s)
}

/// Abstract filesystem operations allowing fault-injection testing of crash recovery.
pub trait FileOps: Send + Sync {
    /// Pre-allocate a segment file of exact `size` bytes.
    fn create_preallocated(&self, path: &Path, size: u64) -> Result<()>;
    /// Write `data` at exact byte `offset` in `path`.
    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()>;
    /// Flush pending dirty pages to stable storage (`sync_data`).
    fn sync_file(&self, path: &Path) -> Result<()>;
    /// Read `len` bytes starting at `offset` from `path`.
    fn read_at(&self, path: &Path, offset: u64, len: usize) -> Result<Vec<u8>>;
    /// Return current file size in bytes.
    fn file_len(&self, path: &Path) -> Result<u64>;
    /// Remove a segment file.
    fn remove_file(&self, path: &Path) -> Result<()>;
}

/// Standard OS [`FileOps`] implementation.
#[derive(Clone, Copy, Debug, Default)]
pub struct OsFileOps;

impl FileOps for OsFileOps {
    fn create_preallocated(&self, path: &Path, size: u64) -> Result<()> {
        let mut opts = OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts
            .open(path)
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;

        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: valid open writable file descriptor and non-negative size.
            // `posix_fallocate` returns 0 on success or a positive errno directly (never -1/errno).
            let rc = unsafe { libc::posix_fallocate(f.as_raw_fd(), 0, size as libc::off_t) };
            if rc == 0 {
                f.sync_all()
                    .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
                if let Some(parent) = path.parent()
                    && let Ok(dir) = File::open(parent)
                {
                    let _ = dir.sync_all();
                }
                return Ok(());
            }
            if rc != libc::EOPNOTSUPP && rc != libc::EINVAL {
                return Err(SagaxError::CacheIo(format!(
                    "posix_fallocate failed with errno {rc}"
                )));
            }
            // Fallback on filesystems without fallocate support: zero-fill 64 KiB chunks.
            let zero_chunk = vec![0u8; 64 * 1024];
            let mut rem = size;
            while rem > 0 {
                let n = rem.min(zero_chunk.len() as u64) as usize;
                f.write_all(&zero_chunk[..n])
                    .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
                rem -= n as u64;
            }
            f.sync_all()
                .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
            if let Some(parent) = path.parent()
                && let Ok(dir) = File::open(parent)
            {
                let _ = dir.sync_all();
            }
            Ok(())
        }

        #[cfg(not(target_os = "linux"))]
        {
            let _ = &mut f;
            f.set_len(size)
                .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
            f.sync_all()
                .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
            if let Some(parent) = path.parent()
                && let Ok(dir) = File::open(parent)
            {
                let _ = dir.sync_all();
            }
            Ok(())
        }
    }

    fn write_at(&self, path: &Path, offset: u64, data: &[u8]) -> Result<()> {
        let mut f = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        f.write_all(data)
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        Ok(())
    }

    fn sync_file(&self, path: &Path) -> Result<()> {
        let f = File::open(path).map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        f.sync_data()
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        Ok(())
    }

    fn read_at(&self, path: &Path, offset: u64, len: usize) -> Result<Vec<u8>> {
        let mut f = File::open(path).map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        f.seek(SeekFrom::Start(offset))
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        Ok(buf)
    }

    fn file_len(&self, path: &Path) -> Result<u64> {
        let meta = std::fs::metadata(path).map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        Ok(meta.len())
    }

    fn remove_file(&self, path: &Path) -> Result<()> {
        std::fs::remove_file(path).map_err(|e| SagaxError::CacheIo(e.to_string()))
    }
}

/// Directory advisory lock keeping a cache directory owned by a single process.
#[derive(Debug)]
pub struct DirLock {
    _file: File,
}

impl DirLock {
    /// Acquire exclusive non-blocking lock on `<dir>/.sgax.lock`.
    pub fn acquire(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir).map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
        }
        let lock_path = dir.join(".sgax.lock");
        let mut opts = OpenOptions::new();
        opts.create(true).read(true).write(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts
            .open(&lock_path)
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
            if rc != 0 {
                return Err(SagaxError::DirectoryLocked(dir.display().to_string()));
            }
        }
        Ok(Self { _file: file })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(class: KernelClass) -> SegmentRecord {
        SegmentRecord {
            segment_id: 3,
            record_offset: 8192,
            plan_key: PlanKey::from_bytes(b"key"),
            plan_bytes: b"plan".to_vec(),
            bytecode_bytes: b"bytecode".to_vec(),
            native: Some(SegmentNativeRef {
                tag: CodeTag::current("opt=speed", "x86_64-unknown-linux-gnu", "avx2"),
                class,
                code_offset: 4096,
                code_len: 16,
                code_digest: Digest32::of(b"code"),
            }),
        }
    }

    /// Rewrite the class byte of an encoded record and its digest (no integrity key).
    fn with_class_byte(mut enc: Vec<u8>, byte: u8) -> Vec<u8> {
        // The entry ends with class (1), offset (8), length (4), digest (32), then the trailer.
        let at = enc.len() - RECORD_TRAILER_BYTES - 32 - 4 - 8 - 1;
        enc[at] = byte;
        let end = enc.len() - 32;
        let digest = compute_digest(None, &enc[..end]);
        enc[end..].copy_from_slice(digest.as_bytes());
        enc
    }

    #[test]
    fn a_stored_entry_of_the_retired_key_hash_class_loads_its_record_without_code() {
        let rec = record(KernelClass::LayoutDecode);
        let enc = with_class_byte(rec.encode(None, None).unwrap(), 2);
        let got = SegmentRecord::decode_at(&enc, 3, 8192, None, None).unwrap();
        assert!(got.native.is_none());
        assert_eq!(got.bytecode_bytes, b"bytecode");
        assert_eq!(got.plan_bytes, b"plan");
    }

    #[test]
    fn an_unknown_class_byte_is_still_corrupt_and_a_live_class_keeps_its_code() {
        let rec = record(KernelClass::MultiFilter);
        let enc = rec.encode(None, None).unwrap();
        let got = SegmentRecord::decode_at(&enc, 3, 8192, None, None).unwrap();
        assert_eq!(got.native.map(|n| n.class), Some(KernelClass::MultiFilter));
        let bad = with_class_byte(enc, 200);
        assert!(SegmentRecord::decode_at(&bad, 3, 8192, None, None).is_err());
    }
}
