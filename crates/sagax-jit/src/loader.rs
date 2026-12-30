//! Platform executable memory loader supporting `FromFile` and `Copied` modes,
//! single-VMA segment reservations, startup probing, optional `mlock`, and
//! cross-core instruction-cache coherence on `aarch64`.

#[cfg(unix)]
use core::sync::atomic::{AtomicU64, Ordering};
use std::fs::File;
#[cfg(all(feature = "jit", target_os = "linux"))]
use std::fs::OpenOptions;
#[cfg(all(feature = "jit", target_os = "linux"))]
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use sagax_core::{Result, SagaxError};

/// Resolved executable code loading mode for an engine instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LoadMode {
    /// Map compiled code pages read-execute directly from `.sgax` segment files (zero-copy).
    FromFile = 0,
    /// Copy compiled code into anonymous RW memory, then flip permissions to RX.
    Copied = 1,
    /// Native code execution unavailable on this platform/directory; interpreter only.
    InterpreterOnly = 2,
}

/// Return the operating system page size in bytes.
pub fn os_page_size() -> u32 {
    #[cfg(unix)]
    {
        let sz = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if sz > 0 { sz as u32 } else { 4096 }
    }
    #[cfg(not(unix))]
    {
        4096
    }
}

/// Contiguous `PROT_NONE` virtual address space reservation for one `.sgax` segment
/// so subsequent `MAP_FIXED` file-backed code slices share a single VMA budget.
#[derive(Debug)]
pub struct SegmentReservation {
    #[cfg(unix)]
    ptr: *mut u8,
    len: usize,
    #[cfg(unix)]
    page_size: usize,
    /// Lock-free atomic occupancy bitmap (1 bit per OS page of `[ptr..ptr+len)`), preventing
    /// any duplicate or overlapping `MAP_FIXED` from overwriting a live executable slice without
    /// acquiring a mutex or allocating on the mapping path.
    #[cfg(unix)]
    occupied_pages: Box<[AtomicU64]>,
}

// SAFETY: Virtual address reservation owns `[ptr..ptr+len)` exclusively until dropped, and
// `occupied_pages` coordinates disjoint page ownership atomically.
unsafe impl Send for SegmentReservation {}
unsafe impl Sync for SegmentReservation {}

impl SegmentReservation {
    /// Reserve `len` bytes (rounded up to OS page size) with `PROT_NONE`.
    #[cfg(unix)]
    pub fn reserve(len: usize) -> Result<Self> {
        let page_size = (os_page_size() as usize).max(1);
        let aligned_len = checked_align_up(len.max(1), page_size)
            .ok_or_else(|| SagaxError::JitLoad("segment reservation length overflow".to_owned()))?;
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                aligned_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(SagaxError::JitLoad(format!(
                "mmap(PROT_NONE) reservation failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        let num_pages = aligned_len / page_size;
        let num_words = num_pages.div_ceil(64);
        let occupied_pages: Box<[AtomicU64]> = (0..num_words)
            .map(|_| AtomicU64::new(0))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len: aligned_len,
            page_size,
            occupied_pages,
        })
    }

    #[cfg(unix)]
    fn try_claim_pages(&self, first_page: usize, end_page: usize) -> bool {
        let first_word = first_page / 64;
        let last_word = (end_page - 1) / 64;
        for w in first_word..=last_word {
            let mask = page_word_mask(w, first_page, end_page);
            if !try_claim_word(&self.occupied_pages[w], mask) {
                for prev_w in first_word..w {
                    let prev_mask = page_word_mask(prev_w, first_page, end_page);
                    self.occupied_pages[prev_w].fetch_and(!prev_mask, Ordering::Release);
                }
                return false;
            }
        }
        true
    }

    #[cfg(unix)]
    fn release_pages(&self, first_page: usize, end_page: usize) {
        let first_word = first_page / 64;
        let last_word = (end_page - 1) / 64;
        for w in first_word..=last_word {
            let mask = page_word_mask(w, first_page, end_page);
            self.occupied_pages[w].fetch_and(!mask, Ordering::Release);
        }
    }

    /// Unsupported on non-Unix targets.
    #[cfg(not(unix))]
    pub fn reserve(len: usize) -> Result<Self> {
        let _ = len;
        Err(SagaxError::Unsupported(
            "virtual reservations require unix".to_owned(),
        ))
    }

    /// Reserved length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if reservation is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Map `code_len` bytes from `ro_file` at `file_offset` into this reservation at `reserve_offset`.
    ///
    /// The returned [`ExecutableMapping`] retains an [`Arc`] clone of this reservation so the
    /// virtual address range stays mapped until every slice and store reference has dropped.
    #[cfg(unix)]
    pub fn map_readonly_file_at(
        self: &Arc<Self>,
        ro_file: &File,
        file_offset: u64,
        reserve_offset: usize,
        code_len: usize,
        lock_memory: bool,
    ) -> Result<ExecutableMapping> {
        use std::os::fd::AsRawFd;
        let page = self.page_size;
        if code_len == 0 {
            return Err(SagaxError::JitLoad("empty executable mapping".to_owned()));
        }
        if !reserve_offset.is_multiple_of(page) {
            return Err(SagaxError::JitLoad(
                "unaligned reserve_offset for segment reservation".to_owned(),
            ));
        }
        let Some(aligned_len) = checked_align_up(code_len, page) else {
            return Err(SagaxError::JitLoad(
                "segment reservation mapping length overflow".to_owned(),
            ));
        };
        let Some(end) = reserve_offset.checked_add(aligned_len) else {
            return Err(SagaxError::JitLoad(
                "segment reservation offset overflow".to_owned(),
            ));
        };
        if end > self.len {
            return Err(SagaxError::JitLoad(
                "mapping exceeds segment virtual reservation".to_owned(),
            ));
        }
        let first_page = reserve_offset / page;
        let end_page = end / page;
        if !self.try_claim_pages(first_page, end_page) {
            return Err(SagaxError::JitLoad(
                "segment reservation range is already mapped".to_owned(),
            ));
        }
        let target = unsafe { self.ptr.add(reserve_offset) };
        let ptr = unsafe {
            libc::mmap(
                target.cast::<libc::c_void>(),
                aligned_len,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_SHARED | libc::MAP_FIXED,
                ro_file.as_raw_fd(),
                file_offset as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            let err = std::io::Error::last_os_error();
            // A failed `MAP_FIXED` can leave a VMA hole inside the reservation. Map PROT_NONE
            // back over the hole before returning, so nothing the process maps there later is
            // unmapped by `SegmentReservation::drop`. Release the page bits only when the restore
            // succeeded; otherwise keep them claimed so the slice is never reused.
            let restored = unsafe {
                libc::mmap(
                    target.cast::<libc::c_void>(),
                    aligned_len,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                    -1,
                    0,
                )
            };
            if restored != libc::MAP_FAILED {
                self.release_pages(first_page, end_page);
            }
            return Err(SagaxError::JitLoad(format!(
                "mmap(MAP_FIXED, PROT_READ|PROT_EXEC) failed: {err}"
            )));
        }
        if lock_memory && unsafe { libc::mlock(ptr, aligned_len) } != 0 {
            let err = std::io::Error::last_os_error();
            // Restore PROT_NONE instead of munmap so no hole is punched in the reservation.
            let restored = unsafe {
                libc::mmap(
                    ptr,
                    aligned_len,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED,
                    -1,
                    0,
                )
            };
            if restored != libc::MAP_FAILED {
                self.release_pages(first_page, end_page);
            }
            // If restoring PROT_NONE failed, leave page bits set so no future MAP_FIXED collides.
            return Err(SagaxError::JitLoad(format!("mlock failed: {err}")));
        }
        // SAFETY: `ptr` is the live mapping of at least `aligned_len >= code_len` bytes made above.
        unsafe { synchronize_icache(ptr.cast::<u8>(), code_len) };
        Ok(ExecutableMapping {
            ptr: ptr.cast::<u8>(),
            len: aligned_len,
            mode: LoadMode::FromFile,
            reservation: Some(Arc::clone(self)),
        })
    }

    /// Unsupported on non-Unix targets.
    #[cfg(not(unix))]
    pub fn map_readonly_file_at(
        self: &Arc<Self>,
        _ro_file: &File,
        _file_offset: u64,
        _reserve_offset: usize,
        _code_len: usize,
        _lock_memory: bool,
    ) -> Result<ExecutableMapping> {
        Err(SagaxError::Unsupported(
            "file-backed executable mappings require unix".to_owned(),
        ))
    }
}

impl Drop for SegmentReservation {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { libc::munmap(self.ptr.cast::<libc::c_void>(), self.len) };
            self.ptr = core::ptr::null_mut();
        }
    }
}

/// Active executable mapping owning a region of RX memory (`munmap` on drop, or releasing its
/// shared [`SegmentReservation`] reference when mapped inside one).
#[derive(Debug)]
pub struct ExecutableMapping {
    ptr: *mut u8,
    len: usize,
    mode: LoadMode,
    reservation: Option<Arc<SegmentReservation>>,
}

// SAFETY: Mapped memory is immutable RX code pages safe to execute concurrently from any thread.
unsafe impl Send for ExecutableMapping {}
unsafe impl Sync for ExecutableMapping {}

impl ExecutableMapping {
    /// Map `code_len` bytes starting at `file_offset` from a read-only descriptor `ro_file` as RX.
    pub fn from_readonly_file(ro_file: &File, file_offset: u64, code_len: usize) -> Result<Self> {
        Self::from_readonly_file_with_lock(ro_file, file_offset, code_len, false)
    }

    /// Map `code_len` bytes from `ro_file` as RX, optionally calling `mlock`.
    #[cfg(unix)]
    pub fn from_readonly_file_with_lock(
        ro_file: &File,
        file_offset: u64,
        code_len: usize,
        lock_memory: bool,
    ) -> Result<Self> {
        use std::os::fd::AsRawFd;
        if code_len == 0 {
            return Err(SagaxError::JitLoad("empty executable mapping".to_owned()));
        }
        let aligned_len = checked_align_up(code_len, os_page_size() as usize)
            .ok_or_else(|| SagaxError::JitLoad("executable mapping length overflow".to_owned()))?;
        let ptr = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                aligned_len,
                libc::PROT_READ | libc::PROT_EXEC,
                libc::MAP_SHARED,
                ro_file.as_raw_fd(),
                file_offset as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(SagaxError::JitLoad(format!(
                "mmap(PROT_READ|PROT_EXEC) from file failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        if lock_memory && unsafe { libc::mlock(ptr, aligned_len) } != 0 {
            unsafe { libc::munmap(ptr, aligned_len) };
            return Err(SagaxError::JitLoad(format!(
                "mlock failed: {}",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: `ptr` is the live mapping of at least `aligned_len >= code_len` bytes made above.
        unsafe { synchronize_icache(ptr as *const u8, code_len) };
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len: aligned_len,
            mode: LoadMode::FromFile,
            reservation: None,
        })
    }

    /// Map `code_len` bytes from a file when not on Unix (always returns `Unsupported`).
    #[cfg(not(unix))]
    pub fn from_readonly_file_with_lock(
        _ro_file: &File,
        _file_offset: u64,
        _code_len: usize,
        _lock_memory: bool,
    ) -> Result<Self> {
        Err(SagaxError::Unsupported(
            "file-backed executable mappings require unix".to_owned(),
        ))
    }

    /// Allocate anonymous executable memory, copy `code` into it, and mark it RX.
    pub fn from_copied_bytes(code: &[u8]) -> Result<Self> {
        Self::from_copied_bytes_with_lock(code, false)
    }

    /// Allocate anonymous executable memory, copy `code`, mark RX, and optionally `mlock`.
    #[cfg(unix)]
    pub fn from_copied_bytes_with_lock(code: &[u8], lock_memory: bool) -> Result<Self> {
        if code.is_empty() {
            return Err(SagaxError::JitLoad("empty code slice".to_owned()));
        }
        let aligned_len = checked_align_up(code.len(), os_page_size() as usize)
            .ok_or_else(|| SagaxError::JitLoad("copied code length overflow".to_owned()))?;

        #[cfg(target_os = "macos")]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_JIT;
        #[cfg(not(target_os = "macos"))]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;

        #[cfg(target_os = "macos")]
        let init_prot = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        #[cfg(not(target_os = "macos"))]
        let init_prot = libc::PROT_READ | libc::PROT_WRITE;

        let ptr =
            unsafe { libc::mmap(core::ptr::null_mut(), aligned_len, init_prot, flags, -1, 0) };
        if ptr == libc::MAP_FAILED {
            return Err(SagaxError::JitLoad(format!(
                "mmap anonymous failed: {}",
                std::io::Error::last_os_error()
            )));
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        unsafe {
            unsafe extern "C" {
                fn pthread_jit_write_protect_np(enabled: libc::c_int);
            }
            pthread_jit_write_protect_np(0);
        }

        unsafe {
            core::ptr::copy_nonoverlapping(code.as_ptr(), ptr.cast::<u8>(), code.len());
        }

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        unsafe {
            unsafe extern "C" {
                fn pthread_jit_write_protect_np(enabled: libc::c_int);
            }
            pthread_jit_write_protect_np(1);
        }

        #[cfg(not(target_os = "macos"))]
        {
            let rc = unsafe { libc::mprotect(ptr, aligned_len, libc::PROT_READ | libc::PROT_EXEC) };
            if rc != 0 {
                unsafe { libc::munmap(ptr, aligned_len) };
                return Err(SagaxError::JitLoad(format!(
                    "mprotect(PROT_READ|PROT_EXEC) failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
        }

        if lock_memory && unsafe { libc::mlock(ptr, aligned_len) } != 0 {
            unsafe { libc::munmap(ptr, aligned_len) };
            return Err(SagaxError::JitLoad(format!(
                "mlock failed: {}",
                std::io::Error::last_os_error()
            )));
        }

        // SAFETY: `ptr` is the live mapping of at least `aligned_len >= code.len()` bytes made above.
        unsafe { synchronize_icache(ptr.cast::<u8>(), code.len()) };
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len: aligned_len,
            mode: LoadMode::Copied,
            reservation: None,
        })
    }

    /// Unsupported on non-Unix targets.
    #[cfg(not(unix))]
    pub fn from_copied_bytes_with_lock(_code: &[u8], _lock_memory: bool) -> Result<Self> {
        Err(SagaxError::Unsupported(
            "copied executable mappings require unix".to_owned(),
        ))
    }

    /// Base address of the executable mapping.
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    /// Mapped length in bytes (page-aligned).
    pub fn mapped_len(&self) -> usize {
        self.len
    }

    /// Load mode used to create this mapping.
    pub fn mode(&self) -> LoadMode {
        self.mode
    }
}

impl Drop for ExecutableMapping {
    fn drop(&mut self) {
        if self.reservation.is_some() {
            // The slice lives inside a shared `SegmentReservation`; dropping that `Arc`
            // unmaps the whole reservation once the last slice and store reference drop,
            // preventing virtual-address holes and double-unmaps.
            self.ptr = core::ptr::null_mut();
            return;
        }
        #[cfg(unix)]
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { libc::munmap(self.ptr.cast::<libc::c_void>(), self.len) };
            self.ptr = core::ptr::null_mut();
        }
    }
}

/// Synchronize instruction and data caches and issue cross-core memory barriers where required
/// (mandatory on `aarch64` before publishing newly loaded code).
///
/// # Safety
/// `ptr..ptr+len` must lie within one mapped allocation.
pub unsafe fn synchronize_icache(ptr: *const u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe extern "C" {
            fn __clear_cache(start: *mut core::ffi::c_void, end: *mut core::ffi::c_void);
        }
        unsafe {
            __clear_cache(
                ptr as *mut core::ffi::c_void,
                ptr.add(len) as *mut core::ffi::c_void,
            );
        }
        #[cfg(target_os = "linux")]
        {
            // Prefer MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE (Linux 5.10+) for cross-core
            // instruction-stream serialization, falling back to PRIVATE_EXPEDITED on older kernels.
            const MEMBARRIER_CMD_PRIVATE_EXPEDITED: libc::c_long = 8;
            const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED: libc::c_long = 16;
            const MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE: libc::c_long = 32;
            const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE: libc::c_long = 64;
            unsafe {
                let reg_sync = libc::syscall(
                    libc::SYS_membarrier,
                    MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED_SYNC_CORE,
                    0,
                );
                if reg_sync == 0
                    && libc::syscall(
                        libc::SYS_membarrier,
                        MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE,
                        0,
                    ) == 0
                {
                    return;
                }
                let _ = libc::syscall(
                    libc::SYS_membarrier,
                    MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED,
                    0,
                );
                let _ = libc::syscall(libc::SYS_membarrier, MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0);
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = (ptr, len);
    }
}

/// Probe which [`LoadMode`] the configured directory and OS security policy allow.
pub fn probe_load_mode(dir: Option<&Path>) -> LoadMode {
    probe_load_mode_with_reason(dir).0
}

/// Probe [`LoadMode`] and return a human-readable diagnostic reason describing why that mode
/// was selected.
pub fn probe_load_mode_with_reason(dir: Option<&Path>) -> (LoadMode, &'static str) {
    if !cfg!(feature = "jit") {
        return (LoadMode::InterpreterOnly, "jit feature disabled");
    }
    if cfg!(target_os = "ios") {
        return (
            LoadMode::InterpreterOnly,
            "iOS blocks unsigned writable/executable JIT pages",
        );
    }
    if cfg!(target_arch = "wasm32") {
        return (
            LoadMode::InterpreterOnly,
            "wasm32 target uses interpreter-only execution",
        );
    }

    let Some(stub) = probe_return_42_stub() else {
        return (
            LoadMode::InterpreterOnly,
            "architecture has no native return-42 probe stub",
        );
    };

    #[cfg(all(feature = "jit", target_os = "linux"))]
    if let Some(cache_dir) = dir
        && try_probe_from_file(cache_dir, stub).is_ok()
    {
        return (
            LoadMode::FromFile,
            "Linux read-only file-backed RX mmap succeeded",
        );
    }
    #[cfg(not(all(feature = "jit", target_os = "linux")))]
    let _ = dir;

    #[cfg(feature = "jit")]
    if try_probe_copied(stub).is_ok() {
        return (
            LoadMode::Copied,
            "anonymous RX mmap succeeded (file-backed unavailable or skipped)",
        );
    }

    let _ = stub;
    (
        LoadMode::InterpreterOnly,
        "executable memory blocked by OS security policy (e.g. W^X/SELinux)",
    )
}

fn probe_return_42_stub() -> Option<&'static [u8]> {
    #[cfg(target_arch = "x86_64")]
    {
        // `mov eax, 42; ret`
        Some(&[0xB8, 42, 0, 0, 0, 0xC3])
    }
    #[cfg(target_arch = "aarch64")]
    {
        // `mov w0, #42; ret` (little-endian ARM64 machine code)
        Some(&[0x40, 0x05, 0x80, 0x52, 0xC0, 0x03, 0x5F, 0xD6])
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        None
    }
}

#[cfg(all(feature = "jit", target_os = "linux"))]
fn try_probe_from_file(dir: &Path, stub: &[u8]) -> Result<()> {
    static PROBE_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
    /// Removes the temporary probe file however this function leaves.
    struct ProbeFile(std::path::PathBuf);
    impl Drop for ProbeFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    let path = ProbeFile(dir.join(format!(".sgax_probe.{}.{seq}.tmp", std::process::id())));
    let page = os_page_size() as usize;
    let mut padded = vec![0u8; page];
    padded[..stub.len()].copy_from_slice(stub);
    {
        let mut f = OpenOptions::new()
            // A crashed process with the same pid can leave the name behind: write over it.
            .create(true)
            .truncate(true)
            .write(true)
            .open(&path.0)
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        f.write_all(&padded)
            .and_then(|()| f.sync_data())
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
    }
    let ro = File::open(&path.0).map_err(|e| SagaxError::CacheIo(e.to_string()))?;
    let mapping = ExecutableMapping::from_readonly_file(&ro, 0, stub.len())?;
    let fn_ptr: extern "C" fn() -> i32 = unsafe { core::mem::transmute(mapping.as_ptr()) };
    let val = fn_ptr();
    if val == 42 {
        Ok(())
    } else {
        Err(SagaxError::JitLoad("probe returned wrong value".to_owned()))
    }
}

#[cfg(feature = "jit")]
fn try_probe_copied(stub: &[u8]) -> Result<()> {
    let mapping = ExecutableMapping::from_copied_bytes(stub)?;
    let fn_ptr: extern "C" fn() -> i32 = unsafe { core::mem::transmute(mapping.as_ptr()) };
    let val = fn_ptr();
    if val == 42 {
        Ok(())
    } else {
        Err(SagaxError::JitLoad("probe returned wrong value".to_owned()))
    }
}

#[cfg(unix)]
fn checked_align_up(n: usize, align: usize) -> Option<usize> {
    let a = align.max(1);
    debug_assert!(a.is_power_of_two());
    n.checked_add(a - 1).map(|v| v & !(a - 1))
}

#[cfg(unix)]
fn page_word_mask(word_idx: usize, first_page: usize, end_page: usize) -> u64 {
    let word_start = word_idx * 64;
    let lo = first_page.saturating_sub(word_start);
    let hi = (end_page - word_start).min(64);
    let count = hi - lo;
    let bits = if count == 64 {
        u64::MAX
    } else {
        (1u64 << count) - 1
    };
    bits << lo
}

#[cfg(unix)]
fn try_claim_word(word: &AtomicU64, mask: u64) -> bool {
    let mut cur = word.load(Ordering::Relaxed);
    loop {
        if cur & mask != 0 {
            return false;
        }
        match word.compare_exchange_weak(cur, cur | mask, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

#[cfg(all(test, unix))]
mod reservation_bitmap_tests {
    use super::*;

    #[test]
    fn atomic_page_bitmap_handles_multi_word_overlap_and_rollback() {
        let page = (os_page_size() as usize).max(1);
        assert_eq!(checked_align_up(usize::MAX, page), None);
        assert_eq!(checked_align_up(1, page), Some(page));

        let resv = SegmentReservation::reserve(page * 200).unwrap();
        assert!(resv.try_claim_pages(0, 2));
        // Partial overlap with [0..2) fails in word 0 and leaves page 2 unclaimed.
        assert!(!resv.try_claim_pages(1, 3));
        assert!(resv.try_claim_pages(2, 3));

        // Claim [64..66) in word 1 FIRST while word 0 pages [50..64) are completely free.
        assert!(resv.try_claim_pages(64, 66));
        // Now attempt [50..66): word 0 claims [50..64), word 1 conflicts on [64..66), so the
        // cross-word rollback loop MUST run and release [50..64) in word 0.
        assert!(!resv.try_claim_pages(50, 66));
        assert!(
            resv.try_claim_pages(50, 64),
            "word 0 pages must be rolled back when word 1 conflicts"
        );

        // Full 64-bit word claim (`count == 64`) in word 2 (pages [128..192)).
        assert!(resv.try_claim_pages(128, 192));
        assert!(!resv.try_claim_pages(191, 193));

        // Release and reclaim.
        resv.release_pages(50, 64);
        assert!(resv.try_claim_pages(50, 64));
    }
}

#[cfg(all(test, unix))]
mod review_tests {
    use super::*;
    use std::io::Write;

    // macOS refuses to map an unsigned file executable, so only Linux can map the slice again.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_failed_map_fixed_restores_the_hole_and_releases_its_pages() {
        let page = os_page_size() as usize;
        let resv = Arc::new(SegmentReservation::reserve(page * 4).unwrap());
        let dir = std::env::temp_dir().join(format!(
            "sagax_jit_failed_fixed_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&dir);
        let mut file = File::create(&dir).unwrap();
        file.write_all(&vec![0u8; page * 4]).unwrap();
        file.sync_all().unwrap();
        let ro = File::open(&dir).unwrap();
        // An unaligned file offset makes MAP_FIXED fail with EINVAL after the reservation
        // claimed the target pages. The hole must be restored (PROT_NONE) and the pages released
        // so a later valid mapping into the same slice succeeds.
        let failed = resv.map_readonly_file_at(&ro, 1, 0, 64, false);
        assert!(failed.is_err(), "unaligned file offset must fail MAP_FIXED");
        let mapped = resv.map_readonly_file_at(&ro, 0, 0, 64, false);
        assert!(
            mapped.is_ok(),
            "failed MAP_FIXED must restore the hole and release its pages: {mapped:?}"
        );
        drop(mapped);
        drop(resv);
        let _ = std::fs::remove_file(&dir);
    }

    #[test]
    fn claims_and_releases_match_a_model_over_random_ranges() {
        let page = os_page_size() as usize;
        let pages = 200usize;
        let resv = SegmentReservation::reserve(page * pages).unwrap();
        let mut model = vec![false; pages];
        let mut held: Vec<(usize, usize)> = Vec::new();
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if x & 3 == 0 && !held.is_empty() {
                let (a, b) = held.swap_remove((x >> 8) as usize % held.len());
                resv.release_pages(a, b);
                model[a..b].fill(false);
            } else {
                let a = (x >> 8) as usize % pages;
                let b = (a + 1 + (x >> 24) as usize % 130).min(pages);
                let free = model[a..b].iter().all(|taken| !taken);
                assert_eq!(resv.try_claim_pages(a, b), free, "{a}..{b}");
                if free {
                    model[a..b].fill(true);
                    held.push((a, b));
                }
            }
        }
    }


}
