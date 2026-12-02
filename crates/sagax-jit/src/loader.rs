//! Platform executable memory loader supporting `FromFile` and `Copied` modes,
//! startup probing, and cross-core instruction-cache coherence on `aarch64`.

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;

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

/// Active executable mapping owning a region of RX memory (`munmap` on drop).
#[derive(Debug)]
pub struct ExecutableMapping {
    ptr: *mut u8,
    len: usize,
    mode: LoadMode,
}

// SAFETY: Mapped memory is immutable RX code pages safe to execute concurrently from any thread.
unsafe impl Send for ExecutableMapping {}
unsafe impl Sync for ExecutableMapping {}

impl ExecutableMapping {
    /// Map `code_len` bytes starting at `file_offset` from a read-only descriptor `ro_file` as RX.
    #[cfg(unix)]
    pub fn from_readonly_file(ro_file: &File, file_offset: u64, code_len: usize) -> Result<Self> {
        use std::os::fd::AsRawFd;
        if code_len == 0 {
            return Err(SagaxError::JitLoad("empty executable mapping".to_owned()));
        }
        let aligned_len = align_up(code_len, os_page_size() as usize);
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
        synchronize_icache(ptr as *const u8, code_len);
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len: aligned_len,
            mode: LoadMode::FromFile,
        })
    }

    /// Map `code_len` bytes from a file when not on Unix (always returns `Unsupported`).
    #[cfg(not(unix))]
    pub fn from_readonly_file(
        _ro_file: &File,
        _file_offset: u64,
        _code_len: usize,
    ) -> Result<Self> {
        Err(SagaxError::Unsupported(
            "file-backed executable mappings require unix".to_owned(),
        ))
    }

    /// Allocate anonymous executable memory, copy `code` into it, and mark it RX.
    #[cfg(unix)]
    pub fn from_copied_bytes(code: &[u8]) -> Result<Self> {
        if code.is_empty() {
            return Err(SagaxError::JitLoad("empty code slice".to_owned()));
        }
        let aligned_len = align_up(code.len(), os_page_size() as usize);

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

        synchronize_icache(ptr.cast::<u8>(), code.len());
        Ok(Self {
            ptr: ptr.cast::<u8>(),
            len: aligned_len,
            mode: LoadMode::Copied,
        })
    }

    /// Unsupported on non-Unix targets.
    #[cfg(not(unix))]
    pub fn from_copied_bytes(_code: &[u8]) -> Result<Self> {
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

    /// Consume this wrapper without unmapping (used by deferred release queues in `sagax-cache`
    /// so worker destructors never call `munmap`).
    pub fn into_raw(self) -> (*mut u8, usize) {
        let out = (self.ptr, self.len);
        core::mem::forget(self);
        out
    }

    /// Explicitly unmap a raw `(ptr, len)` pair inside a background job.
    ///
    /// # Safety
    /// `(ptr, len)` must have come from [`ExecutableMapping::into_raw`] and no thread may
    /// execute inside `[ptr..ptr+len)` again.
    #[cfg(unix)]
    pub unsafe fn unmap_raw(ptr: *mut u8, len: usize) {
        if !ptr.is_null() && len > 0 {
            unsafe { libc::munmap(ptr.cast::<libc::c_void>(), len) };
        }
    }

    /// No-op unmap on non-Unix targets.
    #[cfg(not(unix))]
    pub unsafe fn unmap_raw(_ptr: *mut u8, _len: usize) {}
}

impl Drop for ExecutableMapping {
    fn drop(&mut self) {
        #[cfg(unix)]
        if !self.ptr.is_null() && self.len > 0 {
            unsafe { libc::munmap(self.ptr.cast::<libc::c_void>(), self.len) };
            self.ptr = core::ptr::null_mut();
        }
    }
}

/// Synchronize instruction and data caches and issue cross-core memory barriers where required
/// (mandatory on `aarch64` before publishing newly loaded code).
pub fn synchronize_icache(ptr: *const u8, len: usize) {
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
            // Issue sys_membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED, 0) on Linux aarch64 if supported.
            const MEMBARRIER_CMD_PRIVATE_EXPEDITED: libc::c_long = 8;
            const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED: libc::c_long = 16;
            unsafe {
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
///
/// Tries `FromFile` on Linux when `dir` is provided, falling back to `Copied`, and
/// returning `InterpreterOnly` if executable memory is blocked (or on iOS / wasm32).
pub fn probe_load_mode(dir: Option<&Path>) -> LoadMode {
    if !cfg!(feature = "jit") || cfg!(target_os = "ios") || cfg!(target_arch = "wasm32") {
        return LoadMode::InterpreterOnly;
    }

    let Some(stub) = probe_return_42_stub() else {
        return LoadMode::InterpreterOnly;
    };

    // On Linux, test running directly from a read-only file descriptor in `dir`.
    #[cfg(target_os = "linux")]
    if let Some(cache_dir) = dir
        && try_probe_from_file(cache_dir, stub).is_ok()
    {
        return LoadMode::FromFile;
    }
    let _ = dir;

    if try_probe_copied(stub).is_ok() {
        return LoadMode::Copied;
    }

    LoadMode::InterpreterOnly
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

#[cfg(target_os = "linux")]
fn try_probe_from_file(dir: &Path, stub: &[u8]) -> Result<()> {
    let path = dir.join(".sgax_probe.tmp");
    let page = os_page_size() as usize;
    let mut padded = vec![0u8; page];
    padded[..stub.len()].copy_from_slice(stub);
    {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
        f.write_all(&padded)
            .and_then(|()| f.sync_data())
            .map_err(|e| SagaxError::CacheIo(e.to_string()))?;
    }
    let ro = File::open(&path).map_err(|e| SagaxError::CacheIo(e.to_string()))?;
    let mapping = ExecutableMapping::from_readonly_file(&ro, 0, stub.len());
    let _ = std::fs::remove_file(&path);
    let mapping = mapping?;
    let fn_ptr: extern "C" fn() -> i32 = unsafe { core::mem::transmute(mapping.as_ptr()) };
    let val = fn_ptr();
    if val == 42 {
        Ok(())
    } else {
        Err(SagaxError::JitLoad("probe returned wrong value".to_owned()))
    }
}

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

fn align_up(n: usize, align: usize) -> usize {
    let a = align.max(1);
    (n + a - 1) & !(a - 1)
}
