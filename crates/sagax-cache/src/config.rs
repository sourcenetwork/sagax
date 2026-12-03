//! Query cache configuration enforcing explicit disk and memory bounds.

use std::path::PathBuf;

use sagax_core::{Result, SagaxError};
use sagax_jit::LoadMode;

/// Default size of one `.sgax` segment file (4 MiB).
pub const DEFAULT_SEGMENT_SIZE: usize = 4 * 1024 * 1024;

/// Minimum number of segments required to form a valid disk cache directory.
pub const MIN_SEGMENTS: u64 = 4;

/// Validated cache configuration built via [`CacheConfig::dir`] or [`CacheConfig::memory`].
#[derive(Clone, Debug)]
pub struct CacheConfig {
    /// Optional cache directory (`None` for memory-only mode).
    pub dir: Option<PathBuf>,
    /// Maximum disk bytes allocated across all live and retiring `.sgax` segments (`0` in memory mode).
    pub max_bytes: u64,
    /// Maximum in-memory bytes for cached plan keys, plan bytes, bytecode, and records.
    pub max_memory: u64,
    /// Fixed byte size of each `.sgax` segment file.
    pub segment_size: usize,
    /// Optional 32-byte key for keyed BLAKE3 integrity MACs on records and code.
    pub integrity_key: Option<[u8; 32]>,
    /// Optional 32-byte key for encrypting stored plan bytes at rest (code remains in clear).
    pub plan_encryption_key: Option<[u8; 32]>,
    /// Optional forced executable load mode (defaults to platform + startup probe).
    pub load_mode: Option<LoadMode>,
    /// Whether to `mlock` mapped/copied code pages where supported.
    pub lock_memory: bool,
    /// Whether to verify all recovered disk code digests at startup rather than lazily on first use.
    pub warm_on_open: bool,
    /// Bounded job queue capacity.
    pub job_queue_cap: usize,
}

impl CacheConfig {
    /// Configure a persistent `.sgax` directory cache. Both `max_bytes` and `max_memory` are required.
    pub fn dir(path: impl Into<PathBuf>) -> DirCacheBuilder {
        DirCacheBuilder {
            dir: path.into(),
            max_bytes: None,
            max_memory: None,
            segment_size: DEFAULT_SEGMENT_SIZE,
            integrity_key: None,
            plan_encryption_key: None,
            load_mode: None,
            lock_memory: false,
            warm_on_open: false,
            job_queue_cap: 1024,
        }
    }

    /// Configure a memory-only query cache (no disk files, used in browsers or ephemeral hosts).
    pub fn memory() -> MemCacheBuilder {
        MemCacheBuilder {
            max_memory: None,
            integrity_key: None,
            load_mode: None,
            lock_memory: false,
            job_queue_cap: 1024,
        }
    }
}

/// Builder helper alias for documentation clarity.
pub type CacheConfigBuilder = DirCacheBuilder;

/// Typestate-like builder for directory-backed cache requiring both `max_bytes` and `max_memory`.
#[derive(Clone, Debug)]
pub struct DirCacheBuilder {
    dir: PathBuf,
    max_bytes: Option<u64>,
    max_memory: Option<u64>,
    segment_size: usize,
    integrity_key: Option<[u8; 32]>,
    plan_encryption_key: Option<[u8; 32]>,
    load_mode: Option<LoadMode>,
    lock_memory: bool,
    warm_on_open: bool,
    job_queue_cap: usize,
}

impl DirCacheBuilder {
    /// Set maximum on-disk byte cap across all `.sgax` segments (required).
    pub fn max_bytes(mut self, bytes: u64) -> Self {
        self.max_bytes = Some(bytes);
        self
    }

    /// Set maximum in-memory byte cap for cached plan records (required).
    pub fn max_memory(mut self, bytes: u64) -> Self {
        self.max_memory = Some(bytes);
        self
    }

    /// Override segment file size in bytes (must be at least 16 KiB and page-aligned).
    pub fn segment_size(mut self, bytes: usize) -> Self {
        self.segment_size = bytes;
        self
    }

    /// Supply a 32-byte keyed MAC secret for segment record and code authentication.
    pub fn integrity_key(mut self, key: [u8; 32]) -> Self {
        self.integrity_key = Some(key);
        self
    }

    /// Supply a 32-byte encryption key for plan bytes stored in `.sgax` segments.
    pub fn plan_encryption_key(mut self, key: [u8; 32]) -> Self {
        self.plan_encryption_key = Some(key);
        self
    }

    /// Override the executable code load mode (otherwise resolved by startup probe).
    pub fn load_mode(mut self, mode: LoadMode) -> Self {
        self.load_mode = Some(mode);
        self
    }

    /// Lock resident code pages in memory where permitted (`mlock`).
    pub fn lock_memory(mut self, lock: bool) -> Self {
        self.lock_memory = lock;
        self
    }

    /// Eagerly verify every recovered record's native code digest on startup.
    pub fn warm_on_open(mut self, warm: bool) -> Self {
        self.warm_on_open = warm;
        self
    }

    /// Configure the bounded background job queue capacity.
    pub fn job_queue_cap(mut self, cap: usize) -> Self {
        self.job_queue_cap = cap.max(16);
        self
    }

    /// Validate and construct [`CacheConfig`].
    pub fn build(self) -> Result<CacheConfig> {
        let max_bytes = self.max_bytes.ok_or_else(|| {
            SagaxError::InvalidCacheConfig("max_bytes is required for directory cache".to_owned())
        })?;
        let max_memory = self.max_memory.ok_or_else(|| {
            SagaxError::InvalidCacheConfig("max_memory is required for directory cache".to_owned())
        })?;
        let page = sagax_jit::loader::os_page_size() as usize;
        if self.segment_size < 16 * 1024 || !self.segment_size.is_multiple_of(page) {
            return Err(SagaxError::InvalidCacheConfig(format!(
                "segment_size ({}) must be at least 16384 bytes and a multiple of OS page size ({page})",
                self.segment_size
            )));
        }
        let min_bytes = (self.segment_size as u64).saturating_mul(MIN_SEGMENTS);
        if max_bytes < min_bytes {
            return Err(SagaxError::InvalidCacheConfig(format!(
                "max_bytes ({max_bytes}) is below minimum for {MIN_SEGMENTS} segments ({min_bytes} bytes)"
            )));
        }
        if max_memory == 0 {
            return Err(SagaxError::InvalidCacheConfig(
                "max_memory must be greater than zero".to_owned(),
            ));
        }
        Ok(CacheConfig {
            dir: Some(self.dir),
            max_bytes,
            max_memory,
            segment_size: self.segment_size,
            integrity_key: self.integrity_key,
            plan_encryption_key: self.plan_encryption_key,
            load_mode: self.load_mode,
            lock_memory: self.lock_memory,
            warm_on_open: self.warm_on_open,
            job_queue_cap: self.job_queue_cap,
        })
    }
}

/// Builder for memory-only query cache requiring `max_memory`.
#[derive(Clone, Debug)]
pub struct MemCacheBuilder {
    max_memory: Option<u64>,
    integrity_key: Option<[u8; 32]>,
    load_mode: Option<LoadMode>,
    lock_memory: bool,
    job_queue_cap: usize,
}

impl MemCacheBuilder {
    /// Set maximum in-memory byte cap for cached plan records (required).
    pub fn max_memory(mut self, bytes: u64) -> Self {
        self.max_memory = Some(bytes);
        self
    }

    /// Supply a 32-byte keyed MAC secret for integrity checks.
    pub fn integrity_key(mut self, key: [u8; 32]) -> Self {
        self.integrity_key = Some(key);
        self
    }

    /// Override load mode (only `Copied` or `InterpreterOnly` apply in memory-only mode).
    pub fn load_mode(mut self, mode: LoadMode) -> Self {
        self.load_mode = Some(mode);
        self
    }

    /// Lock anonymous native code pages in memory where permitted (`mlock`).
    pub fn lock_memory(mut self, lock: bool) -> Self {
        self.lock_memory = lock;
        self
    }

    /// Set job queue capacity.
    pub fn job_queue_cap(mut self, cap: usize) -> Self {
        self.job_queue_cap = cap.max(16);
        self
    }

    /// Validate and construct [`CacheConfig`].
    pub fn build(self) -> Result<CacheConfig> {
        let max_memory = self.max_memory.ok_or_else(|| {
            SagaxError::InvalidCacheConfig("max_memory is required for memory cache".to_owned())
        })?;
        if max_memory == 0 {
            return Err(SagaxError::InvalidCacheConfig(
                "max_memory must be greater than zero".to_owned(),
            ));
        }
        Ok(CacheConfig {
            dir: None,
            max_bytes: 0,
            max_memory,
            segment_size: DEFAULT_SEGMENT_SIZE,
            integrity_key: self.integrity_key,
            plan_encryption_key: None,
            load_mode: self.load_mode,
            lock_memory: self.lock_memory,
            warm_on_open: false,
            job_queue_cap: self.job_queue_cap,
        })
    }
}
