//! Native code identity tag verifying helper ABI, codegen epoch, Cranelift settings,
//! target triple, CPU features, and OS page size.

use sagax_core::{CODEGEN_EPOCH, Digest32, Result, SagaxError};

use crate::helpers::helper_table_digest;

/// Version label for the pinned Cranelift backend.
pub const CRANALIFT_VERSION_TAG: &str = "cranelift-0.137.2";

/// Full tag stamped onto every compiled native kernel and `.sgax` native code entry.
///
/// Native code is executed ONLY when every field of its [`CodeTag`] matches the
/// running process exactly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeTag {
    /// Digest of [`crate::HelperTable`] field order and signatures.
    pub helper_table_digest: Digest32,
    /// `sagax` code generation ABI epoch.
    pub codegen_epoch: u32,
    /// Cranelift crate version string.
    pub cranelift_version: String,
    /// Serialized Cranelift settings (opt_level, regalloc, verifier, flags).
    pub cranelift_settings: String,
    /// Target triple string.
    pub target_triple: String,
    /// Enabled target CPU feature flags.
    pub cpu_features: String,
    /// OS virtual memory page size in bytes.
    pub page_size: u32,
}

impl CodeTag {
    /// Construct the [`CodeTag`] describing the running process and Cranelift settings.
    pub fn current(cranelift_settings: &str, target_triple: &str, cpu_features: &str) -> Self {
        Self {
            helper_table_digest: helper_table_digest(),
            codegen_epoch: CODEGEN_EPOCH,
            cranelift_version: CRANALIFT_VERSION_TAG.to_owned(),
            cranelift_settings: cranelift_settings.to_owned(),
            target_triple: target_triple.to_owned(),
            cpu_features: cpu_features.to_owned(),
            page_size: crate::loader::os_page_size(),
        }
    }

    /// Encode this tag into deterministic canonical bytes.
    pub fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(self.helper_table_digest.as_bytes());
        out.extend_from_slice(&self.codegen_epoch.to_le_bytes());
        write_str(out, &self.cranelift_version);
        write_str(out, &self.cranelift_settings);
        write_str(out, &self.target_triple);
        write_str(out, &self.cpu_features);
        out.extend_from_slice(&self.page_size.to_le_bytes());
    }

    /// Decode a [`CodeTag`] from `bytes`, returning `(tag, bytes_consumed)`.
    pub fn decode(bytes: &[u8]) -> Result<(Self, usize)> {
        let mut pos = 0usize;
        let digest_bytes = bytes
            .get(pos..pos + 32)
            .ok_or_else(|| SagaxError::CacheCorrupt("truncated CodeTag digest".to_owned()))?;
        pos += 32;
        let mut d = [0u8; 32];
        d.copy_from_slice(digest_bytes);
        let helper_table_digest = Digest32(d);
        let codegen_epoch = read_u32(bytes, &mut pos)?;
        let cranelift_version = read_str(bytes, &mut pos)?;
        let cranelift_settings = read_str(bytes, &mut pos)?;
        let target_triple = read_str(bytes, &mut pos)?;
        let cpu_features = read_str(bytes, &mut pos)?;
        let page_size = read_u32(bytes, &mut pos)?;
        Ok((
            Self {
                helper_table_digest,
                codegen_epoch,
                cranelift_version,
                cranelift_settings,
                target_triple,
                cpu_features,
                page_size,
            },
            pos,
        ))
    }

    /// Returns `true` when `self` matches `expected` on every single field.
    pub fn matches(&self, expected: &Self) -> bool {
        self == expected
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    let s = bytes
        .get(*pos..*pos + 4)
        .ok_or_else(|| SagaxError::CacheCorrupt("truncated u32 in CodeTag".to_owned()))?;
    *pos += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_str(bytes: &[u8], pos: &mut usize) -> Result<String> {
    let len = read_u32(bytes, pos)? as usize;
    let end = (*pos)
        .checked_add(len)
        .ok_or_else(|| SagaxError::CacheCorrupt("CodeTag string overflow".to_owned()))?;
    let raw = bytes
        .get(*pos..end)
        .ok_or_else(|| SagaxError::CacheCorrupt("truncated CodeTag string".to_owned()))?;
    *pos = end;
    core::str::from_utf8(raw)
        .map(str::to_owned)
        .map_err(|_| SagaxError::CacheCorrupt("non-UTF8 string in CodeTag".to_owned()))
}
