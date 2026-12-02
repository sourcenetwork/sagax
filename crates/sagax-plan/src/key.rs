//! Canonical plan key combining catalog version, layout digest, dialect digest,
//! bytecode version, and canonical plan bytes.
//!
//! Implementing `Borrow<[u8]>` allows `kovan_map::HopscotchMap` lookups directly
//! against a scratch slice on the worker with zero heap allocation or copy.

use core::borrow::Borrow;
use core::hash::{Hash, Hasher};

use sagax_core::{BYTECODE_VERSION, Digest32};

/// Header length in bytes before the canonical plan bytes begin:
/// 8 (catalog_version) + 32 (layout_digest) + 32 (dialect_digest) + 4 (bytecode_version).
pub const PLAN_KEY_HEADER_LEN: usize = 76;

/// Owned canonical lookup key stored in the shared query cache index and `.sgax` records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanKey {
    bytes: Box<[u8]>,
}

impl PlanKey {
    /// Write the canonical lookup key directly into `scratch` without extra allocations.
    pub fn write_into(
        scratch: &mut Vec<u8>,
        catalog_version: u64,
        layout_digest: Digest32,
        dialect_digest: Digest32,
        canonical_plan_bytes: &[u8],
    ) {
        scratch.clear();
        scratch.reserve(PLAN_KEY_HEADER_LEN + canonical_plan_bytes.len());
        scratch.extend_from_slice(&catalog_version.to_le_bytes());
        scratch.extend_from_slice(layout_digest.as_bytes());
        scratch.extend_from_slice(dialect_digest.as_bytes());
        scratch.extend_from_slice(&BYTECODE_VERSION.to_le_bytes());
        scratch.extend_from_slice(canonical_plan_bytes);
    }

    /// Fill an already-reserved 76-byte key header at the start of `buf` in place (zero copies/allocations).
    pub fn fill_header(
        buf: &mut [u8],
        catalog_version: u64,
        layout_digest: Digest32,
        dialect_digest: Digest32,
    ) -> bool {
        if buf.len() < PLAN_KEY_HEADER_LEN {
            return false;
        }
        buf[0..8].copy_from_slice(&catalog_version.to_le_bytes());
        buf[8..40].copy_from_slice(layout_digest.as_bytes());
        buf[40..72].copy_from_slice(dialect_digest.as_bytes());
        buf[72..76].copy_from_slice(&BYTECODE_VERSION.to_le_bytes());
        true
    }

    /// Construct an owned [`PlanKey`] by copying raw key bytes once (used only on cache miss).
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            bytes: bytes.to_vec().into_boxed_slice(),
        }
    }

    /// Return the full key byte slice.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Extract the catalog version embedded in the key header, if valid.
    pub fn catalog_version(&self) -> Option<u64> {
        let head = self.bytes.get(..8)?;
        Some(u64::from_le_bytes([
            head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
        ]))
    }

    /// Extract the layout digest embedded in the key header, if valid.
    pub fn layout_digest(&self) -> Option<Digest32> {
        let slice = self.bytes.get(8..40)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(slice);
        Some(Digest32(out))
    }

    /// Extract the dialect digest embedded in the key header, if valid.
    pub fn dialect_digest(&self) -> Option<Digest32> {
        let slice = self.bytes.get(40..72)?;
        let mut out = [0u8; 32];
        out.copy_from_slice(slice);
        Some(Digest32(out))
    }

    /// Extract the bytecode version embedded in the key header, if valid.
    pub fn bytecode_version(&self) -> Option<u32> {
        let slice = self.bytes.get(72..76)?;
        Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
    }

    /// Slice containing only the canonical plan bytes after the 76-byte header.
    pub fn plan_bytes(&self) -> Option<&[u8]> {
        self.bytes.get(PLAN_KEY_HEADER_LEN..)
    }
}

impl Borrow<[u8]> for PlanKey {
    fn borrow(&self) -> &[u8] {
        &self.bytes
    }
}

impl Hash for PlanKey {
    fn hash<H>(&self, state: &mut H)
    where
        H: Hasher,
    {
        self.bytes.as_ref().hash(state);
    }
}
