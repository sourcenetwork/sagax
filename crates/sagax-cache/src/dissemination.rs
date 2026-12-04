//! Portable query plan artifacts and background dissemination callbacks for PINC
//! and cross-node cache sharing.
//!
//! Callbacks fire exclusively from background jobs (`QueryCache::run_job`) and
//! never from worker query paths, preserving thread-per-core latency isolation.

use std::sync::Arc;

use sagax_core::{Digest32, Result, SagaxError};
use sagax_jit::CodeTag;
use sagax_plan::PlanKey;
use sagax_vm::BytecodeProgram;

use crate::record::PlanRecord;

/// Magic header identifying serialized [`PlanArtifact`] envelopes.
pub const PLAN_ARTIFACT_MAGIC: [u8; 4] = *b"SGPA";

/// Wire format version for [`PlanArtifact::encode`] and [`PlanArtifact::decode`].
pub const PLAN_ARTIFACT_VERSION: u16 = 1;

/// Provenance of an imported [`PlanArtifact`] (governs Master Plan D12 trust rules).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactOrigin {
    /// Produced by the local engine instance.
    LocalNode,
    /// Exported by this application or carrying a matching shared integrity MAC.
    TrustedSelf,
    /// Received over the network from an untrusted peer (e.g. via PINC).
    RemotePeer,
}

/// Lifecycle milestone emitted to [`PlanDisseminationCallback`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanEventKind {
    /// Canonical plan lowered to verified bytecode and added to the shared cache.
    Lowered,
    /// Native kernel compiled (and persisted when configured) for a hot plan.
    Compiled,
    /// Previously persisted `.sgax` native kernel verified and loaded from disk.
    LoadedFromDisk,
    /// Portable plan artifact accepted and imported into the local cache.
    ImportedFromPeer,
}

/// Self-contained portable envelope carrying a plan key, canonical plan bytes,
/// optional bytecode/tag metadata, and a BLAKE3 integrity digest or MAC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanArtifact {
    /// Wire envelope version (`PLAN_ARTIFACT_VERSION`).
    pub version: u16,
    /// Canonical lookup key (`catalog_version + layout_digest + dialect_digest + bytecode_ver + plan`).
    pub plan_key: PlanKey,
    /// Canonical binary plan bytes (safe for cross-node re-lowering under D12).
    pub plan_bytes: Vec<u8>,
    /// Optional serialized verified bytecode (only used for `TrustedSelf` / `LocalNode`).
    pub bytecode_bytes: Option<Vec<u8>>,
    /// Optional native code identity tag metadata (informational for diagnostics).
    pub code_tag: Option<CodeTag>,
    /// Unkeyed BLAKE3 digest or keyed BLAKE3 MAC over the payload below `digest`.
    pub digest: Digest32,
    /// True when `digest` is a keyed MAC bound to `CacheConfig::integrity_key`.
    pub keyed_mac: bool,
}

impl PlanArtifact {
    /// Build a signed/hashed portable artifact from components.
    pub fn build(
        plan_key: PlanKey,
        plan_bytes: Vec<u8>,
        bytecode_bytes: Option<Vec<u8>>,
        code_tag: Option<CodeTag>,
        integrity_key: Option<&[u8; 32]>,
    ) -> Self {
        let keyed_mac = integrity_key.is_some();
        let body = encode_artifact_body(
            PLAN_ARTIFACT_VERSION,
            &plan_key,
            &plan_bytes,
            bytecode_bytes.as_deref(),
            code_tag.as_ref(),
            keyed_mac,
        );
        let digest = match integrity_key {
            Some(k) => Digest32::keyed(k, &body),
            None => Digest32::of(&body),
        };
        Self {
            version: PLAN_ARTIFACT_VERSION,
            plan_key,
            plan_bytes,
            bytecode_bytes,
            code_tag,
            digest,
            keyed_mac,
        }
    }

    /// Verify version and integrity digest/MAC against optional local `integrity_key`.
    pub fn verify(&self, integrity_key: Option<&[u8; 32]>) -> Result<()> {
        if self.version != PLAN_ARTIFACT_VERSION {
            return Err(SagaxError::CacheCorrupt(format!(
                "unsupported PlanArtifact version {}",
                self.version
            )));
        }
        let body = encode_artifact_body(
            self.version,
            &self.plan_key,
            &self.plan_bytes,
            self.bytecode_bytes.as_deref(),
            self.code_tag.as_ref(),
            self.keyed_mac,
        );
        let expected = if self.keyed_mac {
            let key = integrity_key.ok_or_else(|| {
                SagaxError::CacheCorrupt(
                    "keyed PlanArtifact received without local integrity key".to_owned(),
                )
            })?;
            Digest32::keyed(key, &body)
        } else {
            Digest32::of(&body)
        };
        if expected != self.digest {
            return Err(SagaxError::CacheCorrupt(
                "PlanArtifact integrity verification failed".to_owned(),
            ));
        }
        Ok(())
    }

    /// Serialize this artifact into canonical little-endian bytes for network/PINC transport.
    pub fn encode(&self) -> Vec<u8> {
        let body = encode_artifact_body(
            self.version,
            &self.plan_key,
            &self.plan_bytes,
            self.bytecode_bytes.as_deref(),
            self.code_tag.as_ref(),
            self.keyed_mac,
        );
        let mut out = Vec::with_capacity(PLAN_ARTIFACT_MAGIC.len() + 32 + body.len());
        out.extend_from_slice(&PLAN_ARTIFACT_MAGIC);
        out.extend_from_slice(&body);
        out.extend_from_slice(self.digest.as_bytes());
        out
    }

    /// Decode a serialized [`PlanArtifact`], checking framing, lengths, and trailing bytes.
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < PLAN_ARTIFACT_MAGIC.len() + 32 {
            return Err(SagaxError::CacheCorrupt(
                "truncated PlanArtifact header".to_owned(),
            ));
        }
        if bytes[..4] != PLAN_ARTIFACT_MAGIC {
            return Err(SagaxError::CacheCorrupt(
                "bad PlanArtifact magic".to_owned(),
            ));
        }
        let split_digest = bytes.len() - 32;
        let body = &bytes[4..split_digest];
        let mut d = [0u8; 32];
        d.copy_from_slice(&bytes[split_digest..]);
        let digest = Digest32(d);

        let mut pos = 0usize;
        let version = read_u16(body, &mut pos)?;
        if version != PLAN_ARTIFACT_VERSION {
            return Err(SagaxError::CacheCorrupt(format!(
                "unsupported PlanArtifact version {version}"
            )));
        }
        let keyed_mac = read_bool(body, &mut pos, "keyed_mac")?;
        let key_bytes = read_len_bytes(body, &mut pos, "plan_key")?;
        let plan_key = PlanKey::from_bytes(&key_bytes);
        let plan_bytes = read_len_bytes(body, &mut pos, "plan_bytes")?;
        let has_bc = read_bool(body, &mut pos, "has_bytecode")?;
        let bytecode_bytes = if has_bc {
            Some(read_len_bytes(body, &mut pos, "bytecode")?)
        } else {
            None
        };
        let has_tag = read_bool(body, &mut pos, "has_tag")?;
        let code_tag = if has_tag {
            let (tag, used) = CodeTag::decode(&body[pos..])?;
            pos += used;
            Some(tag)
        } else {
            None
        };
        if pos != body.len() {
            return Err(SagaxError::CacheCorrupt(format!(
                "trailing {} bytes in PlanArtifact",
                body.len() - pos
            )));
        }
        let artifact = Self {
            version,
            plan_key,
            plan_bytes,
            bytecode_bytes,
            code_tag,
            digest,
            keyed_mac,
        };
        if !keyed_mac {
            artifact.verify(None)?;
        }
        Ok(artifact)
    }
}

/// Event delivered to [`PlanDisseminationCallback::on_plan_event`].
#[derive(Clone, Debug)]
pub struct PlanEvent {
    /// Milestone that triggered this dissemination event.
    pub kind: PlanEventKind,
    /// Portable plan artifact ready to serialize (`artifact.encode()`) and broadcast.
    pub artifact: PlanArtifact,
    /// Native compilation duration in nanoseconds (`0` if not compiled).
    pub compile_ns: u64,
    /// Cumulative executions observed on this node at emission time.
    pub exec_count: u64,
}

/// Callback interface allowing host networking layers (such as PINC in DefraDB)
/// to observe compiled/lowered plans and disseminate them off worker hot paths.
pub trait PlanDisseminationCallback: Send + Sync + 'static {
    /// Fast pre-filter before encoding bytecode/artifact payload.
    fn should_disseminate(&self, _key: &PlanKey, _kind: PlanEventKind) -> bool {
        true
    }

    /// Invoked from background [`crate::QueryCache::run_job`] with the portable artifact.
    fn on_plan_event(&self, event: PlanEvent);
}

/// Closure adapter implementing [`PlanDisseminationCallback`].
pub struct FnPlanCallback<F>(pub F);

impl<F> PlanDisseminationCallback for FnPlanCallback<F>
where
    F: Fn(PlanEvent) + Send + Sync + 'static,
{
    fn on_plan_event(&self, event: PlanEvent) {
        (self.0)(event);
    }
}

pub(crate) fn emit_record_event(
    cb: &Option<Arc<dyn PlanDisseminationCallback>>,
    rec: &PlanRecord,
    kind: PlanEventKind,
    compile_ns: u64,
    integrity_key: Option<&[u8; 32]>,
) {
    let Some(cb) = cb else {
        return;
    };
    if !cb.should_disseminate(&rec.key, kind) {
        return;
    }
    let artifact = artifact_from_record(rec, integrity_key.is_some(), integrity_key);
    cb.on_plan_event(PlanEvent {
        kind,
        artifact,
        compile_ns,
        exec_count: rec
            .counts
            .use_count
            .load(core::sync::atomic::Ordering::Relaxed),
    });
}

pub(crate) fn emit_imported_event(
    cb: &Option<Arc<dyn PlanDisseminationCallback>>,
    key: &PlanKey,
    plan_bytes: &[u8],
    program: &BytecodeProgram,
    integrity_key: Option<&[u8; 32]>,
) {
    let Some(cb) = cb else {
        return;
    };
    if !cb.should_disseminate(key, PlanEventKind::ImportedFromPeer) {
        return;
    }
    let mut bc = Vec::new();
    let bytecode_bytes = BytecodeProgram::encode(program, &mut bc).ok().map(|()| bc);
    let artifact = PlanArtifact::build(
        key.clone(),
        plan_bytes.to_vec(),
        bytecode_bytes,
        None,
        integrity_key,
    );
    cb.on_plan_event(PlanEvent {
        kind: PlanEventKind::ImportedFromPeer,
        artifact,
        compile_ns: 0,
        exec_count: 0,
    });
}

pub(crate) fn artifact_from_record(
    rec: &PlanRecord,
    include_bytecode: bool,
    integrity_key: Option<&[u8; 32]>,
) -> PlanArtifact {
    let bytecode_bytes = if include_bytecode {
        let mut buf = Vec::new();
        BytecodeProgram::encode(&rec.program, &mut buf)
            .ok()
            .map(|()| buf)
    } else {
        None
    };
    let code_tag = rec.native_slot.load().map(|g| g.tag.clone());
    PlanArtifact::build(
        rec.key.clone(),
        rec.plan_bytes.to_vec(),
        bytecode_bytes,
        code_tag,
        integrity_key,
    )
}

fn encode_artifact_body(
    version: u16,
    plan_key: &PlanKey,
    plan_bytes: &[u8],
    bytecode_bytes: Option<&[u8]>,
    code_tag: Option<&CodeTag>,
    keyed_mac: bool,
) -> Vec<u8> {
    let mut body = Vec::with_capacity(64 + plan_key.as_bytes().len() + plan_bytes.len());
    body.extend_from_slice(&version.to_le_bytes());
    body.push(u8::from(keyed_mac));
    write_len_bytes(&mut body, plan_key.as_bytes());
    write_len_bytes(&mut body, plan_bytes);
    match bytecode_bytes {
        Some(bc) => {
            body.push(1);
            write_len_bytes(&mut body, bc);
        }
        None => body.push(0),
    }
    match code_tag {
        Some(tag) => {
            body.push(1);
            tag.encode(&mut body);
        }
        None => body.push(0),
    }
    body
}

fn write_len_bytes(out: &mut Vec<u8>, slice: &[u8]) {
    out.extend_from_slice(&(slice.len() as u32).to_le_bytes());
    out.extend_from_slice(slice);
}

fn read_bool(buf: &[u8], pos: &mut usize, label: &str) -> Result<bool> {
    match read_u8(buf, pos)? {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(SagaxError::CacheCorrupt(format!(
            "non-canonical boolean tag {other} for {label}"
        ))),
    }
}

fn read_u8(buf: &[u8], pos: &mut usize) -> Result<u8> {
    let b = *buf
        .get(*pos)
        .ok_or_else(|| SagaxError::CacheCorrupt("unexpected EOF in PlanArtifact".to_owned()))?;
    *pos += 1;
    Ok(b)
}

fn read_u16(buf: &[u8], pos: &mut usize) -> Result<u16> {
    let end = pos
        .checked_add(2)
        .ok_or_else(|| SagaxError::CacheCorrupt("PlanArtifact offset overflow".to_owned()))?;
    let s = buf
        .get(*pos..end)
        .ok_or_else(|| SagaxError::CacheCorrupt("unexpected EOF in PlanArtifact u16".to_owned()))?;
    *pos = end;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_len_bytes(buf: &[u8], pos: &mut usize, label: &str) -> Result<Vec<u8>> {
    let end_len = pos
        .checked_add(4)
        .ok_or_else(|| SagaxError::CacheCorrupt("PlanArtifact offset overflow".to_owned()))?;
    let len_slice = buf
        .get(*pos..end_len)
        .ok_or_else(|| SagaxError::CacheCorrupt(format!("truncated {label} length")))?;
    let len = u32::from_le_bytes([len_slice[0], len_slice[1], len_slice[2], len_slice[3]]) as usize;
    *pos = end_len;
    let end_data = pos
        .checked_add(len)
        .ok_or_else(|| SagaxError::CacheCorrupt(format!("{label} length overflow")))?;
    let data = buf
        .get(*pos..end_data)
        .ok_or_else(|| SagaxError::CacheCorrupt(format!("truncated {label} payload")))?;
    *pos = end_data;
    Ok(data.to_vec())
}
