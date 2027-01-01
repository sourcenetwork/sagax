//! Engine export/import helpers for PINC dissemination and cross-node plan sharing.

use std::sync::Arc;

use sagax_cache::{ArtifactOrigin, PlanArtifact, PlanRecord, RecordPins};
use sagax_core::{BYTECODE_VERSION, Result, SagaxError};
use sagax_plan::{PlanKey, TypeChecker, decode_plan};
use sagax_vm::{BytecodeProgram, BytecodeVerifier, PlanLowerer};

use crate::engine::Engine;

impl Engine {
    /// Export hot cached plans meeting `min_exec_count` as portable [`PlanArtifact`] envelopes
    /// suitable for PINC gossip or installer bundles.
    pub fn export_hot_plans(
        &self,
        min_exec_count: u64,
        include_bytecode: bool,
    ) -> Vec<PlanArtifact> {
        self.inner
            .cache
            .export_records(min_exec_count, include_bytecode)
    }

    /// Export a single cached plan by [`PlanKey`] as a portable [`PlanArtifact`].
    pub fn export_plan_by_key(
        &self,
        key: &PlanKey,
        include_bytecode: bool,
    ) -> Option<PlanArtifact> {
        self.inner.cache.export_record_by_key(key, include_bytecode)
    }

    /// Import a portable [`PlanArtifact`] into the shared cache enforcing Master Plan D12:
    ///
    /// - `RemotePeer`: ignores remote bytecode/native code, verifies `plan_bytes`, runs
    ///   [`TypeChecker::check`], lowers locally via [`PlanLowerer::lower`], verifies bytecode,
    ///   and queues background insertion + optional local native compilation.
    /// - `TrustedSelf` / `LocalNode`: accepts verified local bytecode if present (after
    ///   [`BytecodeVerifier::verify`]), otherwise lowers from `plan_bytes`.
    pub fn import_plan_artifact(
        &self,
        artifact: &PlanArtifact,
        origin: ArtifactOrigin,
        enqueue_compile: bool,
    ) -> Result<PlanKey> {
        self.inner.cache.ensure_open()?;
        artifact.verify(self.inner.cache.integrity_key())?;

        // Clone the snapshot Arcs and drop kovan guards before decoding, lowering, or invoking
        // user dissemination callbacks.
        let catalog = Arc::clone(&*self.inner.catalog.load());
        let dialect = Arc::clone(&*self.inner.dialect.load());
        let layouts = Arc::clone(&*self.inner.layouts.load());

        let spec = decode_plan(&artifact.plan_bytes)?;
        TypeChecker::check(&spec, &*catalog, &*dialect)?;

        let mut key_buf = Vec::new();
        PlanKey::write_into(
            &mut key_buf,
            catalog.version(),
            layouts.digest(),
            dialect.digest(),
            &artifact.plan_bytes,
        );
        let key = PlanKey::from_bytes(&key_buf);
        if key.bytecode_version() != Some(BYTECODE_VERSION) {
            return Err(SagaxError::InvalidPlan(
                "bytecode version mismatch".to_owned(),
            ));
        }

        let expected = PlanLowerer::lower(&spec, &*catalog, &*dialect)?;
        let program = match origin {
            ArtifactOrigin::RemotePeer => {
                // D12: Never trust remote bytecode or native code; always lower locally.
                Arc::new(expected)
            }
            ArtifactOrigin::TrustedSelf | ArtifactOrigin::LocalNode => {
                if artifact.plan_key == key
                    && let Some(bc_bytes) = &artifact.bytecode_bytes
                {
                    let decoded = BytecodeProgram::decode(bc_bytes)?;
                    BytecodeVerifier::verify(&decoded)?;
                    if decoded.gate_signature() != expected.gate_signature() {
                        return Err(SagaxError::BytecodeVerify(
                            "imported bytecode access gates do not match the plan".to_owned(),
                        ));
                    }
                    Arc::new(decoded)
                } else {
                    Arc::new(expected)
                }
            }
        };

        let mut enc_bc = Vec::new();
        BytecodeProgram::encode(&program, &mut enc_bc)?;
        let rec = Arc::new(PlanRecord::new(
            key.clone(),
            artifact.plan_bytes.clone().into_boxed_slice(),
            Arc::clone(&program),
            enc_bc.len(),
            RecordPins {
                dialect: Arc::clone(&dialect),
                layouts: Arc::clone(&layouts),
            },
        ));
        let rec = self.inner.cache.register_or_get(rec);
        self.inner.cache.ensure_open()?;
        if enqueue_compile {
            let _ = self.inner.cache.request_compile(rec);
        }
        self.inner
            .cache
            .notify_imported(&key, &artifact.plan_bytes, &program);
        Ok(key)
    }
}
