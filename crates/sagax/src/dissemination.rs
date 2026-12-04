//! Engine export/import helpers for PINC dissemination and cross-node plan sharing.

use std::sync::Arc;

use sagax_cache::cache::{CompileSpec, infer_compile_spec_for_program};
use sagax_cache::{ArtifactOrigin, PlanArtifact, PlanRecord, RecordPins};
use sagax_core::{BYTECODE_VERSION, DataType, Result, SagaxError, SimdTier};
use sagax_data::layout::{FieldEncoding, LayoutEncoding};
use sagax_data::{LayoutId, LayoutRegistry};
use sagax_jit::compiler::TaggedDecodeSpec;
use sagax_plan::{PlanKey, TypeChecker, decode_plan};
use sagax_vm::bytecode::PipelineSource;
use sagax_vm::{BytecodeProgram, BytecodeVerifier, PlanLowerer};

use crate::engine::{Engine, EngineInner};

pub(super) fn infer_engine_compile_spec(
    engine: &EngineInner,
    program: &BytecodeProgram,
    layouts: &LayoutRegistry,
) -> Option<CompileSpec> {
    let is_avx512 = engine.simd.tier == SimdTier::Avx512;
    let spec = infer_compile_spec_for_program(program, is_avx512, engine.force_jit_multi_filter);
    if matches!(
        spec,
        Some(CompileSpec::MultiFilter(_) | CompileSpec::KeyHash(_))
    ) {
        return spec;
    }
    for pipe in &program.pipelines {
        if let PipelineSource::Scan {
            collection,
            projection,
            schema,
            ..
        } = &pipe.source
            && let Some(lspec) = layouts.get(LayoutId::CollectionValue(*collection))
            && let LayoutEncoding::TaggedPartList(hdr) = &lspec.encoding
            && !projection.is_empty()
            && schema[..projection.len()]
                .iter()
                .all(|t| *t == DataType::Int64)
        {
            let mut tags = Vec::with_capacity(projection.len());
            let mut ok = true;
            for fid in projection {
                if let Some(lf) = lspec.fields.iter().find(|f| f.field_id == *fid)
                    && lf.encoding == FieldEncoding::FixedI64Le
                {
                    tags.push(lf.wire_tag);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                return Some(CompileSpec::TaggedDecode(TaggedDecodeSpec {
                    magic: hdr.magic.clone(),
                    has_priority: hdr.has_priority,
                    has_name: hdr.has_name,
                    expected_tags: tags,
                }));
            }
        }
    }
    spec
}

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
        artifact.verify(self.inner.cache.integrity_key())?;

        let catalog = self.inner.catalog.load();
        let dialect = self.inner.dialect.load();

        let spec = decode_plan(&artifact.plan_bytes)?;
        TypeChecker::check(&spec, &**catalog, &**dialect)?;

        let layouts = self.inner.layouts.load();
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

        let program = match origin {
            ArtifactOrigin::RemotePeer => {
                // D12: Never trust remote bytecode or native code; always lower locally.
                Arc::new(PlanLowerer::lower(&spec, &**catalog, &**dialect)?)
            }
            ArtifactOrigin::TrustedSelf | ArtifactOrigin::LocalNode => {
                if let Some(bc_bytes) = &artifact.bytecode_bytes {
                    let decoded = BytecodeProgram::decode(bc_bytes)?;
                    BytecodeVerifier::verify(&decoded)?;
                    Arc::new(decoded)
                } else {
                    Arc::new(PlanLowerer::lower(&spec, &**catalog, &**dialect)?)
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
        if enqueue_compile
            && let Some(cspec) = infer_engine_compile_spec(&self.inner, &program, &layouts)
        {
            let _ = self.inner.cache.request_compile(rec, cspec);
        }
        self.inner
            .cache
            .notify_imported(&key, &artifact.plan_bytes, &program);
        Ok(key)
    }
}
