//! The shared plugs and program a driver reads, owned (one `Arc` each) or borrowed from a holder
//! that outlives the run, so a run started from a held plan clones none of them for the driver
//! itself.

use std::collections::VecDeque;
use std::sync::Arc;

use sagax_core::{Dialect, KeyBounds, Ledger, ParamValue, Result, SagaxError, SpillStore};
use sagax_data::{FallbackDecoder, LayoutRegistry};
use sagax_simd::SimdTable;

use crate::handle::Shared;

use super::{DriverCore, DriverScratch, PipelineDriver};
use crate::blocking::{RankFusionState, SetOpState};
use crate::bytecode::BytecodeProgram;
use crate::state::{ExecutionKnobs, NativeHooks};

/// The program and plugs one driver runs against. Build it with [`DriverEnv::owned`] to hand the
/// driver its own handles, or [`DriverEnv::borrowed`] to read the holder's without a clone.
pub struct DriverEnv<'e> {
    pub(super) program: Shared<'e, BytecodeProgram>,
    pub(super) dialect: Shared<'e, dyn Dialect>,
    pub(super) layouts: Shared<'e, LayoutRegistry>,
    pub(super) fallback: Option<Shared<'e, dyn FallbackDecoder>>,
    pub(super) key_bounds: Option<Shared<'e, dyn KeyBounds>>,
    pub(super) ledger: Shared<'e, dyn Ledger>,
    /// The holder's ledger handle for a borrowed environment; an owned one keeps its own in `ledger`.
    ledger_arc: Option<&'e Arc<dyn Ledger>>,
    pub(super) spill: Shared<'e, dyn SpillStore>,
}

impl DriverEnv<'static> {
    /// An environment owning one handle to each of its parts.
    pub fn owned(
        program: Arc<BytecodeProgram>,
        dialect: Arc<dyn Dialect>,
        layouts: Arc<LayoutRegistry>,
        fallback: Option<Arc<dyn FallbackDecoder>>,
        key_bounds: Option<Arc<dyn KeyBounds>>,
        ledger: Arc<dyn Ledger>,
        spill: Arc<dyn SpillStore>,
    ) -> Self {
        Self {
            program: Shared::owned(program),
            dialect: Shared::owned(dialect),
            layouts: Shared::owned(layouts),
            fallback: fallback.map(Shared::owned),
            key_bounds: key_bounds.map(Shared::owned),
            ledger: Shared::owned(ledger),
            ledger_arc: None,
            spill: Shared::owned(spill),
        }
    }
}

impl<'e> DriverEnv<'e> {
    /// An environment reading the holder's handles: the driver clones none of them.
    pub fn borrowed(
        program: &'e Arc<BytecodeProgram>,
        dialect: &'e Arc<dyn Dialect>,
        layouts: &'e Arc<LayoutRegistry>,
        fallback: Option<&'e Arc<dyn FallbackDecoder>>,
        key_bounds: Option<&'e Arc<dyn KeyBounds>>,
        ledger: &'e Arc<dyn Ledger>,
        spill: &'e Arc<dyn SpillStore>,
    ) -> Self {
        Self {
            program: Shared::borrowed(program),
            dialect: Shared::borrowed(dialect),
            layouts: Shared::borrowed(layouts),
            fallback: fallback.map(Shared::borrowed),
            key_bounds: key_bounds.map(Shared::borrowed),
            ledger: Shared::borrowed(ledger),
            ledger_arc: Some(ledger),
            spill: Shared::borrowed(spill),
        }
    }
}

impl<'p> PipelineDriver<'p> {
    /// Construct a driver reading `env` (see [`DriverEnv::borrowed`] for a run that clones none
    /// of the holder's handles) and reusing worker-owned [`DriverScratch`].
    pub fn with_env(
        env: DriverEnv<'p>,
        params: &'p [ParamValue<'p>],
        simd: SimdTable,
        knobs: ExecutionKnobs,
        native: NativeHooks,
        soft_spill_budget: usize,
        scratch: Box<DriverScratch<'static>>,
    ) -> Result<Self> {
        let DriverEnv {
            program,
            dialect,
            layouts,
            fallback,
            key_bounds,
            ledger,
            ledger_arc,
            spill,
        } = env;
        let mut scratch = scratch.for_run();
        scratch.prepare_for_run(&program, params, knobs, native, simd)?;
        let ledger_arc = ledger_arc.or_else(|| ledger.kept()).ok_or_else(|| {
            SagaxError::Execution("the driver environment has no ledger handle".to_owned())
        })?;
        scratch.mem.bind(ledger_arc)?;
        scratch.group_mem.bind(ledger_arc)?;
        scratch.bind_ledger(ledger_arc)?;

        let join_tables = (0..program.num_join_tables).map(|_| None).collect();
        let nest_states = (0..program.num_nest_states).map(|_| None).collect();
        let set_states = (0..program.num_set_states)
            .map(|_| Some(SetOpState::new_with_ledger(ledger.clone())))
            .collect();
        let rf_states = (0..program.num_rf_states)
            .map(|_| Some(RankFusionState::new_with_ledger(ledger.clone())))
            .collect();

        let core = DriverCore {
            params,
            dialect,
            layouts,
            fallback,
            key_bounds,
            ledger,
            spill,
            scratch,
            join_tables,
            nest_states,
            set_states,
            rf_states,
            source_eof: false,
            page_cursor: 0,
            scan_rows_seen: 0,
            pending_chunks: VecDeque::new(),
            limit_stopped_at: None,
            pipeline_checked: false,
            started: false,
            soft_spill_budget,
            access_mode: super::AccessGateMode::default(),
        };
        Ok(Self { program, core })
    }
}
