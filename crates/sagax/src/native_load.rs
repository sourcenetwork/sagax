//! Native stage entry binding helpers shared by [`crate::engine`] and [`crate::single_doc`].

use sagax_cache::{EntryRef, LoadedKernel};
use sagax_core::Result;
use sagax_data::native::{NativePlan, NativeStageFn};
use sagax_jit::KernelClass;
use sagax_vm::PipelineDriver;
use sagax_vm::state::{MultiFilterFn, StageEntry, StageFn, StageTable, TaggedDecodeFn};

use crate::engine::EngineInner;

/// The stage entries of `kernel`, a kernel read from a record's native slot, each with its entry
/// point typed by the signature of its class.
fn stage_entries(kernel: &LoadedKernel) -> impl ExactSizeIterator<Item = StageEntry> + '_ {
    kernel.entries.iter().map(|entry| StageEntry {
        op_index: entry.op_index,
        class: entry.class,
        form: entry.form,
        // SAFETY: every caller passes the kernel of a native slot, checked when it was published.
        func: unsafe { stage_fn(kernel, entry) },
    })
}

/// Load the entries of `kernel` into the stage table of `driver`, with the context of the engine's
/// helper table. The kernel is read under the caller's guard and not kept: only entry points are
/// copied, into rows the ledger already holds, so a warm tier switch allocates nothing.
pub(crate) fn load_kernel(
    engine: &EngineInner,
    driver: &mut PipelineDriver<'_>,
    kernel: &LoadedKernel,
) -> Result<()> {
    driver.load_native(
        &engine.ledger,
        engine.helpers.native_ctx(),
        stage_entries(kernel),
    )
}

/// Fill `table` for one single-document call: the rows of the record's plan, and the entries of
/// its code when `kernel` is loaded. The table keeps nothing from an earlier call, and a table
/// still holding the rows and entries of this kernel (one generation, one number per publish) is
/// left as it is. A refusal of the ledger leaves the call interpreted and is counted.
pub(crate) fn fill_single_stages(
    engine: &EngineInner,
    table: &mut StageTable,
    plan: Option<&NativePlan>,
    kernel: Option<&LoadedKernel>,
) {
    let generation = kernel.map_or(0, |k| k.generation);
    if generation != 0 && table.filled_for() == generation {
        return;
    }
    let filled = table
        .set_plan(&engine.ledger, plan.map_or(&[], |p| &p.entries))
        .and_then(|()| match kernel {
            Some(k) => table.load(
                &engine.ledger,
                engine.helpers.native_ctx(),
                stage_entries(k),
            ),
            None => {
                table.unload();
                Ok(())
            }
        });
    match filled {
        Ok(()) => table.mark_filled(generation),
        Err(_) => {
            table.unload();
            engine.cache.note_native_refusal();
        }
    }
}

/// The entry point of `entry`, typed by the signature of its class.
///
/// # Safety
/// `kernel` was read from a record's native slot, so its entries were checked.
unsafe fn stage_fn(kernel: &LoadedKernel, entry: &EntryRef) -> StageFn {
    // SAFETY: the offsets were checked at publish, and the entry's class names the signature the
    // compiler gave the function at `ptr`.
    unsafe {
        let ptr = kernel.entry_ptr(entry);
        match entry.class {
            KernelClass::MultiFilter => {
                StageFn::MultiFilter(core::mem::transmute::<*const u8, MultiFilterFn>(ptr))
            }
            KernelClass::LayoutDecode => {
                StageFn::TaggedDecode(core::mem::transmute::<*const u8, TaggedDecodeFn>(ptr))
            }
            KernelClass::LayoutWalk | KernelClass::FilterLoop | KernelClass::KeyLoop => {
                StageFn::Stage(core::mem::transmute::<*const u8, NativeStageFn>(ptr))
            }
        }
    }
}
