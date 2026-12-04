//! A run and its driver stay small: the reusable buffers live in the workspace's boxed scratch.

use sagax::{QueryRun, Workspace};
use sagax_vm::PipelineDriver;

#[test]
fn run_and_driver_stay_small() {
    // The host moves a `QueryRun` by value from `start_in_workspace` to `recycle_into`; the bound
    // keeps that move to a few cache lines instead of the kilobytes of pooled buffers.
    assert!(size_of::<QueryRun<'static>>() <= 640, "QueryRun grew");
    assert!(
        size_of::<PipelineDriver<'static>>() <= 384,
        "PipelineDriver grew"
    );
    // A workspace holds its scratch behind one pointer.
    assert!(size_of::<Workspace>() <= 128, "Workspace grew");
}
