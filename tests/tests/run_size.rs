//! A run and its driver stay small: the reusable buffers live in the workspace's boxed scratch.

use sagax::{QueryRun, Workspace};
use sagax_vm::PipelineDriver;

#[test]
fn run_and_driver_stay_small() {
    // The host moves a `QueryRun` by value; the bound keeps that to a few cache lines.
    assert!(size_of::<QueryRun<'static>>() <= 568, "QueryRun grew");
    assert!(
        size_of::<PipelineDriver<'static>>() <= 304,
        "PipelineDriver grew"
    );
    // A workspace holds its scratch behind one pointer.
    assert!(size_of::<Workspace>() <= 56, "Workspace grew");
}
