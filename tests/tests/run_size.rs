//! A run and its driver stay small: the reusable buffers live in the workspace's boxed scratch.

use sagax::{QueryRun, Workspace};
use sagax_vm::PipelineDriver;

#[test]
fn run_and_driver_stay_small() {
    // The host moves a `QueryRun` by value; the bounds are the sizes reached, so any growth is
    // a visible edit to this file. A `QueryRun` is a driver, the kernel generation, the shadow
    // recorder and a few pointers; it holds no kernel (a `LoadedKernel` was 168 bytes of it).
    assert!(size_of::<QueryRun<'static>>() <= 560, "QueryRun grew");
    assert!(
        size_of::<PipelineDriver<'static>>() <= 400,
        "PipelineDriver grew"
    );
    // A workspace holds its scratch behind one pointer, and three counters.
    assert!(size_of::<Workspace>() <= 80, "Workspace grew");
}
