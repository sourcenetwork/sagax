//! Every entry of a compiled plan starts on the 32-byte boundary the loop placement assumes, so
//! the placement chosen for a function holds wherever the plan puts it.

use sagax_data::native::{KernelClass, KeyKind, KeyShape, NativePlan, NativeStage};
use sagax_jit::{JitCompiler, StageShape};

#[test]
fn every_entry_of_a_plan_starts_on_a_32_byte_boundary() {
    let Ok(comp) = JitCompiler::new() else {
        return;
    };
    let shapes = [
        KeyShape::same_sides(vec![KeyKind::Int64]),
        KeyShape::same_sides(vec![KeyKind::Int64, KeyKind::Int64]),
        KeyShape::same_sides(vec![KeyKind::Float64]),
    ];
    let plan = NativePlan {
        entries: (0..3)
            .map(|i| NativeStage::new(i, KernelClass::KeyLoop))
            .collect(),
    };
    let stage_shapes: Vec<_> = shapes.iter().map(StageShape::KeyLoop).collect();
    let compiled = comp
        .compile_plan(&plan, &stage_shapes)
        .expect("the key loops compile");
    assert_eq!(compiled.entries.len(), 3);
    for e in compiled.entries.iter() {
        assert_eq!(e.offset % 32, 0, "{e:?}");
    }
}
