https://github.com/bytecodealliance/wasmtime/tree/main/cranelift/codegen/src/isa (call_conv.rs, aarch64/abi.rs, x64/mod.rs, unwind.rs)

- CallConv variants: Fast, Tail, SystemV, WindowsFastcall ('also used for x64 and ARM'), AppleAarch64, Probestack, Winch, PreserveAll (call_conv.rs).
- triple_default maps the target's default convention to SystemV, AppleAarch64 or WindowsFastcall; anything else is unimplemented!() (call_conv.rs).
- aarch64 ABI: x18 never allocated ('x18 could be used by the platform to carry inter-procedural state'); Apple deviations handled (sub-8-byte stack slots, no Stage C.8, caller-side extension); no WindowsFastcall-specific branch in the file (aarch64/abi.rs).
- aarch64 BTI: prologue pushes Inst::Bti { targets: C } when use_bti; 'PACIASP and PACIBSP are implicit BTI C landing pads' (aarch64/abi.rs).
- Unwind formats: SystemV (CFA), WindowsX64, WindowsArm64, all behind the 'unwind' feature (unwind.rs).
- x64 emit_unwind_info dispatches on UnwindInfoKind::SystemV or ::Windows (x64/mod.rs).
