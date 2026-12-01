https://github.com/bytecodealliance/wasmtime/tree/main/cranelift/codegen/meta/src (isa/x86.rs, isa/arm64.rs, isa/riscv64.rs, isa/s390x.rs, shared/settings.rs)

- x86: 20 feature flags (has_sse3 ... has_avx512vnni, has_popcnt, has_bmi1/2, has_lzcnt), all default false; 'baseline' preset enables nothing; x86-64-v2 preset = sse42 && popcnt && cmpxchg16b (isa/x86.rs).
- x86: no setting for CET, IBT or endbr64 (isa/x86.rs).
- x64 backend refuses the x32 ABI: 'the x32 ABI is not supported' (isa/x64/mod.rs new_with_flags).
- arm64: has_lse, has_pauth, has_fp16, has_dotprod, has_i8mm, sign_return_address(_all, _with_bkey), use_bti 'Use Branch Target Identification (FEAT_BTI) instructions', use_csdb; all default false (isa/arm64.rs).
- riscv64: 'We target a minimum of riscv64g'; has_m, has_a, has_f, has_d, has_zicsr, has_zifencei default true; C, V, Zb* optional (isa/riscv64.rs).
- s390x: 'The baseline architecture for cranelift is z14 (arch12)'; presets arch13/z15 up to arch15/z17 (isa/s390x.rs).
- shared: preserve_frame_pointers default false; unwind_info default true 'allows for the debugger to trace frames'; enable_probestack default false; is_pic default false (shared/settings.rs).
