https://github.com/bytecodealliance/wasmtime/tree/main/crates/jit-icache-coherence/src (lib.rs, libc.rs, libc/aarch64.rs, libc/aarch64_apple.rs, libc/membarrier.rs, libc/riscv64_linux.rs, win.rs)

- Call clear_cache on every page of new code, then pipeline_flush_mt in multi-threaded programs, 'in that order' (lib.rs docs).
- 'On fully coherent architectures (X86, S390X)' data and instruction caches are always in sync; aarch64 is not (lib.rs docs).
- Linux/Android aarch64 pipeline_flush_mt: membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED_SYNC_CORE); on EPERM register then retry; on EINVAL (kernel < 4.16) fall back to MEMBARRIER_CMD_GLOBAL (since 4.3) (libc/membarrier.rs).
- aarch64 clear_cache: dc cvau, dsb ish, ic ivau, isb, by line sizes from CTR_EL0, skipping the clean when IDC and the invalidate when DIC (libc/aarch64.rs).
- Apple aarch64: 'Reading CTR_EL0 at EL0 gets SIGILL on macOS', so it calls sys_icache_invalidate, which carries Apple's errata workarounds (libc/aarch64_apple.rs).
- riscv64 Linux: riscv_flush_icache syscall (244 + 15); fence.i only in a one-core build (libc/riscv64_linux.rs).
- Windows: FlushInstructionCache(GetCurrentProcess(), ptr, len); on aarch64 also FlushProcessWriteBuffers, an all-core IPI 'equivalent to a broadcast ISB' (win.rs).
