https://github.com/bytecodealliance/wasmtime/tree/main/crates/wasmtime/src/runtime/vm/sys (unix/mmap.rs, unix/unwind.rs, windows/unwind64.rs)

- make_executable: clear_cache first, then mprotect READ|EXEC; on aarch64 Linux with the bti hwcap it adds PROT_BTI (0x10) when branch protection is enabled (unix/mmap.rs).
- No MAP_JIT anywhere in the Unix mmap path: Wasmtime on macOS uses mmap + mprotect RW -> RX (unix/mmap.rs, unix/mod.rs grep).
- Unix unwind info registered with __register_frame; libgcc takes the whole table, libunwind one FDE or a section (unix/unwind.rs).
- Windows unwind info registered with RtlAddFunctionTable and removed with RtlDeleteFunctionTable (windows/unwind64.rs).
