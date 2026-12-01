# Search log: platforms (executable memory, executable file mappings, persisted code, Cranelift backends)

Read 2026-12-01. No query named the project or any local path.

| Angle | Where | Returned |
|---|---|---|
| Cranelift and Wasmtime target support | docs.wasmtime.dev stability-tiers and stability-platform-support | Tier lists, Cranelift ISAs (x86_64, aarch64, s390x, riscv64), no 32-bit, Pulley fallback. The armv7/i686 Tier 3 entries versus "no 32-bit Cranelift" are not reconciled on the pages. |
| Cranelift ISA flags and presets | cranelift/codegen/meta/src/isa/*.rs, shared/settings.rs on GitHub main | Baselines, use_bti, no IBT setting, riscv64g minimum, z14. |
| Calling conventions, unwind formats, BTI in the prologue | cranelift/codegen/src/isa/call_conv.rs, aarch64/abi.rs, x64/mod.rs, unwind.rs | Conventions and unwind kinds; no Windows-specific branch in aarch64/abi.rs (only x18 reserved and the convention enum). |
| Icache coherence per OS | crates/jit-icache-coherence | membarrier, DC/IC loop, sys_icache_invalidate, FlushInstructionCache + FlushProcessWriteBuffers, riscv syscall. |
| How Wasmtime publishes code | crates/wasmtime/src/runtime/vm/sys/{unix,windows} | mprotect RW to RX with PROT_BTI, no MAP_JIT on macOS, __register_frame, RtlAddFunctionTable. First grep of windows/unwind.rs found nothing: the file is unwind64.rs. |
| Linux mmap, unlink, mount, max_map_count, membarrier, PR_SET_MDWE | man7.org, kernel.org docs | EPERM on noexec, fd closable, MAP_FIXED_NOREPLACE, 65530, SYNC_CORE, MDWE text. |
| Does MDWE refuse a fresh RX file mapping? | mm/vma.h, mm/vma.c, mm/mprotect.c on torvalds/linux master | No for mmap, yes for mprotect. Early greps for map_deny_write_exec in include/linux/mman.h found nothing: the function moved to mm/vma.h. |
| SELinux permissions for W^X | LKML post by the SELinux maintainer | execmem, execmod, file:execute mapping. |
| arm64 BTI and page sizes | arch/arm64 uapi and asm mman.h, elf_hwcaps, arm64 memory.html | PROT_BTI opt-in; 4 KB and 64 KB layouts documented, 16 KB not on that page. |
| x86 CET in user space | docs.kernel.org arch/x86/shstk | Shadow stack only, no user IBT. |
| systemd hardening | systemd.exec(5) | MemoryDenyWriteExecute rules and its stated memfd and writable-filesystem bypass. |
| perf symbols for generated code | tools/perf/Documentation jit-interface.txt, jitdump-specification.txt | Map file format and jitdump records; nothing on file-backed non-ELF mappings (dead end). |
| THP for executable file mappings | Documentation/admin-guide/mm/transhuge.rst and mm/Kconfig | Grep returned nothing useful for READ_ONLY_THP_FOR_FS (dead end, not used). |
| Android exec rules | developer.android.com behavior changes 10 and 14, page sizes, Context.getCacheDir | execve rule, read-only DCL rule, 16 KB, cache purge. |
| Android enforced policy | android.googlesource.com platform/system/sepolicy main | execmem allowed, app_data_file execute allowed with auditallow, execute_no_trans neverallow. |
| Apple JIT and signing | developer.apple.com pages through the tutorials/data/documentation/*.json API (the HTML is rendered by script; WebFetch gave titles only) | Porting JIT page, entitlements, Hardened Runtime, BrowserEngineKit, Caches. The JSON for com.apple.developer.cs.allow-jit and sys_icache_invalidate did not parse (dead end; allow-jit read from the security entitlement page instead). |
| Apple platform security | support.apple.com security guide | arm64 signature rule, iOS dynamic code-signing entitlement. |
| XNU enforcement | apple-oss-distributions/xnu kern_mman.c, kern_cs.c | MAP_JIT restrictions, per-page signing decisions; the arm64 monitor (PPL/SPTM) policy is not in the open source (gap). |
| iOS JIT in practice | Apple developer forums, App Review Guidelines | DTS: no JIT for general apps; 2.5.2. |
| Windows mapping, placeholders, delete, ACG, CFG, unwind | learn.microsoft.com (pages fetched with curl and stripped; whole-page WebFetch was too large) | As in the microsoft-* sources. LockFileEx mandatory versus advisory: no statement found by grep (dead end). Allocation granularity value: not on the page. |
| ACG and file-backed executable views | Microsoft Edge blog 2017; searches for a primary statement on MapViewOfFile under ACG | Blog says no new unsigned code pages; only secondary sources (conference slides) name MapViewOfFile; no primary API page found (dead end). blogs.windows.com needed a trailing slash after a redirect. |
| BSD W^X | man.openbsd.org mmap, mount, 7.4 release notes; LLVM PR for nobtcfi; FreeBSD security(7), imgact_elf.c; NetBSD security(7), mremap(2) | OpenBSD ENOTSUP rule and IBT/BTI; FreeBSD allow_wx default true; NetBSD PaX MPROTECT and MAP_REMAPDUP. elfctl(1) grep for wx returned nothing (dead end). NetBSD security.7 is Latin-1 and needed conversion. |
| Wasm run-time compilation | webassembly.github.io js-api, V8 commit and blink-dev intent, v8.dev code caching, MDN CSP, WHATWG Storage | Sync limit 8 MB in Chrome (removal outcome not confirmed), streaming-only code cache, wasm-unsafe-eval, best-effort buckets. |
| WASI code loading | WebAssembly/WASI Proposals.md (github.com returned 503; raw.githubusercontent.com worked) | No proposal for compiling or loading code. |
