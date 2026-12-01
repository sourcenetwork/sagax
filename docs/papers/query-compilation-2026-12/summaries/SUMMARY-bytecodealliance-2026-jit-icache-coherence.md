# SUMMARY-bytecodealliance-2026-jit-icache-coherence

Claim: Publishing new code needs a per-range cache clean plus, on aarch64 and riscv64, a cross-core instruction synchronization; the mechanism differs per OS.

Method: Read crate source on the main branch, 2026-12-01.

Result: x86_64 and s390x: nothing. aarch64 Linux: DC/IC loop + membarrier SYNC_CORE. macOS: sys_icache_invalidate. Windows: FlushInstructionCache + FlushProcessWriteBuffers on arm64. riscv64 Linux: syscall.

Evidence tier: 1

Performance: First membarrier call costs three syscalls once per process; each later publish one IPI broadcast.

Correctness: Without the cross-core step another core may run stale bytes at the same address.

Relevance: The plan's write path step 5 (load the code) must do this for both modes; in from-file mode the bytes reach the I-side through the page cache, so whether a fresh mapping of never-executed pages needs the flush is not settled by this source.
