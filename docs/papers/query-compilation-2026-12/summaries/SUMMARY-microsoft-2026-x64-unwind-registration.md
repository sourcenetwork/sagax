# SUMMARY-microsoft-2026-x64-unwind-registration

Claim: Windows x64 needs unwind tables for generated non-leaf code.

Method: Vendor reference.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Kernels that call helpers are non-leaf: each loaded batch registers Cranelift's Windows unwind info (stored in the segment beside the code) with RtlAddFunctionTable, and removes it before unmap. Also needed so a panic or SEH unwinding through a kernel does not abort the process.
