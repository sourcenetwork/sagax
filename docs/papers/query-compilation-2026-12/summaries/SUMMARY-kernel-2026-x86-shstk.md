# SUMMARY-kernel-2026-x86-shstk

Claim: Linux user space has CET shadow stacks but no user-space IBT.

Method: Kernel documentation.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: No endbr64 is needed in generated code on Linux x86_64. Shadow stacks need balanced call/ret, which ordinary Cranelift code has; that Cranelift never rewrites return addresses is an inference, not verified.
