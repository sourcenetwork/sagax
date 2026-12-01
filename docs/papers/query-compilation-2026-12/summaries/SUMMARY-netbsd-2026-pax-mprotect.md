# SUMMARY-netbsd-2026-pax-mprotect

Claim: NetBSD restricts mprotect gains under PaX MPROTECT and documents a dual-mapping way to generate code.

Method: Manual pages.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Copied mode on NetBSD needs PROT_MPROTECT at creation or the MAP_REMAPDUP dual mapping. No Wasmtime support tier; Cranelift x86_64 code itself is OS-neutral.
