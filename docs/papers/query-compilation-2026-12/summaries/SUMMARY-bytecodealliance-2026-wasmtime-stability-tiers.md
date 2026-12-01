# SUMMARY-bytecodealliance-2026-wasmtime-stability-tiers

Claim: Wasmtime publishes per-target support tiers; native Cranelift covers only 64-bit x86_64, aarch64, s390x and riscv64.

Method: Vendor documentation page, read 2026-12-01.

Result: Tier 1 is x86_64 on Linux, macOS, Windows; aarch64 Linux and macOS and s390x are Tier 2; every mobile, BSD, musl and Windows aarch64 target is Tier 3; OpenBSD and NetBSD are unsupported.

Evidence tier: 1

Performance: Not stated.

Correctness: Tiers describe testing depth, not correctness guarantees.

Relevance: Sets which native targets the plan's Cranelift tier can rely on, and at what testing depth; OpenBSD and NetBSD have no Wasmtime support tier at all.
