# SUMMARY-bytecodealliance-2026-cranelift-isa-settings

Claim: Cranelift's per-ISA baselines are: x86_64 base ISA (SSE2 implied by x86_64; no extension assumed), aarch64 v8.0 with optional BTI/PAuth, riscv64 RV64G, s390x z14.

Method: Read the settings source on the main branch, 2026-12-01.

Result: Baselines and optional features as listed; BTI landing pads are opt-in through use_bti; no x86 endbr64 emission exists.

Evidence tier: 1

Performance: Not stated.

Correctness: Settings are code; definitive for the version read.

Relevance: Tells the plan which CPU features must be part of the code tag, that aarch64 BTI is available when needed, and that x86 IBT (endbr64) is not.
