# SUMMARY-bytecodealliance-2026-cranelift-abi-callconv

Claim: Cranelift implements System V, Windows x64/ARM64 and Apple aarch64 conventions and emits unwind info for System V and Windows.

Method: Read backend source on the main branch, 2026-12-01.

Result: Windows x64, Windows ARM64 (unwind format present, x18 left alone), macOS and Linux conventions are all generated; BTI landing pads at function entry when enabled.

Evidence tier: 1

Performance: Not stated.

Correctness: Source is definitive; Windows aarch64 correctness only evidenced by Wasmtime Tier 3 CI.

Relevance: The plan's kernels can use the host's native convention on every native target; unwind info exists in Cranelift for every OS the plan names, so registering it is a choice, not a missing feature.
