# SUMMARY-bytecodealliance-2026-wasmtime-code-memory

Claim: Wasmtime's 'copied' code path is mprotect-based on all Unix systems including macOS, and it registers unwind tables on every OS.

Method: Read runtime source on the main branch, 2026-12-01.

Result: The copied mode the plan cites is: write RW, clear cache, mprotect RX (+PROT_BTI), flush pipeline, register unwind info.

Evidence tier: 1

Performance: Not stated.

Correctness: Not stated.

Relevance: Defines exactly what 'copied the way wasmtime does it' means. It is not MAP_JIT, so on macOS under the hardened runtime it needs allow-unsigned-executable-memory (Apple sources), and under Linux MDWE it fails (kernel source).
