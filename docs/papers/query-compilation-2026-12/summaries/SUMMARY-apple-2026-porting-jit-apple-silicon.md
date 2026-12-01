# SUMMARY-apple-2026-porting-jit-apple-silicon

Claim: On macOS, JIT memory under the hardened runtime is one MAP_JIT region toggled per thread; Apple silicon enforces W^X for every app.

Method: Vendor documentation (JSON form of the page), read 2026-12-01.

Result: Hardened runtime: allow-jit + MAP_JIT, one region, per-thread write toggle, icache invalidate. Non-hardened: W^X still enforced on Apple silicon.

Evidence tier: 1

Performance: Not stated.

Correctness: Not applicable.

Relevance: Copied mode on macOS: either Wasmtime's mprotect path (works without hardened runtime; needs allow-unsigned-executable-memory with it) or one MAP_JIT region of fixed size reserved up front, written through the allowlisted callback. 'One region' means the copied area must be sized once; it cannot grow by new mappings.
