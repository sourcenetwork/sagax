# SUMMARY-w3c-2026-wasm-js-api

Claim: A browser page may compile new wasm modules at run time and link them to an existing memory and table.

Method: Specification.

Result: As listed.

Evidence tier: 1

Performance: Synchronous compile limits are implementation-defined.

Correctness: Normative.

Relevance: The browser equivalent of the native tier: emit a wasm module per kernel, import the database's Memory and Table, compile with WebAssembly.compile. Cranelift does not emit wasm; this needs a separate wasm code generator (design change, out of the plan's scope).
