# SUMMARY-v8-2019-wasm-code-caching

Claim: Chrome caches compiled wasm only for streamed HTTP responses.

Method: Browser vendor blog.

Result: As listed.

Evidence tier: 2

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Modules built from bytes in memory get no browser code cache; persisting machine code is impossible in a browser. Only the module bytes can be stored (OPFS, IndexedDB) and recompiled each session.
