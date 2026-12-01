# SUMMARY-chromium-2023-wasm-sync-compile-limit

Claim: Chrome limits synchronous wasm compilation on the main thread.

Method: Browser source commit and intent thread.

Result: 8 MB as of the commit read.

Evidence tier: 2

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Kernel modules are small, so sync compile fits; async compile avoids the question.
