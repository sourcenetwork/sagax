# SUMMARY-apple-2026-xnu-source

Claim: XNU maps executable file pages without a signature check and decides at page validation, by the process's code-signing flags.

Method: Read open-source XNU on main, 2026-12-01.

Result: MAP_JIT is anonymous and private only. An unsigned executable file page kills a CS_KILL process, fails for CS_HARD, and only invalidates other processes.

Evidence tier: 1

Performance: Not applicable.

Correctness: Open-source XNU may differ from shipped kernels and does not show the arm64 code-signing monitor (PPL/SPTM) policy.

Relevance: From-file mode on macOS: with the hardened runtime (which Apple's JIT page says requires a signature for every executed page) it fails; without it, the open source suggests the page runs and the process loses CS_VALID, but Apple's statement that arm64 code needs a valid signature contradicts that on Apple silicon. Not verified; E2 must test it, and the safe plan is copied mode only on macOS arm64.
