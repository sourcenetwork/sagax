# SUMMARY-openbsd-2023-release-74-ibt-bti

Claim: OpenBSD 7.4 enforces IBT and BTI for user programs on capable hardware.

Method: Release notes.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Generated amd64 code would need endbr64 at every indirect-call target; Cranelift has no such setting. arm64 would need use_bti. The host binary can opt out (llvm-2024-lld-nobtcfi).
