# SUMMARY-man7-2026-membarrier

Claim: Linux offers a process-wide core-serializing barrier for cross-modifying code.

Method: Manual page.

Result: As listed.

Evidence tier: 1

Performance: One IPI broadcast per call (not quantified here).

Correctness: Not applicable.

Relevance: The cross-core step for aarch64 and riscv64 on Linux and Android after new code is loaded and before another worker can reach it.
