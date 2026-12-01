# SUMMARY-kernel-2026-sysctl-vm-max-map-count

Claim: Linux bounds memory map areas per process.

Method: Kernel documentation.

Result: Default 65530.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Confirms the plan's segment rationale; adjacent mappings only merge when flags and file offsets line up, so each segment is at least one map area.
