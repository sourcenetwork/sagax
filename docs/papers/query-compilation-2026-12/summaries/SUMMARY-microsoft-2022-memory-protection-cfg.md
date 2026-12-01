# SUMMARY-microsoft-2022-memory-protection-cfg

Claim: Windows marks new executable pages as valid CFG targets by default.

Method: Vendor reference.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: No change needed for CFG with defaults; to harden, map with FILE_MAP_TARGETS_INVALID and mark only kernel entries valid.
