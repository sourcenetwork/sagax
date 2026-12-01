# SUMMARY-apple-2026-caches-icloud-backup

Claim: Apple's Caches directory is purgeable by the system.

Method: Vendor documentation.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: On Apple platforms a cache directory in Library/Caches can vanish between runs; the plan's start-up scan must treat a missing directory or missing segments as an empty cache, and the lock file must be recreated.
