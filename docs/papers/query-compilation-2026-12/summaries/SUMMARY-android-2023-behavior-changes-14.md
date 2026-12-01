# SUMMARY-android-2023-behavior-changes-14

Claim: Android 14 requires read-only files for Java-level dynamic code loading.

Method: Vendor documentation.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Applies to class loaders, not to native mmap; not a blocker for sagax, but the same intent (code files read-only) matches the plan's read-only descriptor rule.
