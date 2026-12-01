# SUMMARY-android-2019-behavior-changes-10

Claim: Android 10 blocks execve from the app home directory for targetSdk 29+; it does not state that mmap PROT_EXEC is blocked.

Method: Vendor documentation.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: The page states policy intent (load only APK code) but the enforced rule is on execve; see aosp-2026-sepolicy for mmap.
