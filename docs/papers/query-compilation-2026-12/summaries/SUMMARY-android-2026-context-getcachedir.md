# SUMMARY-android-2026-context-getcachedir

Claim: Android's app cache dir is purgeable by the system, oldest first.

Method: Vendor API reference.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: A segment may be deleted by the OS while the process runs; on Linux semantics a mapped segment stays readable, but the start-up scan and the disk-cap accounting must tolerate files disappearing. getFilesDir or getNoBackupFilesDir avoid purging.
