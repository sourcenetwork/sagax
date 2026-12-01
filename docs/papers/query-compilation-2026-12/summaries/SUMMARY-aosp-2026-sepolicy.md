# SUMMARY-aosp-2026-sepolicy

Claim: AOSP policy lets every app create executable anonymous memory and map its own data files executable (audited), but not execve them on targetSdk 29+.

Method: Read sepolicy source on main, 2026-12-01.

Result: Copied mode: allowed (execmem). From-file mode from the app's files or cache dir: allowed by AOSP policy with an audit log entry per use; not allowed in isolated or SDK-sandbox processes.

Evidence tier: 1

Performance: Audit logging cost per mapping not measured.

Correctness: Vendor (OEM) policy may add rules; AOSP main is not every shipped device.

Relevance: Settles the Android question: the targetSdk 29 rule is about execve; mmap PROT_EXEC from app data is still allowed but audited, so from-file works and leaves log lines; copied works everywhere an app runs except isolated processes, where from-file does not.
