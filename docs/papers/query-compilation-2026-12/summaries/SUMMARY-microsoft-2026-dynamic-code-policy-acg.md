# SUMMARY-microsoft-2026-dynamic-code-policy-acg

Claim: Windows Arbitrary Code Guard forbids creating executable memory in a process that opts in or is configured for it.

Method: Vendor API reference and exploit protection reference.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: Under ACG the copied mode fails. Whether a FILE_MAP_EXECUTE view of an unsigned data file is also refused is not stated in these pages (secondary sources say it is); not verified. The probe must test it.
