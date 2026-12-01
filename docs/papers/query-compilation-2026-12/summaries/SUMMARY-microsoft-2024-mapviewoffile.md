# SUMMARY-microsoft-2024-mapviewoffile

Claim: Windows can map a file view as executable when the section and the view both ask for execute.

Method: Vendor API reference.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: From-file mode on Windows needs a PAGE_EXECUTE_READ section and FILE_MAP_EXECUTE|FILE_MAP_READ, at 64 KB-granular offsets unless placeholders are used (see microsoft-2024-mapviewoffile3).
