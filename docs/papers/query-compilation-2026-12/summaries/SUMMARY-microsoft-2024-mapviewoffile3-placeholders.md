# SUMMARY-microsoft-2024-mapviewoffile3-placeholders

Claim: Windows 10 1803+ lets a process reserve address space and map file views into exact page-granular slots.

Method: Vendor API reference.

Result: As listed.

Evidence tier: 1

Performance: Not applicable.

Correctness: Not applicable.

Relevance: The plan's 'reserve address space, map after the previous batch' maps onto placeholders: reserve the segment as one placeholder, split it per batch, map each batch into its slot. Each batch stays a separate view; they do not merge into one.
