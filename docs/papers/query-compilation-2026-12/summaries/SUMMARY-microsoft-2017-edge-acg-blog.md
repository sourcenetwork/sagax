# SUMMARY-microsoft-2017-edge-acg-blog

Claim: ACG prevents any new unsigned code page in the process.

Method: Vendor engineering blog.

Result: As listed.

Evidence tier: 2

Performance: Not applicable.

Correctness: Not applicable.

Relevance: 'No new unsigned code pages' implies the from-file mode fails under ACG too, since segment files are unsigned; the primary API docs do not state the mapping case.
