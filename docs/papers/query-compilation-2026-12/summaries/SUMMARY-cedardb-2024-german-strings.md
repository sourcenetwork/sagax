# SUMMARY cedardb-2024-german-strings
Source: ../sources/cedardb-2024-german-strings.md

- Claim: A 16-byte string header (length, 4-byte prefix, then either 12 inline bytes or a pointer) plus a storage-class tag makes string comparisons and passing cheap.
- Method: Design description of the Umbra/CedarDB string representation.
- Result: No measurements in the source.
- Evidence tier: 2 (vendor engineering blog by the designers)
- Performance: Not measured in the source; quantitative support comes from DataFusion (hao-2024) and Velox.
- Correctness: Storage classes (persistent, transient, temporary) encode who owns the bytes and how long they live; transient strings must be copied before the source buffer goes away.
- Relevance: The storage-class idea maps directly onto the plan: views into a lent host page are transient, views into executor-owned buffers are temporary or persistent. Putting the class in the view (spare pointer bits or length bits) lets retaining operators know which values must be copied.
