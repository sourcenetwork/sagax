https://db.cit.tum.de/~durner/papers/json-tiles-sigmod21.pdf

Durner, Leis, Neumann. "JSON Tiles: Fast Analytics on Semi-Structured Data". SIGMOD 2021. Read from the PDF, 2026-12-01.

Load-bearing facts:
- Abstract: detects the most important keys per tile and extracts them into columns transparently, "often achieving scan performance similar to columnar storage", while handling heterogeneous and changing data; collects statistics for the optimizer.
- Sec 2: the gap to close: JSON attribute access "requires document traversal ... every tuple requires a new lookup and all values are untyped."
- Sec 3: tiles of 2^10 tuples (recommended tile size 2^10, partition size 8, Sec 6 / Fig 11); frequent itemsets of (key path, primitive type) pairs decide extraction; tuples are reordered across neighbouring tiles so similar structures share a tile.
- Sec 3.4: type outliers: if integers are extracted for a path that also holds floats, the floats stay in the binary JSON; on access "we therefore traverse the binary representation when the extracted column value is null." JSON semantics preserved for outliers, fast path for the majority.
- Sec 5: a custom binary JSONB with O(log n) object lookups, nested objects stored inline.
- Sec 6 (TPC-H as JSON, Threadripper 1950X, 16 cores): Q1 an order of magnitude faster than Spark with Parquet and than Hyper; 3x faster than other approaches inside Umbra; Q18 Sinew 4x slower. Extraction is "an order of magnitude faster than when only JSONB is used."
- Table 5 (sum of one field): instructions per tuple: relational table 32, Sinew 65, JSON tiles 70.

Critique / hidden assumptions:
- Requires a load/insert-time pass that sees a tile of documents together (extraction and reordering); a document store whose engine is not the query engine's own storage cannot do it without the host's cooperation.
- Inside Umbra (compiled); the extracted-column advantage is independent of the execution model.
