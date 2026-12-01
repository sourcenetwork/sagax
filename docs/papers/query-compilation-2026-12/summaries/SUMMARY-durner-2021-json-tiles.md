# SUMMARY durner-2021-json-tiles
Source: ../sources/durner-2021-json-tiles.md

- Claim: Extracting frequent (path, type) combinations of semi-structured documents into columnar tiles gives near-relational scan speed while keeping full JSON semantics.
- Method: Implemented in Umbra; tiles of 2^10 documents; per-tile extraction decided by frequent itemset mining of (path, type); outliers kept in a binary JSON fallback; TPC-H as JSON, Yelp, Twitter data; comparison with Spark, Hyper JSON, PostgreSQL JSONB, MongoDB.
- Result: Q1 about an order of magnitude faster than Spark and Hyper; 3x within Umbra vs raw binary JSON. Instructions per tuple: relational 32, JSON tiles 70.
- Evidence tier: 1
- Performance: About 2x the instructions of a relational scan, far below parsing per access.
- Correctness: Type is part of the extracted key; mismatching values go to the fallback path so semantics are preserved.
- Relevance: Closest precedent for a document database host. The plan's typed decode with host fallback is the per-row version; tile-level statistics (which paths and types are present in a page) would let the executor skip absent fields and pick a specialized decode per page. Whether the host can supply such per-page statistics is an open question.
