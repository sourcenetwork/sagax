# SUMMARY lemire-2017-stream-vbyte
Source: ../sources/lemire-2017-stream-vbyte.md

- Claim: Separating varint control bytes from data bytes allows SIMD decoding of many integers per instruction.
- Method: Format design and decoder with SSE shuffles; benchmarks against varint-G8IU and others.
- Result: Up to 2x faster than varint-G8IU on real data; over 4 billion differentially coded integers per second on a 3.4 GHz Haswell, RAM to L1 (abstract). No NEON figure found.
- Evidence tier: 1 (abstract only read)
- Performance: Close to memcpy speed.
- Correctness: Format change; not compatible with interleaved varints.
- Relevance: Only applicable if a format can be chosen (spill files, executor-owned pages). Host formats with interleaved varints cannot reach this speed.
