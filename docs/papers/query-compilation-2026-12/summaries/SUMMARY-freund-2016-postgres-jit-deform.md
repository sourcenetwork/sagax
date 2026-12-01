# SUMMARY freund-2016-postgres-jit-deform
Source: ../sources/freund-2016-postgres-jit-deform.md

- Claim: Tuple deforming (decoding fields from a row) is a major cost in PostgreSQL scans and benefits from code specialized to the tuple descriptor.
- Method: Profiles and a prototype JIT of deform and expressions in PostgreSQL (mailing list).
- Result: Deforming dominated by cache stalls; TupleHashTable about one third of Q1. Not verified (from memory of the thread): Q1 30.3 s to 24.4 s.
- Evidence tier: 2 (maintainer mailing list)
- Performance: Moderate, single-digit to tens of percent per query.
- Correctness: None specific.
- Relevance: Decode specialized per declared layout is worth having even in the interpreter (a layout-specific decode instruction sequence), and is a natural first target for the Cranelift tier. The PostgreSQL JIT later became default off in some deployments because compile cost exceeded gains on short queries (see fennema-nio-2026, written by another agent), which supports a cost-based tier-up policy.
