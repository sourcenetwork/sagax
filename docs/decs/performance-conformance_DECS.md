# Decisions: performance by conformance

Log for [../plans/performance-conformance.md](../plans/performance-conformance.md). Newest last.

| Date | Decision | By | Why |
|---|---|---|---|
| 2026-12-03 | Fix every audited deviation in the crates now, without a per-phase ask | operator | "fix them in the crates now all these performance issues must be gone" |
| 2026-12-03 | Never diverge from `docs/plans/sagax.md`; speed comes from conformance | operator | standing rule |
| 2026-12-03 | Items the master plan neither specifies nor rejects are not built until the operator decides | maintainer | follows from the rule above; listed in the plan under "Needs the operator" |
| 2026-12-03 | Correctness defects (phase 0) land before any speed work | maintainer | a faster wrong answer is worth nothing; four of them change results |
| 2026-12-03 | Phases are implemented one after another, specs written ahead by a reasoning model, code by a coding model, every diff read before it is pushed | maintainer | the phases share the driver files; working agreement sections 1 and 13 |
| 2026-12-03 | Phase 0 keeps the rest of a lent batch the way the row-page path does today (owned pending rows) and marks it with a `vertexia:` comment; phase 1 replaces both with in-place continuation | maintainer | no lost rows today without inventing a second mechanism |
| 2026-12-03 | Every phase carries its TLA+ model and Lean statements; `just tla` and `just lean` are part of each phase's gate | operator | "TLA+ and Lean must be there too" |
