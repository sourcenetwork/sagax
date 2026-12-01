https://www.postgresql.org/message-id/E1w8GWU-002bSL-31@gemulon.postgresql.org

PostgreSQL commit 7f8c88c2b872, "jit: Change the default to off", author Jelte Fennema-Nio, committed by Tomas Vondra, 2026-04-02 (pgsql-committers). Plus the JIT docs and one mailing-list report.

Commit message (quotes)
- No reliable way to estimate the cost of LLVM compilation; small changes cause a performance cliff: a couple of INSERTs can push a query's cost over the threshold and it suddenly pays for JIT.
- "most large-scale deployments already disable JIT by default", including "all hyperscalers".

JIT decision docs: https://www.postgresql.org/docs/current/jit-decision.html
- The decision is made at plan time from the plan's total estimated cost against jit_above_cost, jit_inline_above_cost, jit_optimize_above_cost.
- For prepared statements using a generic plan, the settings at prepare time control the decision.
- No caching of JIT code across executions or sessions is described: every execution that crosses the threshold compiles again.

Mailing-list report: https://postgresql.org/message-id/CAPL5KHq8zfWPzueCemXw4c%2BU568PoDfqo3wBDNm3KAyvybdaMQ%40mail.gmail.com (2021-12-11, pgsql-performance)
- PG12 without JIT: 44.123 ms. PG14 with JIT: 963.258 ms. JIT breakdown: generation 9.468 ms, inlining 55.237 ms, optimization 507.548 ms, emission 347.932 ms, total 920.185 ms.
- A single user report on one query; shows the failure shape, not a rate.

Lessons for a cost-based JIT decision
- Deciding from a planner cost estimate (not measured interpreted time) produces cliffs; PostgreSQL's experience after about six years is to turn it off by default.
- No code cache means repeated queries pay again. Both are the opposite of measured, cached tiering.
