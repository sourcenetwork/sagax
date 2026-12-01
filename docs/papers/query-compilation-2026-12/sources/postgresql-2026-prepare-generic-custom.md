https://www.postgresql.org/docs/current/sql-prepare.html

PostgreSQL documentation, PREPARE, "Notes" section (fetched 2026-12-01). Also plan_cache_mode in the runtime-config docs (search result).

- A prepared statement can run with a generic plan (independent of parameter values) or a custom plan (planned for the specific values).
- Default behaviour: the first five executions use custom plans; the average estimated cost of those custom plans is then compared with the estimated cost of a generic plan, and the generic plan is used from then on if it is not much more expensive (cost includes planning).
- plan_cache_mode: auto (default), force_generic_plan, force_custom_plan.
- Generic plans avoid replanning but can be much worse when values have skewed selectivity; custom plans pay planning each time.

Critique (mine): the comparison uses the generic plan's estimated cost, not measured run time, so a generic plan that the estimator likes but that runs badly on skewed values is kept. The choice is per statement, not per value range. This is the same parameter-sniffing problem SQL Server's PSP and Oracle's adaptive cursor sharing address with multiple plans per statement.

Relevance: sagax uses one generic plan for all values. PostgreSQL's five-custom-then-compare rule is the cheapest published guard against a bad generic plan; it requires a custom-plan path to exist.
