Claim: A prepared statement can choose between a value-specific custom plan and a value-independent generic plan by comparing estimated costs after five custom executions.
Method: Product documentation.
Result: First five executions custom; generic adopted if its estimate is not much worse than the custom average; plan_cache_mode can force either.
Evidence tier: 2
Performance: Not measured in the docs.
Correctness: Comparison uses estimates, so a generic plan that runs badly on skewed values can be kept.
Relevance: Medium. sagax has only the generic plan; this is the cheapest published guard if parameter sensitivity shows up.
