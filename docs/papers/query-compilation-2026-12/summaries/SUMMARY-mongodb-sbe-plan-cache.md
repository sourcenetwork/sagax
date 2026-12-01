# SUMMARY mongodb-sbe-plan-cache
Source: ../sources/mongodb-sbe-plan-cache.md

- Claim: MongoDB's slot-based engine caches query plans keyed by shape with parameterized constants; issue history shows where that goes wrong.
- Method: Manual pages and MongoDB JIRA issues SERVER-74290, SERVER-81501, SERVER-89436 (SERVER-79867 from search summary only).
- Result: No performance numbers published in the sources read. SERVER-74290: parameterization blocks optimizations that need the constant value. SERVER-81501: the value type was missing from the cache key (fixed in 7.3). SERVER-89436: array values are not parameterized, so each distinct array re-plans.
- Evidence tier: 2
- Performance: Not measured in the sources.
- Correctness: A cache key missing the parameter type reused a plan compiled for another type.
- Relevance: The plan's cache key (canonical plan bytes, literals as typed parameters, IN-lists as one list parameter) already avoids two of the three issues. Remaining lesson: decide which optimizations depend on a literal's value (constant folding, IN-list as hash set vs linear scan, LIKE prefix) and either keep them value-independent or key on a value class.
