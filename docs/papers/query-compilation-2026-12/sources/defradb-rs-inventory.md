Source: code read of defradb.rs at commit 8fb0b5e71, 2026-12-01

# defradb.rs: every per-document query computation

Read-only inventory. Nothing was built or run. Path prefixes:
`Q/` = crates/engine/query/src, `DB/` = crates/database/db/src, `ST/` = crates/engine/storage/src,
`SC/` = crates/foundation/schema/src, `PG/` = crates/database/pg-compat/src, `HTTP/` = crates/surfaces/http/src.
Other paths are relative to the repository root. "not confirmed" marks a claim not settled from code.

## Summary of use cases

52 distinct use cases (165 evidence rows below, enum rows excluded):

- GraphQL read (28): scan + scalar filter, index scan, complex/alias filter, relation filter, order, limit/offset,
  cursor, groupBy, plan aggregates, top-level aggregate, relation/inline-array aggregates, one-to-one join,
  one-to-many join, orphan (secondary side), selection/render/aliases, docID lookup, showDeleted, `_commits`,
  time travel by cid, `_version`, explain, vector similarity, BM25, hybrid search, chunk similarity, live view,
  materialized view read, lens on read.
- Write and maintenance (10): index upkeep on write, deferred index overlay and drain, index backfill, FTS
  postings, vector insert, embeddings, mutation filter resolution (update/delete/upsert), truncate with filter,
  update operators, create defaults and validation.
- Event-driven and background (8): subscription re-query, event-stream gate, replication push filter,
  replication receive callback, view refresh, downsample job, downsample GC, backup export.
- Other (6): backup import, ACP read per doc, ACP on mutations, searchable-encryption filter, pg-compat
  translation, pg-compat in-memory join/aggregate/distinct/set-op evaluators.

# Part 1: use-case inventory

## 1. GraphQL read routing

| Use case | Where | When | Reads | Kinds |
|---|---|---|---|---|
| Root select dispatch | Q/runner/query/select.rs:50 `execute_select_attempt`; `needs_planner` :384 | Once per root select | Parsed Select | Special roots `_documentArrivals`, `_documentUpdates`, `_jsonConflicts`; `encrypted_<C>`; `_commits`; `cid` arg; `_version`; top-level aggregate; else planner or simple path |
| Planner path | Q/runner/query/nested.rs:35 `execute_nested_select_with_planner` | Nested selects, relation filter/order, aggregates, index order, OR index, similarity, BM25, views, chunks, cursor | Planner Q/planner/builder/mod.rs | Per-row `doc_to_json` (:125); JSON post-passes: relation aggregates :169, scoped BM25 :182, filter-only field strip :193, relation limits :200 |
| Simple path | Q/runner/query/simple.rs:28; Q/runner/plan.rs:219 `build_plan` | Everything else | Second plan builder | Scan -> Select -> PermissionFilter -> GroupBy/Agg/Order/Limit (Q/runner/plan.rs:348-517 duplicates planner wiring) |
| IndexOwed retry | Q/runner/query/select.rs:27 | When an index owes entries | - | Re-runs the select without indexes |

## 2. Plan nodes (PlanNode trait Q/planner/traits.rs:28, pull model init/start/next/value)

| Node | Where | When | Reads | Per-row work |
|---|---|---|---|---|
| ScanNode | Q/plan/scan.rs:500 `next` | Per pulled doc | Fetcher stream or preloaded Vec | Decode to plan doc (:522, Q/document/convert.rs:50, `normal_value_to_json` per field :84); deleted skip :544; docIDs linear `any` :552; `filter.matches` :565/:621; `deep_clone` on Vec branch :626; point read `get_by_ids` :452 |
| IndexScanNode | Q/plan/index_scan.rs:153 `init`, :215 `next` | Per index hit | `stream_index_scan`, or `get_by_index_scan` then `get_by_ids` (:171-193) | Residual `filter.matches` :240/:270 (whole scalar filter re-checked); a residual clears the scan limit (:97) |
| SelectNode | Q/plan/select.rs:252 | Per row | Source doc | `filter.matches` :265 for complex/alias filters (Q/planner/builder/mod.rs:704-748); unconditional `deep_clone` :274 |
| PermissionFilterNode | Q/plan/permission_filter.rs:412 | Per row | Doc ID | `deep_clone` :422; async `acp.allows` + `app_allows` (:364-389), 16 in flight (:25) |
| SEFilterNode | Q/plan/se_filter.rs:71 | Per row | Field by index | Raw serde `==` against filter value (:84-87) |
| TypeJoinOne | Q/plan/type_join/type_join_one.rs:1157 | Per parent | Child cache or FK index | See section 5 |
| TypeJoinMany | Q/plan/type_join/type_join_many/plan_node.rs:106 | Per parent | Child cache | See section 5 |
| OrderByNode | Q/plan/orderby.rs:273 `start` | Blocking | Whole source | Buffers every row (:304-306) then `sort_by` (:313); with an index-ordered prefix buffers one equal-prefix group (`load_order_group` :61) |
| LimitNode | Q/plan/limit.rs:70 | Per row | Source | Offset skip :89, stop :75, `deep_clone` :94 |
| CursorNode | Q/plan/cursor.rs:400 | Per row | docID | Forward skip :179/:211-232, backward fast :281, backward slow sliding window :316 |
| GroupByNode | Q/plan/groupby/plan_node.rs:24 `start` | Blocking | Whole source | Buffers all :29-32; string key per doc (Q/plan/groupby/node.rs:150); `next` :161 builds `_group` arrays |
| AggregateNode (Count/Sum/Min/Max) | Q/plan/aggregate/node.rs:208 | Per row or per group | Field or `_group`/relation JSON | Kinds Q/plan/aggregate/mod.rs:24-27 |
| AverageNode | Q/plan/aggregate/average.rs:212, `compute_average` :103 | Per group or once | Same | Avg |
| AllDocsNode | Q/plan/alldocs.rs:58 | Blocking | Whole source | Buffers all (:63-64) for more than one simple aggregate; one output row :75 |
| OrphanNode | Q/plan/orphan.rs:136 | Per parent, secondary side | Yielded-id set + fetcher | One await per parent: `get_by_field_value` :173 or `get_by_index_scan` :182 |
| SequenceNode | Q/plan/sequence.rs:54 | Per row | Two children | Join rows then orphans, `deep_clone` per row |
| LensNode | Q/plan/lens_node.rs:117 (`LensFeed::transform` :111) | Per row | WASM lens | `doc_to_lens_doc` and `lens_doc_to_doc` per row |
| ViewNode | Q/plan/view.rs:173 | Per row | Source | `convert_between_maps` (:43) remap |
| CachedViewFetcher | Q/plan/cached_view_fetcher.rs:68 `init` | Blocking | Whole view cache | Unmarshals every item into a Vec; `deep_clone` per `next` (:110) |
| SimilarityNode | Q/plan/similarity.rs:112, `score_vectors` :89 | Per row, routed or not | Vector field | JSON array -> Vec<f64> (`extract_vector` :68), metric, `deep_clone` :120 |
| BM25Node | Q/plan/bm25.rs:61 | Per row | Precomputed score map | Hash lookup by docID, 0.0 when absent, `deep_clone` :68 |
| ChunkSimilarityNode / routed scan | Q/plan/chunk_similarity/node.rs:76 `score_page`, :164; routed.rs:225 | Per page of parents | Chunk index | Parent score = max over chunks |
| Chunk helpers | Q/plan/chunk_gate.rs:110 `allows`; chunk_once.rs:37; chunk_parent.rs:40 `parent_hashes`, :81 `cut_hashes` | Per chunk/parent row | Parent text | Split + SHA-256 per parent at read time (crates/building-blocks/chunk-split/src/hash.rs) |

## 3. Filters

### 3.1 Operator enum (read from Q/mapper/filter/op.rs:8, `parse` :77)

| Variant | Accepted keys |
|---|---|
| Eq | `_eq` |
| Ne | `_neq`, `_ne` |
| Gt | `_gt` |
| Gte | `_geq`, `_gte`, `_ge` |
| Lt | `_lt` |
| Lte | `_leq`, `_lte`, `_le` |
| In / Nin | `_in` / `_nin` |
| Like / Nlike | `_like` / `_nlike` |
| Ilike / Nilike | `_ilike` / `_nilike` |
| Contains / ContainedIn / HasKey (JSON) | `_contains` / `_contained_in` / `_has_key` |
| And / Or / Not (logical) | `_and` / `_or` / `_not` |
| Any / All / None (list) | `_any` / `_all` / `_none` |

Null: no `_is_null`; `{f: null}` and `_eq: null` / `_ne: null` go through Eq/Ne (Q/mapper/filter/filter_impl.rs:350; scalar shorthand -> `_eq` at op.rs:152).
Relation: a non-operator key naming a relation recurses into the child (Q/mapper/filter/eval_relation.rs:16); to-many uses any-child semantics (filter_impl.rs:393-408).

### 3.2 Evaluators

| Use case | Where | When | Reads | Semantics |
|---|---|---|---|---|
| Main evaluator | Q/mapper/filter/filter_impl.rs:168 `Filter::matches` -> `eval_conditions` :240 | Per doc in Scan, IndexScan, Select, joins, groups, aggregates, mutations | `&[Option<serde_json::Value>]` + DocumentMapping | `FilterOp::parse` per key per row (:251); name->index lookup (:339); field value cloned (:343-347); depth check per level (:247) |
| Operator eval | Q/mapper/filter/eval/operators.rs:135 `eval_op` | Per condition | Actual + expected JSON | `values_equal` :11: i64, f64, string, RFC3339 datetime parse (:52). `compare` :66: f64 for numbers, strings re-parsed as datetimes per compare, else lexicographic (:88-95); null on doc side -> no match. Like `like_pattern_match` :334 (`%` only); ilike lowercases both sides per call (:316); Any/All/None :201-264 via `eval_conditions_on_value` :274 |
| `_alias` filter | Q/mapper/filter/eval_alias.rs:16 | Per doc | Render key :91 | Same ops |
| Inline-array scalar filter | Q/mapper/filter/json_match.rs:17 `matches_scalar_value` | Per element | Element | New Filter per `_and/_or/_not` item per element (:42, :60, :77) |
| JSON-object filter | Q/mapper/filter/json_match.rs:109 `matches_json_object` | Per relation item, cid doc, replication head | Object | New Filter per nested field (:194); direct `{f: v}` is serde `!=`, no coercion (:211) |
| Plan-free doc filter | Q/document/convert.rs:138 `matches_document_filter` | Per mutation target | Document | Rebuilds the mapping on every call (:146) |
| Commit nested filter | Q/runner/commits/nested_filter.rs:12, `check_filter_op` :90 | Per link/head item | JSON | Eq/Ne/Gt/Gte/Lt/Lte/In/Nin only; other ops return true (:145) |
| SE equality | Q/plan/se_filter.rs:84-87 | Per doc | Field | Strict JSON `==` |
| Parse | Q/query_parse/filters.rs:18 `parse_filter_value`, :179 | Once | GraphQL AST | Kept as an untyped serde Map; ops re-parsed at eval |
| Split / classify | Q/mapper/filter/split.rs:12 `local_part`, :102 `split_alias`, :136 `split_for_scores`; inspection.rs:60, :130 `is_complex` | Planning | Filter | Simple: scalar part to Scan, relation part to TypeJoin; complex: SelectNode after joins (Q/planner/builder/mod.rs:579-583, :733-748) |

## 4. Ordering, limit, cursor, groupBy, aggregates

| Use case | Where | When | Reads | Kinds / semantics |
|---|---|---|---|---|
| Order parse | Q/query_parse/ordering.rs:22; Q/mapper/types.rs:30 `OrderCondition` | Once | AST | Multi-field list; relation order when path len > 1 (types.rs:74); ASC/DESC (types.rs:21-22) |
| Root order compare | Q/plan/orderby.rs:176 `compare_docs_static`, :104 `compare_values` | Per compare | Field looked up per compare (:227-229), nested path :241 | Nulls first (:113); numbers f64; strings lexicographic (no datetime parse); objects by `to_string()` (:152); cross-type rank :164 |
| Child order (to-many) | Q/plan/type_join/type_join_many/children.rs:44; compare.rs:22 | Per parent | Children | Clones values per compare (compare.rs:7) |
| `_group` order | Q/plan/groupby/rendering.rs:86; node.rs:242 | Per group | First path segment | Non number/string/bool compare Equal |
| Commit order | Q/runner/commits/grouping.rs:107 | Per compare | Commit | NormalValue->JSON per compare |
| Limit/offset | Q/plan/limit.rs:70; Q/planner/builder/groupby.rs:328-335 | Per row | - | `limit: 0` means none (groupby.rs:330, Q/runner/plan.rs:471); applied after aggregates |
| Relation limits | Q/runner/query/nested.rs:352 `apply_relation_limits` | JSON post-pass | Rendered arrays | TypeJoinMany keeps every child until here (children.rs:34) |
| Cursor token | crates/foundation/cursor/src/lib.rs:19, encode :40, decode :47 | Per paged request | - | `{d: doc_id, k: BTreeMap<field, json>}`, base64url-no-pad JSON |
| Cursor plan | Q/planner/builder/cursor.rs:21 `expand_cursor_plan`, :133, :218; Q/mapper/cursor.rs:7 | Planning | `first/after/last/before` | Index seek when supported (DB/read/seek.rs:11, PrefixScan/RangeScan only) |
| GroupBy plan | Q/planner/builder/groupby.rs:20; duplicate Q/runner/plan.rs:348 | Planning | Select | Up to 3 nesting levels (:68-163); injects `{f: {_neq: null}}` for avg over `_group` (:257) |
| GroupBy exec | Q/plan/groupby/node.rs:150 `generate_key`; rendering.rs:16 `build_group_array`, :63, :489 `compute_inline_aggregate` | Start, then per group | All docs | Key text `"{idx}_{value}_"` (node.rs:186-191); `_group` filter errors become false (rendering.rs:63) |
| Aggregate kinds | Q/mapper/types.rs:302 `AggregateType` | - | - | Count, Sum, Average, Min, Max (parse :313-317 matches `COUNT`,`SUM`,`AVG`,`MIN`,`MAX`). `AggregateTarget` (:417): filter, limit, order, group_by. No distinct keyword |
| Plan aggregates | Q/plan/aggregate/node.rs:208; Q/planner/aggregates.rs:120 (duplicate Q/runner/plan_aggregates.rs:13) | Per row or per group | Field, `_group`, relation, inline array (`child_aggregate_source` :220) | Grouped mode applies filter and limit (:160); child-array mode ignores them (sum.rs:61, count.rs:42). Min/Max numeric (max.rs:23; min.rs not confirmed). Sum in f64 |
| Top-level aggregate | Q/runner/query/aggregate.rs:58; planner variant :265 | Once | `fetcher.get_all` (:66), every doc decoded (:72) | Per-doc ACP await (:82) and app check (:103); filter clones fields per doc (:134-137); all kinds f64 (:161-237). benches/benches/query_e2e.rs:19-27 says `_count(User: {})` does not parse: parser dispatch Q/query_parse/parser.rs:147 matches upper-case names only; full behaviour not confirmed |
| Relation / inline-array aggregates | Q/runner/query/relation_aggregate.rs:22 | Post-pass per result row | Rendered JSON | Filter :165-195 (errors -> false); first order condition only (:202); limit :252; Count with group_by counts distinct groups (:273) |
| Commit aggregates | Q/runner/commits/aggregate.rs:142; commits_numeric.rs:24/42/66 | Once | Commit rows | Count, Sum, Average, Min, Max |

## 5. Relations and joins

| Use case | Where | When | Reads | Notes |
|---|---|---|---|---|
| Join directions | Q/plan/type_join/direction.rs:14 | Planning | - | Primary, Inverted, InvertedIndex, OrderedInvertedPrimary |
| One: cached (default) | Q/plan/type_join/type_join_one.rs:587 `build_child_cache`, run in init :1128-1136 | init scans the whole child plan | Child docs keyed by `_docID` or FK; first match kept (:631) | Per parent `extract_fk` :450, `deep_clone` hit :537 |
| One: secondary via FK index | type_join_one.rs:540, called :1183 | Per parent | Index scan + `get_by_ids` :569 | Two awaits per parent, not batched |
| One: InvertedIndex | type_join_one.rs:652, :727-740 | Per child | New IndexScanNode for the parent per child | Residual filter |
| One: OrderedInvertedPrimary | type_join_one.rs:787, :846 | Per child | `get_by_ids(&[id])` parent | Residual + relation filter |
| One: relation filter, merge | type_join_one.rs:1061 `check_relation_filter`, :985 `merge_child`; Q/document/mapping.rs:191 `render_doc_to_json` | Per parent | Child doc | Child rendered to JSON into parent field |
| Many: cached (default) | Q/plan/type_join/type_join_many/children.rs:87; prescope plan_node.rs:20-24, 59-63 | init: full child scan into `HashMap<String, Vec<Doc>>` | Children | Per parent `find_child_docs` :23 clones and sorts; `parent_passes_filter` :517; `merge_children` :303 renders JSON. Parent-scoped mode runs the parent plan twice |
| Many: indexed | children.rs:182-235 | init | One batched InScan over parent ids, then `get_by_ids` | - |
| Many: per-parent | children.rs:538, :584 `scan_children_of` | Per parent | Re-inits and re-runs the child plan | Early stop only with no filter and index order |
| Many: filter cache | type_join_many/cache.rs:20 | init | Separate indexed filter plan | Grouped by FK |
| Join planning | Q/planner/joins/join_one.rs:214, join_many.rs:125, filter_only.rs:187, filter_relation.rs:130, multi_level.rs:143, secondary_id.rs:170, aggregate_joins.rs:564 | Planning | - | Filter-only, multi-level and aggregate joins add TypeJoin nodes |
| `get_by_ids` | DB/read/doc.rs:193-226 | Every id list | Sequential loop, one await per id (`get_by_doc_id`, about 3 KV reads each, DB/collection/crud.rs:189, 255-339) | Not batched |

## 6. Selection, system fields, lookups, commits, explain, defaults

| Use case | Where | When | Reads | Kinds |
|---|---|---|---|---|
| Field mapping | Q/runner/plan.rs:37 `build_mapping` | Once | Select | `_docID` at index 0, `__typename`, aggregates, SIMILARITY, BM25, filter-referenced fields |
| Render + aliases | Q/runner/plan.rs:526 `doc_to_json`; second copy Q/document/mapping.rs:191 | Per row | Render keys | `_deleted` from status, `__typename` from type |
| docID / docIDs lookup | Q/query_parse/parser.rs:908; Q/runner/query/simple.rs:44-65; Q/plan/scan.rs:382 `point_id_for` | Once / per row | Point reads | `_docID` `_eq` becomes a point read |
| showDeleted / `_deleted` | Q/query_parse/parser.rs:927; Q/plan/scan.rs:544, :472 | Per row | Tombstone | `stream_all_with_deleted` |
| Secondary relation ID (`_xID`) | Q/runner/query/select.rs:226-251 | Routing | - | Forces planner + join |
| `_commits` | Q/runner/commits.rs:47; all commits :133; per-cid :98 | Once | Every matching commit into a Vec | Height range pushdown (commits_height.rs:73); per-commit ACP/app await (:140-250); filter :258 with `unwrap_or(true)` (fails open); groupBy :266; order :311; limit :329 |
| Commit fields | Q/runner/commits/grouping.rs:66 | - | - | cid, height, fieldName, docID, delta, collectionVersionId, links, heads, signature |
| Time travel (`cid` arg) | Q/runner/query/select.rs:93 -> Q/runner/version.rs:33, `get_documents_at_cid` :69 | Per cid | Block history | Per-doc ACP; filter via `matches_json_object` (:167-178) |
| `_version` field | Q/runner/version.rs:313, `get_commits` per doc :437 | Per result doc | Commits | Composite only, sorted by height |
| latestCommits | grep finds it only in CLI introspection | - | - | not confirmed as a query root |
| Explain modes | Q/query_parse/explain.rs:12; Q/query_parse/parser.rs:34; Q/runner/explain/mod.rs:67/109 | Per request | - | Simple (default), Debug (no execution), Execute (Q/runner/explain/execute.rs:28 repeats routing :180). `@exhaustive` found by substring (explain/mod.rs:71) |
| Defaults | Q/plan/mutation/add.rs:79-107; validated DB/collection/validation.rs:5 | Create only | Schema `default_value` | `UTC_NOW` resolved once per request (Q/runner/mutation.rs:233). No read-time default found (not confirmed) |

## 7. Secondary indexes

| Use case | Where | When | Reads | Kinds |
|---|---|---|---|---|
| Stored index kind | SC/index.rs:912 `IndexKind` | Definition | - | Ordered{unique}, Vector, FullText |
| Runtime dispatch | DB/index/manager/index_type.rs:19 `IndexType` | Every index read/write | - | Simple, Unique, FullText, Vector; get/scan/scan_prefix/scan_range error for FullText and Vector (:187-266) |
| Encrypted index | SC/index.rs:238 `EncryptedIndexType`; DB/merge/push_docs.rs:800-862 | Push to peer | Full doc decode | Equality (only variant) |
| Value extraction (array, JSON, DateTime, composite) | DB/index/manager/value_extraction.rs:68 `extract_index_values`, :121 `expand_value_for_indexing`, :298 `cartesian_product` | Per doc per index on write and backfill | Doc fields | One entry per distinct array element (O(n^2) dedupe :285); empty array -> Null; JSON -> leaf entries; DateTime coerced :99; vectors not expanded :106; composite = cartesian product; schema field set rebuilt per call (:74, linear lookup :95) |
| Unique check | DB/index/manager/unique.rs:17; manager/mod.rs:176; value_extraction.rs:11 | Create/update | Validated read | NULL never conflicts |
| Condition parsing | Q/planner/index_selection/conditions.rs:155; types.rs:198 | Planning; re-parsed in :214, :453, :339, filter_to_scan.rs:58 | Filter JSON | Recurses `_and` only; `_any/_all/_none` wrap an op; non-op key = JSON path part |
| Index usability | conditions.rs:209 `can_use_index` | Planning | - | Ordered only; first field needs Eq, Gt, Gte, Lt, Lte, In, Nin, Ne, Like, Nlike, Ilike, Nilike; Any/All allowed, None not |
| Forced full scan | conditions.rs:15 `should_fallback_to_full_scan` | Planning | - | null with `_gte`; null `_lte` on nested JSON; null `_ne` on root JSON; JSON Any/All with negative or nested op; JSON range with non-number; root JSON like; JSON `_in` with object or empty; array Eq/Ne vs list |
| Scoring | conditions.rs:448, :413 | Planning | - | +(10-i) per prefix field, +5 Eq, +4 In, +3 range, +3 unique; lowest count wins when all have one |
| Cost estimate | Q/planner/index_selection/estimate.rs:34, :71; DB/read/index_count.rs:16 | Before planning, 2+ usable indexes; skipped for show_deleted, cursor, point id (:118-131) | Index keys (`count_up_to`) | INITIAL_PROBE_CAP=32 (:22), ESTIMATE_CAP=1024 (:20) |
| Scan types | Q/planner/index_selection/types.rs:128; filter_to_scan.rs:46 | Planning | - | ExactMatch, PrefixScan, RangeScan, InScan{values,suffix_values}, OrScan; ScanValueFilter Like/Nlike/Ilike/Nilike (types.rs:67); DESC swaps bounds (:216); composite range on next field (path_bounds.rs:80); top-level `_or` -> OrScan only when every branch uses the same index (:564) |
| JSON bounds, value normalisation | path_bounds.rs:15, :25, :49 `order_in_values`; values.rs:72, :142 | Planning | Collection fields | PathMin, PathMax, EmptyArray sentinels; Float64->Float32, Int->Float, RFC3339 String->Time; `_all` adds empty-array branch (empty_array.rs:22, json_empty_array.rs:20) |
| Final choice | Q/planner/builder/index_methods.rs:22, :131 (child, ignores estimates), :192 | Planning | - | Order-only PrefixScan fallback; limit pushed only with no filter and no group_by (:32) |
| Streaming scan | DB/read/index_stream.rs:29, :38, :114 | Prefix/Range with no limit or offset | Per entry: value filter, seen set, one `get_by_short_ids` point read (:137) | - |
| Collected scan | DB/read/doc.rs:321 `get_by_index_scan` | ExactMatch, InScan, OrScan, limited scans | `collect_all` per IN value (:439-465), dedupe, `resolve_doc_id_pairs` (:573); OrScan reloads collection and index per branch (:544) | Duplicated in DB/read/lensed/fetcher/scan.rs:92 and DB/read/lensed/autocommit/scan.rs:81 |
| Key encoding | ST/keys/datastore/index_key.rs:122; ST/field_value.rs:55 `encode_field_value`, :250; ST/index/simple.rs:83 `entry_key` | Every write and probe | - | `/col/idx/fields(/docShortID)` (ST/index/mod.rs:14) |
| Key decoding | ST/index/range_iterator.rs:447 `next`, :377, :306, :327; ST/field_value.rs:151 `decode_field_value` | Every visited entry | - | Every field decoded even when only doc id is needed |
| Deferred overlay on read | DB/index/manager/read.rs:32 `read_index`, :85 `owed` | Every scan, estimate, count of a deferred index | Whole pending log; per owed doc re-read and re-extract | IndexOverlay(hidden, added) |

## 8. Index maintenance and backfill

| Use case | Where | When | Reads | Per-doc work |
|---|---|---|---|---|
| Write hooks | DB/index/manager/mod.rs:772, :820, :877, :940; merge :677, :719; callers DB/collection/index.rs:36,181,193,248 | Each doc write, in-txn | Old + new doc | Extract both value sets, delete old, save new; deferred indexes `owe` instead |
| Save by kind | ST/index/simple.rs:203; ST/index/fulltext.rs:382; DB/index/vector/index.rs:423 | Per value set | - | Vector save inserts into the engine, may build inline |
| Deferred (blind counter writes) | DB/index/manager/deferred.rs:16, :23 `owe`, :57, :78, :119, :157 | Counter increments | Position record | Simple indexes only (:63) |
| Drain | DB/index/deferred/drain.rs:95, :149, :199, :314; task.rs:161 | Background after commit | 256..8192 log entries (:24-25) | LiveDocs::get, extract, keys; IndexManager rebuilt per apply (:241) |
| Backfill | DB/index/backfill.rs:319 `backfill_batches`, :538 `index_batch`, :508; DB/index/manager/mod.rs:611 | After index create, background, resumable | Per doc: lens `migrate_to_active`, extract, save | PAGE_ITEMS=256 (DB/index/pages.rs:27), halved on conflict, doubled on commit (:73) |
| Reindex after migration | DB/index/manager/rebuild.rs:19 | Migration rebuild | - | Unique settled by unique.rs:187 |
| Vector upkeep | DB/index/vector/rebuild_task.rs:34; index.rs:261, :276, :294 | Background | - | HNSW rebuild on waste; DiskANN merge |
| Index drop | ST/index/simple.rs:247 `remove_all`; fulltext.rs:448 | Drop | Collects every key first | - |

## 9. Full-text (BM25) and vector search

| Use case | Where | When | Reads | Kinds / per-candidate work |
|---|---|---|---|---|
| FTS config | SC/index.rs:270 `FullTextIndexDescription` | Definition | - | language (list :312), k1=1.2, b=0.75 |
| Tokenizer | ST/index/fulltext.rs:28, :62, :130 `tokenize_with_freqs` | Write and query | - | 16 languages, else English |
| Postings | fulltext.rs:214, :233, :398, :432, :161 (256 stats shards :123) | Each doc write | First value, String only (:205) | Key `/col/idx/term/docShortID` -> [tf u32, field_len u64] |
| BM25 scoring | fulltext.rs:313 `search_scored` | Once per query per FTS field, before planning | Every posting of every term (`collect_all` :342) + stats scan (:176) | idf = ln((N-df+0.5)/(df+0.5)+1); tf_norm = tf(k1+1)/(tf+k1(1-b+b*dl/avgdl)) |
| Score precompute | Q/runner/query/nested_fulltext.rs:25, :121, :255 | Before planning | Primary relation: `get_all` of parent collection (:270); else `get_by_ids` children (:316) | Scores of several fields summed (:70) |
| Relation-scoped FTS | nested_fulltext.rs:632, :414, :513 | After render, per relation array | Rendered JSON | New in-memory bm25 engine per call, English hardcoded (:678) |
| Hybrid search | DB/search/dense.rs:172, :429, :508 `fuse_rankings_rrf` | API call | Two GraphQL queries | RRF; an `_nin` exclusion disables vector routing |
| Vector algorithms | SC/index.rs:462 `VectorAlgorithm`, :515; DB/index/vector/engine/ann.rs:132 `EngineKind` | Definition / each search | - | Hnsw (default), Flat, IvfPq, IvfFlat, Ssg, DiskAnn; IvfPq/IvfFlat/DiskAnn Cosine only |
| Distance metrics | SC/index.rs:528 `DistanceMetric` -> crates/foundation/defra-core/src/vector/metric.rs:29 `Metric` | Per candidate | - | Cosine, Euclidean, Dot -> Cosine, Euclidean, NegativeDot; distance :51, distance_normalized :77, distance_stored :90, prepare :115, similarity :140 |
| Routing | Q/planner/vector_routing.rs:176 `route`; Q/planner/builder/mod.rs:412-423 | Planning | - | NotRouted: NoLimit, NotOneSimilarity, NotOrderedBySimilarity, NoVectorIndex, ShowDeleted, DimensionMismatch, AmbiguousMetric, MetricMismatch; any filter condition disables routing |
| Routed scan | Q/plan/scan.rs:195, :285 fallback | Query | `vector_search`, k doubled up to 4096 (:21), each widening from scratch | Index distances dropped (DB/read/vector.rs:40-46); SimilarityNode recomputes from JSON |
| Engines per candidate | flat.rs:72 (all nodes, k-heap); hnsw/search.rs:92, :116; ivf/probe.rs:17, ivf/flat/search.rs:43; ivf/pq/search.rs:41-90 + quantize/pq.rs:249; diskann/mod.rs:281, graph.rs:139, :467; ssg/search.rs:14 (all under DB/index/vector/engine) | Per search | Nodes, codes | `distance_stored`; PQ ADC + rerank; HNSW M=16, efc=128, ef=64 (SC/index.rs:603-613) |
| In-index filter | DB/index/vector/engine/ann.rs:20 `Admit`, :26 `AdmitAll` | - | - | Queries pass AdmitAll only (sole caller DB/index/vector/index.rs:191) |
| Chunk similarity | Q/plan/chunk_similarity/listed.rs:63, :107, fallback `get_all` :171; target.rs:110, :123; search.rs:86; best.rs:6, :30; Q/planner/chunk_similarity.rs:85 | Per page of parents | Chunk index | Parent score = max; NormalValue -> JSON -> Vec<f64> per chunk |
| Embeddings | DB/search/embedding.rs:33, :86, :157 prefetch, :186, :353 `embed_query` | Create; update if source changed | Source fields joined by newline (:174) | Remote call; query embeddings not cached (:352) |

## 10. Mutations

| Use case | Where | When | Reads | Kinds |
|---|---|---|---|---|
| Scalar-filter update/delete/upsert -> ids | Q/runner/mutation_inputs.rs:104 `resolve_filter_to_doc_ids`; `get_all` / `get_all_projected` :157-163; `filter.matches` per doc :168-173 | Once per mutation, before ACP (Q/runner/mutation.rs:448) | Whole collection into a Vec | Full Filter; planner, indexes and limit not used |
| Relation / alias filter -> ids | mutation_inputs.rs:117-131 -> `selected_doc_ids` :35 | Same | Full select plan | Full planner |
| Update revalidation | Q/plan/mutation/update.rs:351; per-id `get_by_ids(_projected)` :412-431; re-check :442-449 | Per target | One fetch per id | `local_part` only; relation part not rechecked (Q/runner/mutation.rs:962-968) |
| Delete | Q/plan/mutation/delete.rs:176-231; filter path :234-243 | Per mutation | Batch `get_by_ids` | No re-check on the id path |
| Upsert | Q/runner/mutation.rs:1000-1034; Q/plan/mutation/upsert.rs:304, :487-490 | Per mutation | Same full scan | Created / Updated; more than one match is an error |
| Truncate with filter | Q/runner/mutation.rs:219-224; Q/mapper/mutation.rs:195; DB/collection/ops/truncate/filtered.rs:16,39,81 | Pages of 1000 (:10), one txn each | `matching_doc_ids` via planner | Full filter |
| Update operators | Q/mapper/input_op.rs:24 `FIELD_OPS`, :29 `InputOp` | Per mutation | Input | set, increment, insert, delete, replace; InputOp Set, Increment, Text, JsonDelete; TextOp Insert, Delete (crates/foundation/defra-core/src/text_op.rs:16) |
| Applying ops | Q/plan/mutation/update_ops.rs:16, :31, :69; crates/building-blocks/document/src/field_op.rs:11 | Per target | Current values | FieldOp Set, Increment, Edit, Paths, Operand; JSON edits Set, Map, Delete (crates/foundation/defra-core/src/json_crdt.rs:39) |
| Decided-on fields | Q/update_parts/mod.rs:171 `planned`, :199 `compared` | Plan time | Schema, indexes, filter fields | - |
| Field validation | DB/collection/validation.rs:33 `validate_document`, :102-122 | Every write (DB/collection/crud.rs:579,614,634) | Doc values | Nillability, kind, array size, immutability |
| DB write pipeline | DB/write/update.rs:44, :85; DB/write/create.rs:294 | Per doc | - | No filter evaluation in DB/write (grep) |

## 11. Subscriptions and events

| Use case | Where | When | Reads | Kinds |
|---|---|---|---|---|
| GraphQL SSE subscription | HTTP/handlers/graphql/query.rs:441 `graphql_sse`, subscribes to all Update events :449 | Per Update event per subscriber | Event: doc_id, cid, collection_id, block (crates/foundation/events/src/event.rs:311) | Pre-check by docID only (:530, Q/subscription.rs:71); then query re-scoped to docID+cid (Q/subscription.rs:100, :360), re-serialized, full parse/plan/execute (:538-563); empty result skipped :568 |
| FFI subscription | crates/entry-points/ffi/src/query/exec.rs:358, 363, 394 | Same | Same | Same |
| Event stream gate | HTTP/handlers/events.rs:91; query built :138, :161 | Per event, gated collections | One query per event | ACP through the query |
| Update/arrival journal | DB/event/updates.rs:85 (page <= 1024 :106); DB/event/gate.rs:40, :49, :130 | Per page | Journal rows | ACP only, no filter |

## 12. Replication filters

| Use case | Where | When | Reads | Kinds |
|---|---|---|---|---|
| Validation | crates/database/replication-filter/src/lib.rs:12, `validate_op` :83 | Replicator set | Schema; fields must be `@immutable` scalar LWW (:61, :66) | `_and`, `_or` (:32), `_eq`, `_ne`, `_gt`, `_gte`, `_lt`, `_lte` (:91), `_in`, `_nin` (:98); Acp variant refused (:18) |
| Push evaluation | lib.rs:138 `QueryReplicationFilterMatcher::eval` | Per head per filtered replicator | Doc JSON | Parsed Filter cached by condition JSON, cleared at 256 (:141-150); evaluates via `matches_json_object`; Acp always false (:153) |
| Live push | crates/database/p2p/src/replicator.rs:496; crates/database/p2p/src/sync/coordinator/broadcast.rs:361; DB/merge/broadcast_mutator/batch.rs:24, 197 | Per committed write | `doc.to_map` | Chunks decided by parent (replicator.rs:505-513) |
| Existing-doc push | DB/merge/push_docs.rs:305; push_docs/follow.rs:120; selection.rs:10 (full `/d/<col>/` key scan :44-61) | Replicator setup or retry | Every doc, decoded one at a time | Same matcher |
| Receive | DB/replication_filter.rs:17 trait; DB/receive_gate.rs:49-77; FFI crates/entry-points/ffi/src/replication_filter.rs:106 | Per received composite head (branchable skipped :61) | CBOR field values of the commit | Opaque embedder callback |

## 13. Views, downsampling, rollups

| Use case | Where | When | Reads | Kinds |
|---|---|---|---|---|
| Live view | Q/planner/view_builder.rs:55 `build_view_plan`; filter :165-174; LensNode :220-229; ViewNode :240; user filter above the view :248 | Per query | Source plan | Select rebuilt from stored JSON on every plan; user filter not pushed into source |
| Materialized view read | Q/planner/cached_view_builder.rs:19; Q/plan/cached_view_fetcher.rs:68-85 | Per query | Entire cache | User filter in a SelectNode |
| View refresh | DB/view/ops.rs:119 `refresh_views`; clear :268; build :286, query :309-326, write :346-356 | View create, explicit refresh | Full live result in memory | Not incremental, never on write. `start_scheduled_view_refresh_task` (:189) has no caller (grep) |
| Downsample aggregates | DB/downsample/types.rs:11 `AggregateField`; :20 `SourceKind` | - | - | Count, Sum, Avg, Min, Max; Raw{measure_field} or Downsample (a downsample of a downsample is the rollup) |
| Downsample job | DB/downsample/task.rs:51, REFRESH_EVERY 250 ms (:16), all plans :73, per event (DB/downsample/execute.rs:530), full rebuild on dropped events :91 | Continuous background | All source docs each tick (`load_source_documents` execute.rs:47, :485-491) | Per doc: 2 read txns (`latest_doc_priority` :21, `find_downsample_target` :67), then `get_commits` (:437-445) |
| Window math | DB/downsample/aggregate.rs:191, :13, :57, :204, :263-268, avg :273-276; persist execute.rs:470 | Per doc with new commits | Commit rows | BTreeMap buckets |
| Source rules | DB/downsample/parse.rs:214, :223-235 | Plan build | - | Rejects lens, Filter, Limit, Offset, OrderBy, DocIDs, CID, GroupBy |
| Write validation / GC | DB/downsample/validate.rs:43; DB/downsample/gc.rs:280, :318-320 | Each source write / manual HTTP `/gc` | All source docs (GC) | Closed-bucket check; retention |
| Continuous rollup as a separate feature | grep `rollup`, `continuous` | - | - | absent (rollup = downsample of a downsample) |

## 14. Backup

| Use case | Where | When | Reads | Notes |
|---|---|---|---|---|
| Export | DB/backup/export.rs:58; query per collection :171-176; FK rewrite :193-240; one String :249-277; chunks export vectors only :135-146 | Per call | Full read plan, ACP via identity | Whole DB materialized as one String |
| Import | DB/backup/import.rs:106; whole-file parse :116; `Document::from_map` :259; batches 128 docs / 1 MiB (DB/backup/batch.rs:8, 11); `save_many` :379 (Q/documents/save_many.rs:49); forward refs :288 | Per call | File | Upsert by docID |

## 15. Lens on read

| Use case | Where | When | Reads | Notes |
|---|---|---|---|---|
| Per-doc migration | DB/read/lensed/fetcher/migration.rs:234 `process_document`, `doc_to_lens_doc` :203; callers fetcher/fetch.rs:68,105,284, stream.rs:41, autocommit/fetch.rs:74,133,207,259 | Per fetched doc whose version differs | Doc + GenerationCache (generation_cache.rs:24) | crates/foundation/lens/src/pipeline.rs:106, `apply_transform` :259 per hop; wasm.rs:300 `transform_doc`, new store per call (engine/mod.rs:13-14) |
| Write-back | migration.rs:314 `update_datastore` (:325-336) | Active version, writable txn | - | Rewrites blob and indexes during a read |
| Filter vs migration | Scan filters fetcher output, assumed migrated | - | - | not confirmed |

## 16. Access control and encryption

| Use case | Where | When (relative to filter) | Reads | Kinds |
|---|---|---|---|---|
| ACP read | Q/plan/permission_filter.rs:412, `allows` :81, dac bypass :82 | Per doc after scan filter, joins and complex filter; before similarity, groupBy, aggregates, order, limit (Q/planner/builder/mod.rs:759-761; Q/runner/plan.rs:322-330); also on join children (Q/planner/joins/filter_relation.rs:88, sub_joins.rs:348, multi_level.rs:99, aggregate_joins.rs:510) | Doc ID | `DocumentPermission::Read`; 16 in flight |
| App read validator | Q/access_hooks/read.rs:24, :109 | Per doc after ACP | Doc ID | - |
| ACP on mutations | Q/runner/mutation.rs:412, :521-646 | Per target, sequential, after filter resolution | Doc ID | Read then Update/Delete |
| Encrypted search ACP | Q/runner/query/select.rs:514 | Per returned id, sequential | Doc ID | Read |
| NAC | DB/access/nac.rs:77 | Per operation, not per doc | NAC store | NodePermission |
| DAC | DB/access/dac/mod.rs:54-216 | Policy add/list/get only | Policies | Per-doc enforcement is ACP |
| SE filter | Q/planner/builder/se_detection.rs:16 (top-level `_eq` only :69-72); Q/plan/se_filter.rs:71 | Per doc right after scan, before joins and ACP (Q/planner/builder/mod.rs:562-571) | Plaintext field | `_eq` |
| Remote SE query | Q/runner/query/select.rs:430; DB/merge/se/storage.rs:78 | Per `encrypted_<C>` query | Artifacts (prefix scan per tag, intersect) | `_eq` |
| SE artifacts | DB/merge/se/artifact_gen.rs:88 (HMAC); broadcast_mutator/mod.rs:213; composite_persist.rs:409 | Per write, merge, push | Field values | - |
| Field decryption | DB/merge/merge_handler/encryption.rs:70 | At merge; datastore holds plaintext (Q/plan/se_filter.rs:79-80) | Blocks + KMS | not confirmed for every path |

## 17. Postgres wire surface (translated to GraphQL text, then executed)

| Feature | Turned into | Where |
|---|---|---|
| Entry | SQL parsed twice (params.rs:59-61, PG/bridge/mod.rs:181-187), GraphQL text sent to executor (parsed a third time) | PG/handler/execute.rs:23; PG/handler/mod.rs:67-85 |
| SELECT one table, alias, CAST stripped | `T(filter, order, limit, offset) { fields }`; alias replaces the field name | PG/bridge/dml.rs:17; PG/bridge/expr.rs:253, :261-263 |
| SELECT * | literal `*` in selection; validity not confirmed | expr.rs:265-266 |
| SELECT without FROM | evaluated in pg-compat | expr.rs:294; execute.rs:101 |
| WHERE | `=,<>,>,>=,<,<=` -> `_eq,_ne,_gt,_ge,_lt,_le`; AND/OR/NOT -> `_and/_or/_not`; IS [NOT] NULL -> `_eq/_ne null`; [NOT] IN -> `_in/_nin`; [NOT] LIKE, [NOT] ILIKE -> `_like/_nlike/_ilike/_nilike`; [NOT] BETWEEN -> `_and[_ge,_le]` / `_or[_lt,_gt]`; functions, arithmetic, col=col, subqueries rejected | expr.rs:11-125, :80-84 |
| ORDER BY, LIMIT/OFFSET | `order`, `limit`, `offset`; NULLS ignored; literals only | expr.rs:219, :237 |
| JOIN (INNER, LEFT) | One query per side with `_in` of left values; nested loop in memory; ON operator ignored; ORDER BY ignored; WHERE pushed to primary only | PG/bridge/join.rs:105-162; PG/handler/query_join.rs:22, 41-60, 95-136, 159-227 |
| Aggregates | One GraphQL request per aggregate; COUNT(DISTINCT) fetches all values and dedups in a HashSet | PG/bridge/aggregate.rs:42; PG/handler/query_aggregate.rs:25-121 |
| GROUP BY / HAVING | `groupBy` + COUNT(GROUP); HAVING re-parsed per group row in pg-compat; over a JOIN SUM/AVG/MIN/MAX return the row count | aggregate.rs:87, :202; query_aggregate.rs:124-171, 332-435; query_join.rs:315-336, 375-379 |
| DISTINCT, UNION/INTERSECT/EXCEPT | In memory keyed on `doc.to_string()`; outer ORDER BY/LIMIT dropped | PG/handler/query_distinct.rs:54-62; PG/handler/query_set_ops.rs:12-82, 153-190 |
| IN/EXISTS subquery | absent (variant never constructed) | PG/bridge/mod.rs:159 |
| INSERT / ON CONFLICT / UPDATE / DELETE | `add_T`, check + `add_`/`update_`, `update_T`, `delete_T`; cascade from in-memory FK metadata | dml.rs:119, 189-294, 310, 366; PG/handler/cascade.rs:10 |
| DDL | CREATE TABLE -> SDL; CREATE INDEX, ALTER, DROP metadata only | PG/bridge/ddl.rs:11; execute.rs:105-162 |
| Parameters | Raw SQL stored; `$n` pasted as text with a regex built per call | PG/handler/protocol.rs:51-74, 88-107; PG/bridge/params.rs:11-37 |
| Output | Full Vec of rows, `_max_rows` ignored | PG/encode.rs:18-40; protocol.rs:92 |

# Part 2: request path costs

| Stage | What happens | Where |
|---|---|---|
| HTTP entry | `check_encrypted_fields` full parse (P2P off); `graphql_operation` full parse for NAC permission | HTTP/handlers/graphql/query.rs:190, 66, 121-122 |
| HTTP to executor | `execute_with_context` -> `prepare_request` -> execute_prepared loop | HTTP/query_context.rs:18, 33-37 |
| Node entry | `execute_autocommit_request`; prepare on caller, then retry-on-input loop | crates/entry-points/defra-node/src/lib.rs:1014, 1033; request_path.rs:49, 89 |
| Worker hop | `PooledExecutor::execute_prepared` one hop unless on a worker | Q/pooled/mod.rs:105-146; crates/foundation/workers/src/pool/detached.rs:68 |
| Routing parse | Text containing "mutation" parsed again to find the target doc | Q/pooled/route.rs:26, 54-58 |
| Mutation prepare | Full parse, kept in `PreparedMutations.parsed` | Q/runner/prepare.rs:17, 27, 31; Q/runner/executor.rs:129 |
| Parse | graphql_parser AST, fragment cycle check, variables substituted during parse, AST -> mapper Select/Mutation | Q/executor.rs:190-204; Q/query_parse/parser.rs:479, 485, 494 |
| Validate + run | `run_prepared` reuses or reparses; `validate_operation` (async provider lookups); `drive` with `parsed.clone()` | Q/runner/executor.rs:574, 583-620; Q/query_parse/validation.rs:34 |
| Turn | `run_turn_with_delegation` parses again when `parsed` is None (every `execute_in_txn`, every retry) | Q/runner/turn.rs:116, 185, 194-200 |
| Planning | Planner path lists collections and clones every CollectionVersion of the schema (`(**c).clone()`), FTS precompute, estimates, `plan_with_index_info` | Q/runner/query/nested.rs:46, 61-62, 74, 77-93 |

Parse/plan caching today:

| Cache | Key | Holds | Where |
|---|---|---|---|
| GraphQL parse or plan cache | - | absent (no lru/plan_cache/parse_cache found; variables are bound at parse time) | Q/query_parse/parser.rs:494 |
| Introspection schema | schema epoch, one Atom slot | async_graphql dynamic Schema | Q/runner/introspection/cache.rs:19, 40-55 |
| Collection metadata | name, per txn | `Arc<Collection>` | DB/collection/cache.rs:40 |
| Part-ID map | collection version | field -> u32 part id | DB/collection/parts.rs:1-24, 73-91 |
| ACP policies / Zanzibar checks | snapshot Atom / CheckKey | lookup table / bool | crates/engine/acp/src/policy_cache.rs:37; crates/building-blocks/zanzibar/src/engine/cache.rs:66 |
| Join child caches | FK, per execution | Vec<Doc> / Doc | Q/plan/type_join/type_join_many/node.rs:59; type_join_one.rs:587 |
| Replication filter parse | condition JSON, cleared at 256 | Filter | crates/database/replication-filter/src/lib.rs:141-150 |
| Postgres prepared statements | - | absent (raw SQL string only) | PG/handler/protocol.rs:49-61 |

Stored value format and decode:

| Item | Detail | Where |
|---|---|---|
| Format | One value per document: MAGIC, u32 count, per field u32 part id, kind, u64 priority, name, value bytes; custom binary; CBOR for blocks and legacy values | crates/building-blocks/crdt/src/stored.rs:1-6, :139 `encode_parts`, :185 `StoredDocument` |
| Decode entry | `document_from_storage` -> `decode_inner(validate=false)` -> `materialize`; legacy `Document::from_cbor` | stored.rs:336-348 |
| decode | Copies every name and value, builds a BTreeMap, sorts names for duplicates; `decode` also validates by materializing | stored.rs:202, 212-248 |
| materialize | Per part `crdt.materialize` -> NormalValue -> `doc.load` | stored.rs:250-270 |
| Projected read | `get_parts(key, &part_ids)` then validating decode | DB/collection/crud.rs:140-185 |
| Scan | Decodes whole doc, then 3 awaited point reads per doc (`get_doc_id`, `is_deleted`, `load_version`) before any filter | DB/collection/stream.rs:97-130 |
| Into plan row | `normal_value_to_json` -> `Doc { fields: Vec<Option<serde_json::Value>> }` | Q/document/convert.rs:50-96; Q/json_convert.rs:12; Q/doc.rs:14-29 |

Related documents: see Part 1 section 5. Summary: default joins scan the whole child collection into a HashMap in
`init` (type_join_one.rs:587; children.rs:87); FK-index modes await per parent (type_join_one.rs:540-582) or per
child (:787-846); `get_by_ids` awaits per id sequentially (DB/read/doc.rs:193-226).

Response building: `doc_to_json` builds a fresh serde_json Map per row by cloning keys and values
(Q/runner/plan.rs:526-563); all rows go into `Vec<JsonValue>` -> per-select Map -> `QueryResponse`
(Q/runner/query/simple.rs:146-160; nested.rs:112-142; Q/runner/query/mod.rs:117-136; Q/executor.rs:233-235);
HTTP serializes after the whole response is built (HTTP/handlers/graphql/query.rs:215). Nothing streams to the client.
A value is copied at least four times on the read path: decode_inner owned bytes, NormalValue, plan-row JSON, response JSON.

# Part 3: benchmarks (benches/Cargo.toml, files in benches/benches/)

| Bench | Measures | Evidence |
|---|---|---|
| filter | `Filter::matches` on one doc: eq_single, numeric_gte, like_pattern, and_3_conditions, or_5_conditions, nested_and_or, in_10_values; batch_100_docs | filter.rs:26-157 |
| parsing | Parse only: simple_select, filtered, complex_filter, nested_join, mutation, commits | parsing.rs:7-23 |
| planner | Plan construction: simple_scan, with_equality_filter, with_range_filter, nested_join | planner.rs:137-191 |
| query_e2e | QueryRunner over a real store, corpus 100/1000/5000: scan_all, filter_eq, filter_range, order_limit, filter_order_limit, offset_page; indexed: index_eq, index_eq_limit_1, index_eq_limit_10; mutation create | query_e2e.rs:29-49, 114, 140-191 |
| groupby | GroupBy render 10/100/1000 docs; key generation for 1000 docs | groupby.rs:203-225 |
| join_indexed_side | Relation filter on indexed child field, unindexed parent FK, 100k Books / 2k Persons | join_indexed_side.rs:1-12 |
| child_page | Indexed one-to-many child pages including parents without children | child_page.rs:1-5, 118 |
| cursor_codec | Cursor token encode/decode, swept by key count; reject path | cursor_codec.rs:1-10, 33, 50 |
| document_read | Fetch by id (single, batch_50), get_all vs stream, by field value | document_read.rs:66-142 |
| document_codec | JSON in/out, content id, timestamp parse by width and kind | document_codec.rs:1-12 |
| read_baseline | Concurrent HTTP reads (1/4/16/64 readers): by id, page of ten, 300-chunk listing | read_baseline.rs:1-11 |
| lens_index | Indexed query on a lens-migrated collection (pass-through lens, not WASM cost) | lens_index.rs:1-11 |
| deferred_overlay | Indexed query over owed counter-index docs | deferred_overlay.rs:1-10 |
| vector_search | Search per index kind, per corpus, distance kernels per SIMD tier, ivfpq through index | vector_search.rs:27-163 |
| vector_mutations | Insert, update, delete, build, merge per vector index kind | vector_mutations.rs:1-10 |
| sift | SIFT-small search cost and recall | sift.rs:1-11, 73 |
| chunk_rank | Rank articles by best chunk, unrouted vs routed | chunk_rank.rs:1-4 |
| replication_filter | Replicator filter validation swept by predicate width (validation, not per-doc eval) | replication_filter.rs:1-10, 80 |
| acp | Per-doc `check_doc_access` allow/deny, result-set multiplier, registration | acp.rs:1-12, 69-170 |
| acp_owed | Owed ACP changes: stage, settle, decide | acp_owed.rs:1-12 |
| events | Event-bus publish fan-out by subscriber count | events.rs:1-12 |
| backup | Export (query engine render) and import (mutator), signed-node import | backup.rs:1-12, 71-141 |
| introspection | `__type` queries with schema cache off/on | introspection.rs:1-12 |
| merge_indexed, json_merge, text_merge | Field merges with/without index; JSON and Text CRDT merges | merge_indexed.rs:1-3; json_merge.rs:1-12; text_merge.rs:1-12 |
| schema_validate | Schema and collection validation | schema_validate.rs:1-12 |
| Not covered by any bench | Subscription re-query per event, view refresh/read, downsample tick, pg-compat, top-level aggregate, `_commits` queries, BM25 query, mutation-by-filter | grep of benches/benches (not confirmed exhaustively beyond file headers) |
