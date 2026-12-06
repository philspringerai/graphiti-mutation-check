Every bug on this page was planted on purpose, one at a time, in a local copy of getzep/graphiti. None is in Graphiti's code.

# graphiti 736cc2a: 22 planted, 10 caught, 12 survived all three CI jobs, 12 closing tests, 0 dropped

**Method.** Commit 736cc2a. Each bug is a one-line patch in `patches/`. Each ran through the three jobs of `.github/workflows/unit_tests.yml` in order, stopping at the first job that caught it (so a bug the unit job caught was not run on Relate or the database), same test lists and env, with a local venv's pytest in place of `uv run` and `-p no:cacheprovider -rfE` added: unit (Python 3.10.19), Relate (Python 3.11.14), database (Python 3.10.19, Neo4j and FalkorDB). Clean code first: unit 1061 passed, 15 skipped; Relate 66 passed; database 96 passed, 13 skipped; no failures. A bug is caught only by a test that passes on clean code and fails on the bug. The database job ran on the 12 bugs the other two jobs missed; each run matched the clean run, so it caught none, and all 12 closing tests stay. Left out of the database job: `tests/cross_encoder/test_bge_reranker_client_int.py`. It needs the `sentence-transformers` extra, not installed here; its tests build a `BGERerankerClient` and call only `rank`; that client imports none of the patched files. No bug was dropped as equivalent: each survivor's closing test fails on it.

## Caught by the existing suite (10)

| # | file:line | planted change | caught by | job |
|---|---|---|---|---|
| 05 | search_utils.py:1560 | `rrf` sorts ascending | test_edge_cross_encoder_rrf_shortlist.py::test_rrf_shortlist_includes_cosine_top_hit | unit |
| 07 | search.py:407 | cross-encoder shortlist `2 * limit` → `limit` | same test | unit |
| 08 | search.py:470 | final cut `limit` → `limit + 1` | same test | unit |
| 10 | search_utils.py:1663 | node episode-mentions sort ascending | test_episode_mentions_reranker.py::test_episode_mentions_reranker_orders_by_descending_mentions | unit |
| 15 | search_utils.py:98 | parentheses dropped around the group_id OR clause | test_search_security.py::test_fulltext_query_groups_or_clause_for_multiple_group_ids | unit |
| 16 | dedup_helpers.py:34 | fuzzy Jaccard threshold 0.9 → 0.5 | ingestion/test_scheduler.py::test_failed_unit_releases_its_slot_and_its_position (+2) | unit |
| 19 | dedup_helpers.py:345 | ambiguous exact match `> 1` → `> 2` | test_node_operations.py::test_resolve_with_similarity_multiple_exact_matches_defers_to_llm | unit |
| 20 | edge_operations.py:779 | invalidation candidates left unsorted | ingestion/test_resolution_trace.py::test_serial_date_rule_ends_a_fact_at_the_earliest_later_contradiction | unit |
| 22 | edge_operations.py:689 | reverse-edge match ignores the edge name | ingestion/test_resolution_trace.py::test_find_exact_duplicate_edge_rules (+1) | unit |
| 11 | search_utils.py:1612 | node-distance sort reversed | test_graphiti_mock.py::test_node_distance_reranker[GraphProvider.RELATE] | Relate |

## Survived unit, Relate and database jobs (12)

| # | file:line | planted change | what the closing test sees on the bug | closing test |
|---|---|---|---|---|
| 13 | search_filters.py:183 | valid_at groups joined by AND, not OR | an edge inside one of two date windows is filtered out | test_valid_at_or_groups_keep_an_edge_that_matches_either_group |
| 14 | search_filters.py:146 | `m.uuid IN $edge_target_node_uuids` line removed | the target param is set but not in the query | test_every_endpoint_filter_param_is_used_in_the_query (2 cases) |
| 12 | search_utils.py:1615 | center-node check reads `filtered_uuids` | the center node is missing from the result | test_node_distance_reranker_keeps_center_node_first |
| 17 | dedup_helpers.py:287 | identity match takes `matches[-1]` | the new mention resolves to the newer of two nodes | test_identity_match_resolves_to_the_oldest_existing_node |
| 21 | edge_operations.py:824 | `<` → `<=` | a fact with the same valid_at as the new one is invalidated | test_contradiction_with_same_start_does_not_end_old_fact_at_its_own_start |
| 04 | search_utils.py:1557 | `rrf` `+=` → `=` | a BM25-only hit ranks above the hit both searches found | test_rrf_ranks_hit_found_by_both_searches_first |
| 06 | search.py:293 | edge BM25 fetches `limit`, not `2 * limit` | `edge_search` returns `bm25-0` above `shared` | test_edge_search_rrf_rewards_bm25_hit_beyond_limit |
| 09 | search.py:460 | edge episode-mentions sort ascending | least-mentioned fact first | test_edge_search_episode_mentions_orders_by_descending_mentions |
| 01 | search_utils.py:1698 | MMR `(mmr_lambda - 1)` → `(1 - mmr_lambda)` | a near-copy ranks above the distinct hit | test_mmr_ranks_distinct_result_above_near_copies |
| 02 | search_utils.py:1701 | MMR sorts ascending | weakest hit first | test_mmr_without_diversity_returns_most_relevant_first |
| 03 | helpers.py:128 | `normalize_l2` returns its input | a long vector outranks a closer one | test_mmr_ranks_by_direction_not_vector_length |
| 18 | dedup_helpers.py:83 | entropy gate `and` → `or` | `Kubernetes.` is left unresolved by the fuzzy step | test_single_word_name_variant_resolves_without_llm |

All closing tests are in `test_mutation_gaps.py`: Apache-2.0 header, no database, network or key. Each passes on 736cc2a and fails on its bug; inside the unit job the file adds 13 passing cases (1074 passed).

Three spare bugs ran too and are not counted: S2 caught (unit, test_resolution_trace.py::test_edge_resolution_returns_same_values_with_and_without_trace); S1 and S3 survived all three jobs; no closing tests for them.

Rerun one, from the repo root at 736cc2a:
`cp test_mutation_gaps.py tests/ && git apply patches/04-rrf-no-sum.patch && uv run --extra dev pytest tests/test_mutation_gaps.py -k rrf_ranks; git apply -R patches/04-rrf-no-sum.patch`
