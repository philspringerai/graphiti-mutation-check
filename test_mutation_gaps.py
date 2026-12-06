"""
Copyright 2024, Zep Software, Inc.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# Unit tests for retrieval and dedup behaviour that the unit and Relate jobs leave open.
# Each test pins one behaviour a caller relies on: the order of results, a result
# that must be kept or dropped, or the node a new mention resolves to.
# No database, network or model key is needed.

import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
from graphiti_core.driver.driver import GraphProvider
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode
from graphiti_core.search.search import edge_search
from graphiti_core.search.search_config import EdgeReranker, EdgeSearchConfig, EdgeSearchMethod
from graphiti_core.search.search_filters import (
    ComparisonOperator,
    DateFilter,
    SearchFilters,
    edge_search_filter_query_constructor,
)
from graphiti_core.search.search_utils import (
    maximal_marginal_relevance,
    node_distance_reranker,
    rrf,
)
from graphiti_core.utils.maintenance.dedup_helpers import (
    DedupResolutionState,
    _build_candidate_indexes,
    _resolve_with_identity_properties,
    _resolve_with_similarity,
)
from graphiti_core.utils.maintenance.edge_operations import resolve_edge_contradictions

T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)


def _unit(vector: list[float]) -> list[float]:
    array = np.array(vector, dtype=float)
    return list(array / np.linalg.norm(array))


def _edge(uuid: str, fact: str, episodes: list[str] | None = None, **values) -> EntityEdge:
    return EntityEdge(
        uuid=uuid,
        source_node_uuid='source',
        target_node_uuid='target',
        name='relates_to',
        group_id='group_1',
        fact=fact,
        episodes=episodes or [],
        created_at=T0,
        **values,
    )


# --- maximal_marginal_relevance -------------------------------------------------


def test_mmr_ranks_distinct_result_above_near_copies():
    """With mmr_lambda=0.5, two near-identical hits are penalised for redundancy."""
    query = [1.0, 0.0, 0.0]
    candidates = {
        'top': _unit([0.95, 0.31, 0.0]),
        'top_copy': _unit([0.94, 0.33, 0.02]),
        'distinct': _unit([0.85, -0.2, 0.48]),
    }

    uuids, scores = maximal_marginal_relevance(query, candidates, mmr_lambda=0.5)

    assert uuids[0] == 'distinct'
    assert set(uuids[1:]) == {'top', 'top_copy'}
    assert scores == sorted(scores, reverse=True)


def test_mmr_without_diversity_returns_most_relevant_first():
    query = [1.0, 0.0]
    candidates = {
        'weak': _unit([0.2, 0.98]),
        'strong': _unit([0.99, 0.1]),
        'medium': _unit([0.7, 0.7]),
    }

    uuids, _ = maximal_marginal_relevance(query, candidates, mmr_lambda=1.0)

    assert uuids == ['strong', 'medium', 'weak']


def test_mmr_ranks_by_direction_not_vector_length():
    """An embedding that is not unit length must not outrank a closer one."""
    query = [1.0, 0.0]
    candidates = {
        'close': [1.0, 0.1],
        'far_but_long': [30.0, 40.0],
    }

    uuids, _ = maximal_marginal_relevance(query, candidates, mmr_lambda=1.0)

    assert uuids == ['close', 'far_but_long']


# --- rrf and edge_search ------------------------------------------------------------


def test_rrf_ranks_hit_found_by_both_searches_first():
    uuids, scores = rrf([['bm25_only', 'both'], ['both', 'vector_only']])

    assert uuids[0] == 'both'
    assert scores[0] > scores[1]


async def test_edge_search_rrf_rewards_bm25_hit_beyond_limit(monkeypatch):
    """BM25 fetches 2*limit candidates, so a fact it ranks third still adds to RRF fusion."""
    limit = 2
    shared = _edge('shared', 'vector top hit, bm25 third')
    bm25_top = _edge('bm25-0', 'bm25 top hit, vector fourth')
    bm25_hits = [bm25_top, _edge('bm25-1', 'b1'), shared, _edge('bm25-3', 'b3')]
    vector_hits = [shared, _edge('vec-1', 'v1'), _edge('vec-2', 'v2'), bm25_top]

    # Like a database LIMIT, each fake returns at most `limit` rows.
    async def fake_fulltext(driver, query, search_filter, group_ids, limit):
        return bm25_hits[:limit]

    async def fake_similarity(
        driver, query_vector, source, target, search_filter, group_ids, limit, min_score
    ):
        return vector_hits[:limit]

    monkeypatch.setattr('graphiti_core.search.search.edge_fulltext_search', fake_fulltext)
    monkeypatch.setattr('graphiti_core.search.search.edge_similarity_search', fake_similarity)

    edges, _ = await edge_search(
        driver=SimpleNamespace(),
        cross_encoder=SimpleNamespace(),
        query='q',
        query_vector=[0.1, 0.2, 0.3],
        group_ids=None,
        config=EdgeSearchConfig(
            search_methods=[EdgeSearchMethod.bm25, EdgeSearchMethod.cosine_similarity],
            reranker=EdgeReranker.rrf,
        ),
        search_filter=SearchFilters(),
        limit=limit,
    )

    assert [edge.uuid for edge in edges] == ['shared', 'bm25-0']


async def test_edge_search_episode_mentions_orders_by_descending_mentions(monkeypatch):
    once = _edge('once', 'mentioned once', episodes=['ep1'])
    thrice = _edge('thrice', 'mentioned three times', episodes=['ep1', 'ep2', 'ep3'])
    twice = _edge('twice', 'mentioned twice', episodes=['ep1', 'ep2'])

    async def fake_fulltext(*args, **kwargs):
        return [once, thrice, twice]

    monkeypatch.setattr('graphiti_core.search.search.edge_fulltext_search', fake_fulltext)

    edges, _ = await edge_search(
        driver=SimpleNamespace(),
        cross_encoder=SimpleNamespace(),
        query='q',
        query_vector=[0.1, 0.2, 0.3],
        group_ids=None,
        config=EdgeSearchConfig(
            search_methods=[EdgeSearchMethod.bm25],
            reranker=EdgeReranker.episode_mentions,
        ),
        search_filter=SearchFilters(),
        limit=3,
    )

    assert [edge.uuid for edge in edges] == ['thrice', 'twice', 'once']


# --- node_distance_reranker fallback path -------------------------------------------


async def test_node_distance_reranker_keeps_center_node_first():
    driver = SimpleNamespace(
        search_interface=None,
        provider=GraphProvider.NEO4J,
        execute_query=AsyncMock(return_value=([{'uuid': 'neighbour', 'score': 1}], None, None)),
    )

    uuids, scores = await node_distance_reranker(driver, ['neighbour', 'center', 'far'], 'center')

    assert uuids == ['center', 'neighbour', 'far']
    assert scores[0] > scores[1]


# --- edge search filters --------------------------------------------------------------


def _filter_matches(filter_query: str, params: dict, valid_at: datetime) -> bool:
    """Evaluate a valid_at filter built only from >= and <= comparisons."""
    expression = filter_query.replace('e.valid_at', 'valid_at')
    expression = re.sub(r'\$(\w+)', r'params["\1"]', expression)
    expression = expression.replace(' AND ', ' and ').replace(' OR ', ' or ')
    return eval(expression, {}, {'params': params, 'valid_at': valid_at})


def test_valid_at_or_groups_keep_an_edge_that_matches_either_group():
    """Two OR'd date windows keep an edge that falls in only one of them."""
    january = [
        DateFilter(date=T0, comparison_operator=ComparisonOperator.greater_than_equal),
        DateFilter(
            date=T0 + timedelta(days=30), comparison_operator=ComparisonOperator.less_than_equal
        ),
    ]
    june = [
        DateFilter(
            date=T0 + timedelta(days=150), comparison_operator=ComparisonOperator.greater_than_equal
        ),
        DateFilter(
            date=T0 + timedelta(days=180), comparison_operator=ComparisonOperator.less_than_equal
        ),
    ]
    queries, params = edge_search_filter_query_constructor(
        SearchFilters(valid_at=[january, june]), GraphProvider.NEO4J
    )
    (valid_at_query,) = [query for query in queries if 'e.valid_at' in query]

    assert _filter_matches(valid_at_query, params, T0 + timedelta(days=10))
    assert _filter_matches(valid_at_query, params, T0 + timedelta(days=160))
    assert not _filter_matches(valid_at_query, params, T0 + timedelta(days=90))


@pytest.mark.parametrize(
    'filters',
    [
        SearchFilters(edge_target_node_uuids=['target-1']),
        SearchFilters(edge_source_node_uuids=['source-1'], edge_target_node_uuids=['target-1']),
    ],
)
def test_every_endpoint_filter_param_is_used_in_the_query(filters):
    """A filter the caller passes must constrain the query, not only fill a param."""
    queries, params = edge_search_filter_query_constructor(filters, GraphProvider.NEO4J)
    query_text = ' AND '.join(queries)

    for param_name in params:
        assert f'${param_name}' in query_text


# --- node dedup -------------------------------------------------------------------------


def test_identity_match_resolves_to_the_oldest_existing_node():
    identity_properties = {'Company': ['domain']}
    older = EntityNode(
        uuid='older',
        name='Acme',
        group_id='group',
        labels=['Entity', 'Company'],
        attributes={'domain': 'acme.example'},
        created_at=T0,
    )
    newer = EntityNode(
        uuid='newer',
        name='Acme Inc',
        group_id='group',
        labels=['Entity', 'Company'],
        attributes={'domain': 'acme.example'},
        created_at=T0 + timedelta(days=1),
    )
    extracted = EntityNode(
        name='ACME Corporation',
        group_id='group',
        labels=['Entity', 'Company'],
        attributes={'domain': 'acme.example'},
    )
    indexes = _build_candidate_indexes([newer, older])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[])

    _resolve_with_identity_properties([extracted], indexes, state, identity_properties)

    assert state.resolved_nodes[0].uuid == 'older'
    assert state.uuid_map[extracted.uuid] == 'older'


def test_single_word_name_variant_resolves_without_llm():
    """A one-word name that differs only by punctuation is fuzzy-matched, not sent to the LLM."""
    candidate = EntityNode(name='Kubernetes', group_id='group', labels=['Entity'])
    extracted = EntityNode(name='Kubernetes.', group_id='group', labels=['Entity'])
    indexes = _build_candidate_indexes([candidate])
    state = DedupResolutionState(resolved_nodes=[None], uuid_map={}, unresolved_indices=[])

    _resolve_with_similarity([extracted], indexes, state)

    assert state.unresolved_indices == []
    assert state.resolved_nodes[0].uuid == candidate.uuid


# --- edge contradiction ----------------------------------------------------------------


def test_contradiction_with_same_start_does_not_end_old_fact_at_its_own_start():
    """An old fact is never given an end date equal to its start date."""
    old = _edge('old', 'Alice works at Acme', valid_at=T0)
    new = _edge('new', 'Alice works at Initech', valid_at=T0)

    invalidated = resolve_edge_contradictions(new, [old])

    assert invalidated == []
    assert old.invalid_at is None
