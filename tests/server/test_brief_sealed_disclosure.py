"""Operator-visible accounting for sealed source chunks excluded by brief."""
from __future__ import annotations

import json
from unittest.mock import patch

from daecore.server.search.brief import BriefCorpusResults
from tests._server_test_helpers import _load_server_with_config
from tests.server.test_server_memory_tools import _BASIC_TOML


def test_brief_discloses_scoped_sealed_chunks_in_json_and_markdown():
    server, _ = _load_server_with_config(_BASIC_TOML)
    server._cache_clear()
    corpus = BriefCorpusResults([], sealed_excluded_count=3)
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    with patch.object(
        server, '_search_brief_channels', return_value=(corpus, None, {}),
    ), patch.object(
        server, '_embed', return_value=[0.0] * 8,
    ), patch(
        'daecore.retrieval.context_composer.retrieve_memory_context',
        return_value=empty_memory,
    ), patch('daecore.memory.store.MemoryStore', autospec=True):
        payload = json.loads(server.brief('q', format='json'))
        markdown = server.brief('q')

    assert payload['sealed_chunks_excluded'] == 3
    assert '3 sealed source chunk(s) were excluded' in markdown
    assert '3 sealed chunks excluded' in markdown
