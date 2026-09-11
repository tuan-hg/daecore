"""Operator-visible accounting for sealed source chunks excluded by recall."""
from __future__ import annotations

from unittest.mock import patch

from daecore.server.search.recall import RecallCorpusResults
from tests._server_test_helpers import _load_server_with_config
from tests._server_test_helpers import text_of as _text
from tests.server.test_server_memory_tools import _BASIC_TOML


def test_recall_discloses_scoped_sealed_chunks():
    server, _ = _load_server_with_config(_BASIC_TOML)
    corpus = RecallCorpusResults([], sealed_excluded_count=3)
    empty_memory = {'items': [], 'filtered_total': 0, 'filtered_reasons': {}}
    with patch.object(
        server, '_search_recall_channels', return_value=(corpus, None, {}),
    ), patch.object(
        server, '_embed', side_effect=lambda query: [(query, [0.0] * 8)],
    ), patch(
        'daecore.retrieval.context_composer.prepare_memory_context',
        return_value=empty_memory,
    ), patch('daecore.memory.store.MemoryStore', autospec=True):
        markdown = _text(server.recall('q', workspaces='all'))

    assert '3 sealed source chunk(s) were excluded' in markdown
