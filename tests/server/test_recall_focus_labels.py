"""A focused recall reads each source passage's classifier labels from the index.

The focus map may name a passage's role only from scores the classifier this
installation runs produced, so the corpus search result has to carry that
classifier's identity beside the scores; without it every passage read as
unlabeled, however it was classified.
"""
from __future__ import annotations

import json
from contextlib import closing

import pytest

from daecore.server.lifecycle import get_context as serving_context
from daecore.storage.index import chunk_projection, connections, model_policy
from tests._helpers.evidence_ids import shown
from tests._server_test_helpers import _BASIC_TOML, configured_server

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _stamp(posteriors: dict[str, float] | None, labels: list[str]) -> dict:
    from daecore.inference.roles.classifier import CLASSIFIER_BUNDLE

    stamp = {'content_type': labels[0], 'content_types': labels}
    if posteriors is not None:
        stamp.update(facet_posteriors=posteriors, classifier_version=CLASSIFIER_BUNDLE.classifier_version,
                     tau_version=CLASSIFIER_BUNDLE.contract_tau_version)
    return stamp


def test_focused_recall_labels_classified_passages_and_marks_the_rest(monkeypatch):
    from daecore.inference.roles.classifier import CLASSIFIER_BUNDLE
    from daecore.memory.store import MemoryStore
    from daecore.storage.index import generations as gens
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.execution_profile import stamp_embedding_execution

    tau = CLASSIFIER_BUNDLE.contract_tau
    low = {role: 0.0 for role in tau}
    # Above the contract cut, between the broader label and the cut, and never scored.
    strict = {**low, 'constraint': min(1.0, tau['constraint'] + 0.001)}
    broader = {**low, 'constraint': tau['constraint'] / 2}
    passages = {
        'strict': ('Restores must finish within one hour of the outage.', _stamp(strict, ['constraint'])),
        'broader': ('Restores should rarely exceed one hour in practice.', _stamp(broader, ['constraint'])),
        'unscored': ('Restore duration is tracked on the dashboard.', _stamp(None, ['observation'])),
    }
    server, _ = configured_server(_BASIC_TOML)
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    ids = {}
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        for name, (text, stamp) in passages.items():
            (chunk,) = project_chunks([make_chunk(text, source_path=f'docs/{name}.md', **stamp)])
            rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
            ids[name] = shown(conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0])
        conn.commit()
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [1., 0., 0.])])
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **_kwargs: None)
    recall = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}['recall']
    with gens.generation_lease(base):
        packet = json.loads(recall('How long may a restore take?', focus='constraint', workspaces='all',
                                   ctx=None).content[0].text)
    rank = {item['id']: item['rank'] for item in packet['items']}
    assert set(rank) == set(ids.values())
    assert packet['focus_map'] == {
        'constraint': [rank[ids['strict']]],
        'possible': [rank[ids['broader']]],
        'unlabeled': [rank[ids['unscored']]],
    }
