"""A focused recall enriches selected passages from the canonical label table."""
from __future__ import annotations

import json
from contextlib import closing

import pytest

from daecore.server.lifecycle import get_context as serving_context
from daecore.storage.index import chunk_projection, connections, model_policy
from tests._helpers.evidence_ids import shown
from tests._helpers.labels import CONTRACT, label, put_label
from tests._server_test_helpers import _BASIC_TOML, configured_server

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_focused_recall_labels_classified_passages_and_marks_the_rest(monkeypatch):
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
    from daecore.memory.store import MemoryStore
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.chunks import make_chunk, project_chunks
    from tests._helpers.execution_profile import stamp_embedding_execution
    from tests._helpers.serving_index import generation_lease_when_free

    tau = CLASSIFIER_BUNDLE.contract_tau
    low = {role: 0.0 for role in tau}
    # Above the contract cut, between the broader label and the cut, and never scored.
    strict = {**low, 'constraint': min(1.0, tau['constraint'] + 0.001)}
    broader = {**low, 'constraint': tau['constraint'] / 2}
    passages = {
        'strict': ('Restores must finish within one hour of the outage.', label('constraint', posteriors=strict)),
        'broader': ('Restores should rarely exceed one hour in practice.', label('constraint', posteriors=broader)),
        'unscored': ('Restore duration is tracked on the dashboard.', None),
    }
    server, _ = configured_server(_BASIC_TOML)
    monkeypatch.setattr('daecore.inference.roles.classifier.current_contract', lambda: CONTRACT)
    with closing(MemoryStore(serving_context().config())) as provisioned:
        provisioned.list_events()
    base = serving_context().config().index_path
    ids = {}
    labels = {}
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        for name, (text, stamp) in passages.items():
            (chunk,) = project_chunks([make_chunk(text, source_path=f'docs/{name}.md')])
            if stamp is not None:
                labels[chunk['classifier_input_digest']] = stamp
            rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
            ids[name] = shown(conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0])
        conn.commit()
    for digest, stored in labels.items():
        put_label(serving_context().memory_store(), digest, stored)
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(serving_context(), 'embed', lambda query: [(query, [1., 0., 0.])])
    logged = {}
    monkeypatch.setattr('daecore.observability.query_log.append_recall', lambda **kwargs: logged.update(kwargs))
    recall = {entry.name: entry.fn for entry in server.mcp._tool_manager.list_tools()}['recall']
    with generation_lease_when_free(base):
        packet = json.loads(recall('How long may a restore take?', focus='constraint', workspaces='all',
                                   ctx=None).content[0].text)
    items = {item['id']: item for item in packet['items']}
    assert set(items) == set(ids.values()) and 'focus_map' not in packet
    # The contract cut confirms the label; the broader one makes a possible
    # match; an unscored passage is unknown, never a weak match.
    assert items[ids['strict']]['labels'] == ['constraint']
    assert items[ids['strict']]['focus_strength'] == round(strict['constraint'], 2)
    assert items[ids['broader']]['labels'] == ['observation']
    assert items[ids['broader']]['focus_strength'] == round(broader['constraint'], 2)
    assert items[ids['unscored']]['labels'] is None and 'focus_strength' not in items[ids['unscored']]
    # The query log still counts the delivered positions by role, as before the reply dropped the map.
    assert logged['strict_role_inventory'] == {'constraint': 1, 'possible': 1, 'unlabeled': 1}
    assert logged['inspection_hint_reasons'] == []
