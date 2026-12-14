"""A durable save is inspectable immediately. Only indexed matches belong in search."""
from types import SimpleNamespace

import pytest

from daecore.memory.projection_outbox import OutboxDrainer
from daecore.retrieval.contracts import RetrievalRequest
from daecore.server.memory_projection import MemoryProjection
from daecore.server.reads import execution
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')


@pytest.mark.parametrize('adapter', ['mcp', 'cli'])
def test_inspect_reads_the_save_and_search_requires_publication(served, adapter):
    tools, _, store = served
    record = store.remember('The installer needs a second pass.').record
    identity = shown(record.id) if adapter == 'mcp' else record.id

    def search():
        if adapter == 'mcp':
            packet = rendered(tools['recall']('installer', workspaces='all'))
            assert 'pending' not in packet
            assert packet['returned'] == len(packet['items'])
            return [(item['id'], item['content']) for item in packet['items']]
        reply = execution.execute_search(RetrievalRequest.search('installer', workspaces='all')).response
        assert reply.ok and 'pending' not in reply.to_payload()
        assert all('pending_projection' not in item for item in reply.items)
        return [(item['reference'], item['excerpt']) for item in reply.items]

    assert rendered(tools['inspect'](id=record.id))['content'] == record.content
    assert identity not in dict(search())
    queued, = store.database.pending_projection()
    assert queued.record_id == record.id
    model = SimpleNamespace(embed=lambda *_a, **_kw: [[1., 0., 0.]])
    projection = MemoryProjection(
        config=lambda: store.authority_config, store=lambda: store, model=lambda: model,
        handoff=SimpleNamespace(take=lambda *_a, **_kw: None, discard_record=lambda _id: None),
    )
    worker = OutboxDrainer(store.database, project=projection.project, remove=projection.remove,
                           project_links=projection.links)
    assert worker.drain_once() == 1
    assert not store.database.pending_projection()
    assert [text for key, text in search() if key == identity] == [record.content]
