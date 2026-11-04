"""Concurrent saves cannot discard a recall's already-known support warning."""
import contextvars
from contextlib import closing, contextmanager
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError

from daecore.memory.canonical.database import CanonicalDatabase
from daecore.request_deadline import RequestDeadline, bind_deadline, current_deadline
from daecore.server.lifecycle import get_context
from daecore.server.reads import links
from daecore.server.reads.link_walks import SnapshotRetired
from daecore.server.reads.retries import retry_read
from daecore.server.tool_codes import MCP_TOOL_TIMEOUT_ERROR_CODE
from tests._helpers.memory_revisions import reviewed_revisions
from tests.server.test_recall_support import GUIDE, GUIDE_ID, _recall, _remember, _write

pytest_plugins = ('tests.server.test_recall_support',)
pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _changed_support(served):
    from daecore.memory.records.citations import CitationInput

    tools, base, store = served
    memory = _remember(store, base, 'The installer runs twice.',
                       CitationInput(GUIDE_ID, target_quote='Run the installer twice.'))
    _write(base, GUIDE.replace('Run the installer twice.', 'Run the installer once.'))
    packet = _recall(tools['recall'])
    assert packet['items'][0]['support']['status'] == 'gone'
    return store, memory, packet


def _overlap(monkeypatch, write, *, boundary='close'):
    snapshot, attach = links.link_snapshot, CanonicalDatabase.attach_query_snapshot
    attempts, active = [], []

    def attachment(*args, **kwargs):
        write()
        return attach(*args, **kwargs)

    @contextmanager
    def during_support(*args, **kwargs):
        attempts.append(True)
        active.append(True)
        try:
            with monkeypatch.context() as patch:
                if boundary == 'attachment':
                    patch.setattr(CanonicalDatabase, 'attach_query_snapshot', attachment)
                with snapshot(*args, **kwargs) as pair:
                    yield pair
                    if boundary == 'close':
                        write()
        finally:
            active.pop()

    monkeypatch.setattr(links, 'link_snapshot', during_support)
    return attempts, active


@pytest.mark.parametrize('boundary', ['attachment', 'close'])
def test_recall_keeps_warning_and_ranking_after_an_unrelated_save(served, monkeypatch, boundary):
    store, _memory, before = _changed_support(served)
    writes = []

    def write_once():
        if not writes:
            writes.append(store.remember('An unrelated astronomy observation.').record.id)

    attempts, active = _overlap(monkeypatch, write_once, boundary=boundary)
    after = _recall(served[0]['recall'])
    assert len(attempts) == 2 and len(writes) == 1 and not active
    assert [(item['id'], item['rank'], item['support']) for item in after['items']] == [
        (item['id'], item['rank'], item['support']) for item in before['items']]
    assert 'link_support_unavailable' not in {notice['code'] for notice in after.get('notices', ())}


def test_support_retries_release_leases_and_keep_the_original_deadline(served, monkeypatch):
    store, _memory, _packet = _changed_support(served)
    writes, caller = [], []
    access = links.reader_access

    def capture_caller(*args, **kwargs):
        if not caller:
            caller.append(current_deadline())
        return access(*args, **kwargs)

    monkeypatch.setattr(links, 'reader_access', capture_caller)

    def write():
        assert current_deadline() is caller[0], 'support replaced the caller deadline'
        assert len(writes) < 12, 'support renewed the caller deadline'
        writes.append(store.remember(f'Unrelated astronomy observation {len(writes)}.').record.id)

    attempts, active = _overlap(monkeypatch, write)
    waited = []

    def wait(seconds):
        assert not active, 'a retry retained its failed read leases'
        waited.append(seconds)

    monkeypatch.setattr('daecore.server.reads.retries.time', SimpleNamespace(sleep=wait))

    remaining = RequestDeadline.remaining
    monkeypatch.setattr(RequestDeadline, 'remaining', lambda self:
        0 if caller and self is caller[0] and len(writes) == 12 and not active else remaining(self))
    with pytest.raises(MCPError) as failure:
        _recall(served[0]['recall'])
    assert failure.value.error.code == MCP_TOOL_TIMEOUT_ERROR_CODE
    assert len(attempts) == 12 and len(waited) == 11 and not active


def test_support_without_a_request_budget_keeps_explicit_retry(served, monkeypatch):
    store, memory, _packet = _changed_support(served)
    attempts, _ = _overlap(monkeypatch, lambda: store.remember('Unrelated astronomy observation.'))
    access, _ = links.reader_access('all', cwd=None)
    with bind_deadline(None), pytest.raises(SnapshotRetired):
        retry_read(lambda: links.recall_support([memory], searcher=get_context().searcher(allow_build=False),
                   get_store=lambda: store, access=access), retryable=lambda exc: isinstance(exc, SnapshotRetired))
    assert len(attempts) == 1


def test_support_retries_a_search_projection_withdrawal(served, monkeypatch):
    from daecore.storage.index import connections

    _store, memory, _packet = _changed_support(served)
    removed = []

    def remove_once():
        if not removed:
            with closing(connections.open_db(served[1])) as conn:
                removed.append(conn.execute('DELETE FROM chunks WHERE memory_id=?', (memory,)).rowcount)
                conn.commit()

    attempts, _ = _overlap(monkeypatch, remove_once)
    packet = _recall(served[0]['recall'])
    assert removed == [1] and len(attempts) == 2
    assert packet['items'][0]['support']['status'] == 'gone'
    assert 'link_support_unavailable' not in {notice['code'] for notice in packet.get('notices', ())}


def test_support_retry_cannot_attach_a_flag_to_an_old_memory_revision(served, monkeypatch):
    from daecore.memory.annotation_writes import annotate_record

    store, memory, _packet = _changed_support(served)
    writes = []
    writer = contextvars.copy_context()

    def annotate_once():
        if not writes:
            # The competing writer owns mutation authority independently of
            # the recall whose snapshot this controlled interleaving holds.
            writer.run(annotate_record, store, memory, content='A new qualification of the installer claim.',
                       expected_revisions=reviewed_revisions(store, memory))
            # Notes change edit tokens without retiring query snapshots. An
            # overlapping save forces retry, which must still check that token.
            store.remember('An unrelated astronomy observation.')
            writes.append(True)

    attempts, _ = _overlap(monkeypatch, annotate_once)
    packet = _recall(served[0]['recall'])
    assert len(attempts) == 2
    assert packet['items'][0]['support'] == {'status': 'unavailable'}


def test_support_retry_refuses_changed_access(served, monkeypatch):
    from dataclasses import replace

    store, _memory, _packet = _changed_support(served)
    writes = []
    access = links.reader_access

    def current_access(*args, **kwargs):
        admitted, notices = access(*args, **kwargs)
        return (replace(admitted, epoch='changed-policy') if writes else admitted), notices

    monkeypatch.setattr(links, 'reader_access', current_access)
    attempts, _ = _overlap(monkeypatch, lambda: writes.append(
        store.remember('Unrelated astronomy observation.').record.id))
    packet = _recall(served[0]['recall'])
    assert len(attempts) == 1
    assert [notice['code'] for notice in packet['notices']] == ['link_support_unavailable']
    assert packet['items'][0].get('support', {}).get('status') != 'gone'


def test_retired_searcher_is_not_retried_as_a_data_change(served, monkeypatch):
    from daecore.retrieval.searcher import RetrievalStateChanged

    _store, _memory, _packet = _changed_support(served)

    def retire():
        raise RetrievalStateChanged('the searcher retired')

    attempts, _ = _overlap(monkeypatch, retire)
    packet = _recall(served[0]['recall'])
    assert len(attempts) == 1
    assert [notice['code'] for notice in packet['notices']] == ['link_support_unavailable']
