"""What decides whether an update's real search runs, passes, or leaves a process behind."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import timedelta
from types import SimpleNamespace

import pytest

from daecore.daemon.update import proof as update_proof
from daecore.relay_support.processes import process_start_token
from daecore.subprocesses import no_window_kwargs
from daecore.time_utils import utc_now


@pytest.fixture
def searchable(monkeypatch, tmp_path):
    """An installation where nothing stands in the way of a real search."""
    monkeypatch.setattr('daecore.enablement.sentinel_state', lambda **_kw: 'enabled')
    monkeypatch.setattr('daecore.storage.index.generations.index_exists', lambda _path: True)
    monkeypatch.setattr('daecore.memory.forget.unresolved_forget_requests', lambda _config: [])
    monkeypatch.setattr('daecore.assurance.integrity.breach.BreachWatcher.assert_recall_allowed', lambda _self: None)
    return SimpleNamespace(index_path=tmp_path / 'index.db')


def _due_in(seconds, status='pending'):
    return SimpleNamespace(status=status, execute_after=utc_now() + timedelta(seconds=seconds))


def test_a_healthy_installation_runs_the_search(searchable):
    assert update_proof.no_search_reason(searchable) is None


def test_a_forget_far_enough_away_does_not_stop_the_search(searchable, monkeypatch):
    monkeypatch.setattr('daecore.memory.forget.unresolved_forget_requests', lambda _config: [_due_in(3600)])
    assert update_proof.no_search_reason(searchable) is None


@pytest.mark.parametrize('row', [_due_in(60), _due_in(3600, 'executing')], ids=['due-soon', 'executing'])
def test_a_forget_the_search_could_meet_stops_it(searchable, monkeypatch, row):
    monkeypatch.setattr('daecore.memory.forget.unresolved_forget_requests', lambda _config: [row])
    assert update_proof.no_search_reason(searchable) == 'a forget request is due'


def test_a_turned_off_installation_runs_no_search(searchable, monkeypatch):
    monkeypatch.setattr('daecore.enablement.sentinel_state', lambda **_kw: 'disabled')
    assert update_proof.no_search_reason(searchable) == 'Daecore is turned off'


def test_an_installation_with_nothing_indexed_runs_no_search(searchable, monkeypatch):
    monkeypatch.setattr('daecore.storage.index.generations.index_exists', lambda _path: False)
    assert update_proof.no_search_reason(searchable) == 'nothing is indexed yet'


def test_an_open_breach_runs_no_search(searchable, monkeypatch):
    from daecore.assurance.integrity.breach import BreachRefusedError

    def refused(_self):
        raise BreachRefusedError('recall refused', state=None)

    monkeypatch.setattr('daecore.assurance.integrity.breach.BreachWatcher.assert_recall_allowed', refused)
    assert update_proof.no_search_reason(searchable) == 'a security alert is blocking reads'


def _reply(*codes, is_error=False, **fields):
    packet = {'returned': 0, 'notices': [{'code': code, 'message': code} for code in codes], **fields}
    return {'result': {'isError': is_error, 'content': [{'type': 'text', 'text': json.dumps(packet)}]}}


@pytest.mark.parametrize('reply', [
    _reply(), _reply('rerank_degraded'), _reply('ranking_partial'), _reply('rerank_time_limited'),
    {'result': {'isError': False, 'content': [{'type': 'text', 'text': '{"outcome":"empty","returned":0}'}]}},
], ids=['clean', 'without-the-reranker', 'reranked-in-part', 'too-slow-to-rerank', 'found-nothing'])
def test_a_reply_that_searched_passes(reply):
    """A search on a device too slow to rerank everything in time still searched, so an update proves it."""
    assert update_proof.recall_failure(reply) is None


@pytest.mark.parametrize('code', ['corpus_embedder_unavailable', 'corpus_index_unavailable', 'memory_channel_degraded'])
def test_an_ordinary_looking_reply_that_could_not_search_fails(code):
    assert code in update_proof.recall_failure(_reply(code))


@pytest.mark.parametrize('reply', [
    _reply(is_error=True), {'error': {'code': -32000, 'message': 'store locked'}}, {},
    {'result': {'content': [{'type': 'text', 'text': '{}'}]}},
], ids=['tool-error', 'request-error', 'no-reply', 'not-a-recall-packet'])
def test_a_refused_recall_fails(reply):
    assert 'refused a recall' in update_proof.recall_failure(reply)


def test_a_refusal_keeps_the_server_reason():
    assert 'store locked' in update_proof.recall_failure({'error': {'code': -32000, 'message': 'store locked'}})


@pytest.mark.parametrize('reply', [
    {'result': {}}, {'result': {'content': []}}, {'result': {'content': [{'type': 'text', 'text': 'not json'}]}},
], ids=['no-content', 'empty-content', 'not-json'])
def test_a_reply_with_no_packet_fails(reply):
    assert update_proof.recall_failure(reply) == 'the prepared installation answered a recall with no packet'


class _Journal:
    def __init__(self, directory, process=None):
        self.directory = directory
        self.state = {'proof_process': process}

    def record(self, **changes):
        self.state.update(changes)


def _sleeper():
    return subprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(60)'], **no_window_kwargs())


def test_recovery_stops_the_journaled_process_and_removes_its_credential(tmp_path):
    credential = tmp_path / update_proof.CREDENTIAL
    credential.write_text('{}', encoding='utf-8')
    child = _sleeper()
    try:
        journal = _Journal(tmp_path, {'pid': child.pid, 'start': process_start_token(child.pid)})
        update_proof.stop_survivor(journal)
        assert child.wait(timeout=10) is not None
        assert journal.state['proof_process'] is None
        assert not credential.exists()
    finally:
        child.kill()
        child.wait()


def test_recovery_leaves_a_process_that_only_shares_the_number(tmp_path):
    child = _sleeper()
    try:
        update_proof.stop_survivor(_Journal(tmp_path, {'pid': child.pid, 'start': 'another-process'}))
        assert child.poll() is None
    finally:
        child.kill()
        child.wait()


def test_recovery_with_no_process_changes_nothing(tmp_path):
    journal = _Journal(tmp_path)
    update_proof.stop_survivor(journal)
    assert journal.state == {'proof_process': None}
