"""Decoder sessions retain checked inputs only while their readers need them."""
from __future__ import annotations

import json
from contextlib import contextmanager

import pytest

from daecore.document_extraction import DocumentExtractionError, decoder_copy, extract_document
from daecore.document_extraction import session as extraction
from daecore.file_hash import sha256_file
from daecore.input_budget import TimeLimitExceeded
from tests._helpers import extracted_documents as fixtures

pytestmark = pytest.mark.usefixtures('held_decoder')


def test_session_reuses_its_decoder_and_returns_path_independent_results(tmp_path):
    first = fixtures.html(tmp_path / 'first.html')
    second = tmp_path / 'second.html'
    second.write_bytes(first.read_bytes())
    third = fixtures.pdf(tmp_path / 'third.pdf')
    with extraction.ExtractionSession() as session:
        expected = extract_document(first, suffix='.html', sha256=sha256_file(first))
        assert session.extract(first, suffix='.html', sha256=sha256_file(first)) == expected
        child = session._resources.worker.child
        # Same bytes produce the same result, even when the parent opens a different path.
        assert session.extract(second, suffix='.html', sha256=sha256_file(second)) == expected
        assert 'path' not in json.dumps(expected.document) and str(first) not in json.dumps(expected.document)
        assert session._resources.worker.completed == 2
        result = session.extract(third, suffix='.pdf', sha256=sha256_file(third))
        assert result.disposition == 'parsed'
        assert session._resources.worker.child is child
        assert session._resources.worker.completed == 3
        assert child.poll() is None
    assert child.poll() == 0



def test_session_checks_the_captured_bytes_again_even_for_an_earlier_digest(tmp_path):
    path = fixtures.html(tmp_path / 'guide.html')
    digest = sha256_file(path)
    with extraction.ExtractionSession() as session:
        session.extract(path, suffix='.html', sha256=digest)
        path.write_bytes(b'different')
        changed = session.extract(path, suffix='.html', sha256=digest)
        assert (changed.reason, changed.cause) == ('source_changed', 'input_changed')


def test_session_recycles_decoders_and_deadline_applies_to_each_new_document(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction.limits, 'DOCUMENTS_PER_WORKER', 2)
    paths = [fixtures.html(tmp_path / f'guide-{i}.html') for i in range(3)]
    for i, path in enumerate(paths):
        path.write_bytes(path.read_bytes() + f'<!-- {i} -->'.encode())
    with extraction.ExtractionSession() as session:
        session.extract(paths[0], suffix='.html', sha256=sha256_file(paths[0]))
        child = session._resources.worker.child
        session.extract(paths[1], suffix='.html', sha256=sha256_file(paths[1]))
        assert child.poll() == 0
        session.extract(paths[2], suffix='.html', sha256=sha256_file(paths[2]))
        assert session._resources.worker.child.pid != child.pid
        child = session._resources.worker.child
        path = fixtures.pdf(tmp_path / 'slow.pdf')
        monkeypatch.setattr(extraction.limits, 'WORKER_SECONDS', .00001)
        with pytest.raises(TimeLimitExceeded, match='time limit'):
            session.extract(path, suffix='.pdf', sha256=sha256_file(path))
        assert child.poll() is not None


@pytest.mark.parametrize('fault', ['memory', 'limit', 'damaged', 'crash'])
def test_only_a_fresh_decoders_verdict_counts(tmp_path, monkeypatch, fault):
    paths = [fixtures.html(tmp_path / f'doc-{i}.html') for i in range(2)]
    paths[1].write_bytes(paths[1].read_bytes() + b'<!-- different -->')
    fixtures.answer_with(monkeypatch, f'reused_{fault}')
    digest = sha256_file(paths[1])
    with extraction.ExtractionSession() as session:
        session.extract(paths[0], suffix='.html', sha256=sha256_file(paths[0]))
        reused = session._resources.worker.child
        # Removing the capture immediately after its single read also proves a retry uses the same bytes.
        checked = extraction.open_checked_regular

        @contextmanager
        def read_once(path):
            with checked(path) as fd:
                yield fd
            path.unlink()

        monkeypatch.setattr(extraction, 'open_checked_regular', read_once)
        assert session.extract(paths[1], suffix='.html', sha256=digest).disposition == 'parsed'
        assert reused.poll() is not None
        assert session._resources.worker.child.pid != reused.pid


def test_a_reused_decoder_that_died_while_idle_is_replaced(tmp_path):
    first = fixtures.html(tmp_path / 'first.html')
    second = tmp_path / 'second.html'
    second.write_bytes(first.read_bytes() + b'<!-- second -->')
    with extraction.ExtractionSession() as session:
        session.extract(first, suffix='.html', sha256=sha256_file(first))
        idle = session._resources.worker.child
        idle.kill()
        idle.wait()
        result = session.extract(second, suffix='.html', sha256=sha256_file(second))
        assert result.disposition == 'parsed'
        assert session._resources.worker.child.pid != idle.pid


@pytest.mark.parametrize(('mode', 'failure', 'cause'), [
    ('start', 'DecoderStartFailed', 'decoder_start'),
    ('missing_ready', 'DecoderStartFailed', 'decoder_start'),
    ('bad_ready', 'DecoderReplyRefused', 'decoder_reply'),
    ('unavailable', 'DecoderStartFailed', 'decoder_start'),
    ('hang', 'TimeLimitExceeded', 'time_limit'),
    ('late', 'TimeLimitExceeded', 'time_limit'),
    ('blocked_write', 'TimeLimitExceeded', 'time_limit'),
    ('split_deadline', 'TimeLimitExceeded', 'time_limit'),
    ('crash', 'DecoderCrashed', 'decoder_crash'),
    ('memory', 'MemoryLimitExceeded', 'memory_limit'),
    ('input_memory', 'MemoryLimitExceeded', 'memory_limit'),
    ('limit', 'DocumentLimitExceeded', 'file_limit'),
    ('result_limit', 'DocumentLimitExceeded', 'file_limit'),
    *[(mode, 'DecoderReplyRefused', 'decoder_reply') for mode in (
        'reply', 'identity', 'claimed_change', 'bad_json', 'wrong_number', 'oversized',
        'truncated_header', 'truncated_body')],
])
def test_each_failure_keeps_its_cause_and_the_next_document_starts_clean(tmp_path, monkeypatch, mode, failure, cause):
    import time

    from daecore import input_budget
    from daecore.document_extraction import result

    path = fixtures.html(tmp_path / 'guide.html')
    if mode in ('blocked_write', 'split_deadline', 'input_memory'):
        path.write_bytes(b'x' * (4 * 1024 * 1024))
    digest = sha256_file(path)
    with extraction.ExtractionSession() as session:
        with monkeypatch.context() as fault:
            if mode == 'start':
                from tests._helpers import decoder_program

                fault.setattr(decoder_program, 'command', lambda: [str(tmp_path / 'no-decoder.exe')])
            else:
                fixtures.answer_with(fault, mode)
            if mode in ('late', 'blocked_write', 'hang'):
                fault.setattr(extraction.limits, 'WORKER_SECONDS', .3)
            if mode == 'split_deadline':
                fault.setattr(extraction.limits, 'WORKER_SECONDS', .7)
            if mode == 'missing_ready':
                fault.setattr(extraction.limits, 'STARTUP_SECONDS', .5)
            expected = getattr(input_budget, failure, None) or getattr(result, failure)
            started = time.monotonic()
            with pytest.raises(expected) as raised:
                session.extract(path, suffix='.html', sha256=digest)
            assert type(raised.value) is expected and raised.value.cause == cause
            if mode == 'result_limit':
                assert 'result byte limit' in raised.value.reason
            if mode in ('blocked_write', 'missing_ready', 'late', 'oversized'):
                assert time.monotonic() - started < 10
            if session._resources.worker:
                assert session._resources.worker.child is None
        after = fixtures.html(tmp_path / 'after.html')
        assert session.extract(after, suffix='.html', sha256=sha256_file(after)).disposition == 'parsed'


def test_bytes_that_change_while_decoded_say_so(tmp_path):
    path = fixtures.html(tmp_path / 'guide.html')
    with extraction.ExtractionSession() as session:
        # The checked copy differs from the bytes the capture fingerprinted.
        changed = session.extract(path, suffix='.html', sha256='0' * 64)
    assert (changed.disposition, changed.reason, changed.cause) == ('malformed', 'source_changed', 'input_changed')


@pytest.mark.parametrize('fault,cause', [
    ('reply', 'decoder_reply'), ('ready_reply', 'decoder_reply'), ('unknown_reply', 'decoder_reply'),
    ('hang', 'time_limit'),
])
def test_a_refused_reply_or_elapsed_deadline_on_a_used_stream_is_final(tmp_path, monkeypatch, fault, cause):
    from daecore.document_extraction.result import DecoderReplyRefused

    path = fixtures.html(tmp_path / 'guide.html')
    digest = sha256_file(path)
    with extraction.ExtractionSession() as session:
        with monkeypatch.context() as inject:
            fixtures.answer_with(inject, f'reused_{fault}')
            assert session.extract(path, suffix='.html', sha256=digest).disposition == 'parsed'
            child = session._resources.worker.child
            if fault == 'hang':
                inject.setattr(extraction.limits, 'WORKER_SECONDS', .5)
            with pytest.raises((TimeLimitExceeded, DecoderReplyRefused)) as raised:
                session.extract(path, suffix='.html', sha256=digest)
            assert raised.value.cause == cause
            assert child.poll() is not None
        after = fixtures.pdf(tmp_path / 'after.pdf')
        assert session.extract(after, suffix='.pdf', sha256=sha256_file(after)).disposition == 'parsed'
    with pytest.raises(DocumentExtractionError, match='session is closed'):
        session.extract(path, suffix='.html', sha256=digest)


def test_a_copy_cleanup_failure_is_not_hidden_by_a_handled_exception(monkeypatch):
    close = extraction.ExtractionSession.close

    def refuse(self):
        close(self)
        raise DocumentExtractionError('injected stop refusal')

    monkeypatch.setattr(extraction.ExtractionSession, 'close', refuse)
    try:
        raise RuntimeError('an unrelated failure the caller is handling')
    except RuntimeError:
        with pytest.raises(DocumentExtractionError, match='stop refusal'):
            with decoder_copy():
                pass


def test_distinct_sessions_never_keep_two_decoder_heaps_alive(tmp_path):
    path = fixtures.html(tmp_path / 'guide.html')
    with extraction.ExtractionSession() as first, extraction.ExtractionSession() as second:
        first.extract(path, suffix='.html', sha256=sha256_file(path))
        child = first._resources.worker.child
        second.extract(path, suffix='.html', sha256=sha256_file(path))
        assert child.poll() == 0
        assert second._resources.worker.child.poll() is None


def test_failed_stop_keeps_the_worker_owned_for_cleanup_retry(tmp_path, monkeypatch):
    path = fixtures.html(tmp_path / 'guide.html')
    session = extraction.ExtractionSession()
    try:
        with monkeypatch.context() as fault:
            fixtures.answer_with(fault, 'hang')
            fault.setattr(extraction.limits, 'WORKER_SECONDS', .01)
            fault.setattr(extraction, 'stop_process_tree',
                          lambda child, failure: failure.add_note('injected cleanup refusal'))
            # A per-document limit whose decoder cannot stop ends the session.
            with pytest.raises(DocumentExtractionError, match='could not be stopped') as caught, session:
                session.extract(path, suffix='.html', sha256=sha256_file(path))
            child = session._resources.worker.child
            assert child is not None and child.poll() is None
            assert any('time limit' in note for note in caught.value.__notes__)
            assert any('cleanup failed' in note for note in caught.value.__notes__)
            assert session._cleanup.alive
    finally:
        session.close()
    assert child.poll() is not None


def test_failed_finalizer_keeps_leases_until_the_next_decoder_retries_stop(tmp_path, monkeypatch):
    path = fixtures.html(tmp_path / 'guide.html')
    released = []
    session = extraction.ExtractionSession(on_close=lambda: released.append(True))
    session.extract(path, suffix='.html', sha256=sha256_file(path))
    worker = session._resources.worker
    child = worker.child
    try:
        with monkeypatch.context() as fault:
            def refuse():
                raise DocumentExtractionError('injected stop refusal')
            fault.setattr(worker, 'close', refuse)
            with pytest.raises(DocumentExtractionError, match='stop refusal'), decoder_copy(session) as copy:
                copy.write_bytes(path.read_bytes())
                session._cleanup()
            assert copy.read_bytes() == path.read_bytes()
            assert not session._cleanup.alive
            del session
            assert not released
            with extraction.ExtractionSession() as blocked:
                with pytest.raises(DocumentExtractionError, match='stop refusal'):
                    blocked.extract(path, suffix='.html', sha256=sha256_file(path))
                assert blocked._resources.worker is None
        with extraction.ExtractionSession() as next_session:
            next_session.extract(path, suffix='.html', sha256=sha256_file(path))
            assert child.poll() is not None
            assert released == [True]
            assert not copy.parent.exists()
    finally:
        worker.close()


@pytest.mark.parametrize('failed_stop', [False, True])
def test_a_checked_copy_is_kept_until_its_decoder_finishes(tmp_path, monkeypatch, failed_stop):
    from daecore.config import load_config
    from daecore.retrieval.build.source_selection import live_sources
    from daecore.workspace.registry import WorkspaceEntry, load_registry
    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.workspace_registry import register_workspace

    root = tmp_path / 'workspace'
    root.mkdir()
    path = fixtures.pdf(root / 'guide.pdf')
    copies = []
    sessions = []
    extract = extraction.ExtractionSession.extract

    def observe(self, raw_path, **kwargs):
        copies.append(raw_path)
        sessions.append(self)
        assert raw_path != path and raw_path.read_bytes() == path.read_bytes()
        return extract(self, raw_path, **kwargs)

    def read():
        # A proof reads a file through the ingestion step's own capture, as a build does.
        register_workspace(WorkspaceEntry('ws-a', 'Workspace', str(root)))
        sync_authority_with_registry()
        proof = live_sources(load_config(repo_root=root), load_registry())
        return '\n'.join(text for _, _, _, _, text in proof.dependency_texts())

    monkeypatch.setattr(extraction.ExtractionSession, 'extract', observe)
    try:
        with monkeypatch.context() as fault:
            if failed_stop:
                fixtures.answer_with(fault, 'hang')
                fault.setattr(extraction.limits, 'WORKER_SECONDS', .01)
                fault.setattr(extraction, 'stop_process_tree',
                              lambda child, failure: failure.add_note('injected cleanup refusal'))
                with pytest.raises(DocumentExtractionError, match='could not be stopped') as caught:
                    read()
                assert any('time limit' in note for note in caught.value.__notes__)
                assert len(copies) == 1 and copies[0].is_file()
            else:
                assert fixtures.TEXT in read()
                assert len(copies) == 1 and not copies[0].exists()
    finally:
        for session in sessions:
            session.close()
    assert not copies[0].exists()


@pytest.mark.parametrize('shared', [False, True])
def test_cleanup_reclaims_a_checked_parser_input_after_its_process_is_killed(tmp_path, shared):
    import os
    import subprocess
    import sys

    from daecore.operation_files import collection
    from daecore.operation_files.work_area import WorkArea
    from tests._helpers.processes import kill_process_tree
    from tests._helpers.watching import wait_for

    home = tmp_path / 'home'
    area = WorkArea(home)
    guide = fixtures.pdf(tmp_path / 'guide.pdf')
    ready = tmp_path / 'reading'
    # Stop after the document's copy has been checked and before a decoder reads it.
    script = """
import sys
from pathlib import Path
from unittest.mock import patch
from daecore.document_extraction import decode, decoder_copy
from daecore.document_extraction.session import ExtractionSession
from daecore.source_capture import capture_source

guide, ready = map(Path, sys.argv[1:3])
session = ExtractionSession() if sys.argv[3] == 'True' else None
extract = ExtractionSession.extract
def reading(self, path, **kwargs):
    assert path.read_bytes() == guide.read_bytes()
    ready.touch()
    sys.stdin.buffer.read(1)
    return extract(self, path, **kwargs)
with patch.object(ExtractionSession, 'extract', reading), decoder_copy(session) as copy:
    with copy.open('xb') as target:
        capture = capture_source(guide, root=guide.parent, destination=target)
    decode(copy, suffix='.pdf', sha256=capture.sha256)
"""
    with subprocess.Popen([sys.executable, '-c', script, str(guide), str(ready), str(shared)],
                          env={**os.environ, 'DAECORE_HOME': str(home)}, stdin=subprocess.PIPE) as child:
        try:
            wait_for(lambda: ready.exists() or child.poll() is not None)
            assert ready.exists() and child.poll() is None
            [group] = area.root.glob('parser-input-*')
            copy = group / 'payload'
            if shared:
                [copy] = copy.iterdir()
            assert copy.read_bytes() == guide.read_bytes()
            assert {r.path: r.status for r in collection.collect_area(area)}[group] == 'deferred'
        finally:
            # The interpreter that holds the lease is the launcher's child and outlives it for a moment.
            kill_process_tree(child)

    assert copy.is_file()
    assert {r.path: r.status for r in collection.collect(home)}[group] == 'removed'
    assert not group.exists() and guide.is_file()


def test_sessions_keep_separate_leases_across_worker_recycling(tmp_path, monkeypatch, isolated_daecore_home):
    from daecore.operation_files import collection
    from daecore.operation_files.work_area import WorkArea
    from daecore.paths import home

    path = fixtures.html(tmp_path / 'guide.html')
    monkeypatch.setattr(extraction.limits, 'DOCUMENTS_PER_WORKER', 1)
    area = WorkArea(home())
    with extraction.ExtractionSession() as first, extraction.ExtractionSession() as second:
        with decoder_copy(first) as copy:
            copy.write_bytes(path.read_bytes())
            result = first.extract(copy, suffix='.html', sha256=sha256_file(path))
            assert result.document is not None and first._resources.worker.child is None
        assert not copy.exists()
        group = copy.parent.parent
        assert {r.path: r.status for r in collection.collect_area(area)}[group] == 'deferred'
        with decoder_copy(first) as later, decoder_copy(second) as other:
            assert copy.parent == later.parent != other.parent
            assert copy != later and not later.exists()
            later.write_bytes(path.read_bytes())
            assert first.extract(later, suffix='.html', sha256=sha256_file(path)) == result
        assert not later.exists() and not other.exists()
    assert not group.exists() and not other.parent.parent.exists()


def test_active_copy_survives_session_close_until_the_reader_exits(isolated_daecore_home):
    with extraction.ExtractionSession() as session:
        with decoder_copy(session) as copy:
            copy.write_bytes(b'active')
            session.close()
            assert copy.read_bytes() == b'active'
            with pytest.raises(DocumentExtractionError, match='closed'), decoder_copy(session):
                pytest.fail('a closed session admitted another capture')
        assert not copy.parent.parent.exists()


def test_a_failed_unlink_retires_the_group_and_cleanup_can_retry(monkeypatch, isolated_daecore_home):
    from pathlib import Path

    from daecore.operation_files import collection
    from daecore.paths import home

    unlink = Path.unlink
    with extraction.ExtractionSession() as session:
        with monkeypatch.context() as fault, decoder_copy(session) as copy:
            copy.write_bytes(b'locked')

            def locked(path, *args, **kwargs):
                if path.name == copy.name:
                    raise PermissionError('locked')
                return unlink(path, *args, **kwargs)

            fault.setattr(Path, 'unlink', locked)
        assert copy.read_bytes() == b'locked'
        with decoder_copy(session) as later:
            assert later.parent != copy.parent
            later.write_bytes(b'new')
            collection.collect(home())
            assert not copy.exists()
            assert later.read_bytes() == b'new'


def test_replaced_payload_cannot_supply_another_capture(tmp_path, isolated_daecore_home):
    from daecore.operation_files.results import WorkError

    with extraction.ExtractionSession() as session:
        with decoder_copy(session) as copy:
            copy.write_bytes(b'original')
        copy.parent.rename(tmp_path / 'removed')
        copy.parent.mkdir()
        with pytest.raises(WorkError, match='identity changed'), decoder_copy(session):
            pytest.fail('a replaced input directory was accepted')
        with decoder_copy(session) as later:
            assert later.parent != copy.parent


def test_a_paused_decoder_releases_its_capture_and_does_not_replay_a_reply(tmp_path, monkeypatch, isolated_daecore_home):
    from daecore.document_extraction import binding
    from daecore.file_read import ReadFailed

    path = fixtures.html(tmp_path / 'guide.html')
    with extraction.ExtractionSession() as session:
        with decoder_copy(session) as copy:
            copy.write_bytes(path.read_bytes())
            session.extract(copy, suffix='.html', sha256=sha256_file(path), reader_identity='test', validate=str)
        monkeypatch.setattr(binding, 'reading_paused', lambda: True)
        with pytest.raises(ReadFailed, match='decoder_level'), decoder_copy(session) as next_copy:
            next_copy.write_bytes(path.read_bytes())
            session.extract(next_copy, suffix='.html', sha256=sha256_file(path), reader_identity='test', validate=str)
        assert not next_copy.exists() and next_copy.parent == copy.parent


def test_failed_stop_blocks_new_copies_until_a_successful_retry(tmp_path, monkeypatch, isolated_daecore_home):
    path = fixtures.html(tmp_path / 'input.html')

    def refuse():
        raise DocumentExtractionError('stop refused')

    with extraction.ExtractionSession() as session:
        with monkeypatch.context() as fault:
            with pytest.raises(DocumentExtractionError, match='stop refused'), decoder_copy(session) as copy:
                copy.write_bytes(path.read_bytes())
                session.extract(copy, suffix='.html', sha256=sha256_file(path))
                fault.setattr(session._resources.worker, 'close', refuse)
                session.stop_worker()
            with pytest.raises(DocumentExtractionError, match='closed'), decoder_copy(session):
                pytest.fail('decoder accepted a copy while its previous stop was pending')
            assert copy.read_bytes() == path.read_bytes()
        session.stop_worker()
        assert not copy.exists()
        with decoder_copy(session) as later:
            assert later.parent == copy.parent and later != copy


def test_interrupted_copy_does_not_follow_a_replacement_link(tmp_path, isolated_daecore_home):
    outside = tmp_path / 'keep'
    outside.write_bytes(b'untouched')
    with extraction.ExtractionSession() as session:
        with pytest.raises(KeyboardInterrupt), decoder_copy(session) as copy:
            copy.hardlink_to(outside)
            raise KeyboardInterrupt
        assert not copy.exists() and outside.read_bytes() == b'untouched'
        with decoder_copy(session) as later:
            assert later.parent == copy.parent and later != copy
