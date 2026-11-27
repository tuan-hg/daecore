from __future__ import annotations

import json

import pytest

from daecore.document_extraction import DocumentExtractionError, extract_document
from daecore.document_extraction import session as extraction
from daecore.file_hash import sha256_file
from daecore.input_budget import MemoryLimitExceeded, TimeLimitExceeded
from daecore.parsers import source_text_overrides
from daecore.parsers.auto import parse_auto_outcome
from tests._helpers import extracted_documents as fixtures


def test_session_reuses_decoder_and_results_without_merging_source_identity(tmp_path):
    first = fixtures.html(tmp_path / 'first.html')
    second = tmp_path / 'second.html'
    second.write_bytes(first.read_bytes())
    third = fixtures.pdf(tmp_path / 'third.pdf')
    with extraction.ExtractionSession() as session:
        expected = extract_document(first, suffix='.html', sha256=sha256_file(first))
        assert session.extract(first, suffix='.html', sha256=sha256_file(first)) == expected
        child = session._resources.worker.child
        with source_text_overrides(None, extraction_session=session):
            one = parse_auto_outcome(first, 'docs', {}, tmp_path)
            two = parse_auto_outcome(second, 'docs', {}, tmp_path)
            assert one.input_text == two.input_text
            assert one.chunks[0]['source_path'] != two.chunks[0]['source_path']
            assert session._resources.worker.completed == 1
            result = parse_auto_outcome(third, 'docs', {}, tmp_path)
            assert result.disposition == 'parsed'
            assert session._resources.worker.child is child
            assert session._resources.worker.completed == 2
        assert child.poll() == 0
        root = session._root
    assert not root.exists()


@pytest.mark.parametrize('changed', ['input', 'result'])
def test_session_rejects_modified_bytes_even_with_the_same_claimed_identity(tmp_path, changed):
    path = fixtures.html(tmp_path / 'guide.html')
    digest = sha256_file(path)
    with extraction.ExtractionSession() as session:
        session.extract(path, suffix='.html', sha256=digest)
        if changed == 'input':
            path.write_text('<html><body>Changed</body></html>', encoding='utf-8')
        else:
            output, _ = session._results[('.html', digest)]
            data = json.loads(output.read_text(encoding='utf-8'))
            data['text'] = 'Changed'
            output.write_text(json.dumps(data), encoding='utf-8')
        with pytest.raises(DocumentExtractionError, match='changed'):
            session.extract(path, suffix='.html', sha256=digest)


def test_session_recycles_decoders_and_deadline_applies_to_each_new_document(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction, '_DOCUMENTS_PER_WORKER', 2)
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


_LIMIT_AFTER = '''
import json, sys
from daecore.document_extraction import worker
request, limit_from, served = sys.argv[1], int(sys.argv[2]), 0
while sys.stdin.buffer.read(1) == b'.':
    path, suffix, digest, output = json.loads(open(request, 'rb').read())
    if served >= limit_from:
        with open(output, 'x', encoding='utf-8') as result:
            json.dump({'input_sha256': digest, 'text': '',
                       'extraction': {}, 'disposition': 'limit', 'cause': 'memory',
                       'reason': 'document extraction memory limit exceeded'}, result)
    else:
        worker.extract(path, suffix, digest, output)
    served += 1
    sys.stdout.buffer.write(b'.')
    sys.stdout.buffer.flush()
'''


def test_only_a_fresh_decoder_reports_a_memory_limit(tmp_path, monkeypatch):
    from daecore.subprocesses import python_command

    first, second = (fixtures.html(tmp_path / f'guide-{index}.html') for index in range(2))
    second.write_bytes(second.read_bytes() + b'<!-- second -->')
    # Each fake decoder reports a memory limit after serving one document.
    monkeypatch.setattr(extraction, 'python_module_command',
                        lambda _module, request: [*python_command(_LIMIT_AFTER), request, '1'])
    with extraction.ExtractionSession() as session:
        session.extract(first, suffix='.html', sha256=sha256_file(first))
        reused = session._resources.worker.child
        result = session.extract(second, suffix='.html', sha256=sha256_file(second))
        assert result.disposition == 'parsed'
        assert reused.poll() is not None
        assert session._resources.worker.child.pid != reused.pid
    monkeypatch.setattr(extraction, 'python_module_command',
                        lambda _module, request: [*python_command(_LIMIT_AFTER), request, '0'])
    with extraction.ExtractionSession() as session, pytest.raises(MemoryLimitExceeded, match='memory limit'):
        session.extract(first, suffix='.html', sha256=sha256_file(first))


@pytest.mark.parametrize('when', ['before decoding', 'after decoding'])
def test_the_decoder_result_volume_must_keep_its_disk_reserve(tmp_path, monkeypatch, when):
    from daecore import disk_capacity
    from daecore.input_budget import InputBudgetExceeded

    path = fixtures.html(tmp_path / 'guide.html')
    read_result = extraction.read_result

    def read_with_full_volume(*args, **kwargs):
        result = read_result(*args, **kwargs)
        monkeypatch.setattr(disk_capacity, 'free_bytes', lambda directory: 0)
        return result

    if when == 'before decoding':
        monkeypatch.setattr(disk_capacity, 'free_bytes', lambda directory: 0)
    else:
        monkeypatch.setattr(extraction, 'read_result', read_with_full_volume)
    with extraction.ExtractionSession() as session, pytest.raises(InputBudgetExceeded, match='disk'):
        session.extract(path, suffix='.html', sha256=sha256_file(path))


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


_OVER_LIMIT_BY_NAME = '''
import json, sys, time
from daecore.document_extraction import worker
request, mode = sys.argv[1], sys.argv[2]
while sys.stdin.buffer.read(1) == b'.':
    path, suffix, digest, output = json.loads(open(request, 'rb').read())
    if 'over-limit' not in path:
        worker.extract(path, suffix, digest, output)
    elif mode == 'hang':
        time.sleep(120)
    else:
        with open(output, 'x', encoding='utf-8') as result:
            json.dump({'input_sha256': digest, 'text': '',
                       'extraction': {}, 'disposition': 'limit',
                       'reason': 'PDF page limit exceeded (2,000 pages)'}, result)
    sys.stdout.buffer.write(b'.')
    sys.stdout.buffer.flush()
'''


@pytest.mark.parametrize('mode', ['limit', 'hang'])
def test_a_document_over_its_own_limit_leaves_the_session_usable(tmp_path, monkeypatch, mode):
    from daecore.input_budget import DocumentLimitExceeded
    from daecore.subprocesses import python_command

    over, after = fixtures.html(tmp_path / 'over-limit.html'), fixtures.html(tmp_path / 'after.html')
    after.write_bytes(after.read_bytes() + b'<!-- after -->')
    monkeypatch.setattr(extraction, 'python_module_command',
                        lambda _module, request: [*python_command(_OVER_LIMIT_BY_NAME), request, mode])
    monkeypatch.setattr(extraction.limits, 'WORKER_SECONDS', 10.0)
    with extraction.ExtractionSession() as session:
        with pytest.raises(DocumentLimitExceeded) as raised:
            session.extract(over, suffix='.html', sha256=sha256_file(over))
        assert raised.value.reason == ('document extraction time limit exceeded (10 seconds)' if mode == 'hang'
                                       else 'PDF page limit exceeded (2,000 pages)')
        # Only that document's decoder stops; the next document starts a fresh one.
        assert session._resources.worker.child is None
        assert session.extract(after, suffix='.html', sha256=sha256_file(after)).disposition == 'parsed'


@pytest.mark.parametrize(('mode', 'failure'), [
    ('hang', 'TimeLimitExceeded'), ('memory', 'MemoryLimitExceeded'), ('crash', 'DecoderCrashed'),
    ('reply', 'DecoderReplyRefused'), ('unavailable', 'DecoderStartFailed'), ('start', 'DecoderStartFailed'),
])
def test_each_decoder_failure_keeps_its_cause(tmp_path, monkeypatch, mode, failure):
    from daecore import input_budget
    from daecore.document_extraction import result

    path = fixtures.html(tmp_path / 'guide.html')
    if mode == 'start':
        monkeypatch.setattr(extraction, 'python_module_command', lambda *_args: [str(tmp_path / 'no-decoder.exe')])
    else:
        fixtures.answer_with(monkeypatch, mode)
    monkeypatch.setattr(extraction.limits, 'WORKER_SECONDS', 2.0)
    expected = getattr(input_budget, failure, None) or getattr(result, failure)
    with extraction.ExtractionSession() as session, pytest.raises(expected) as raised:
        session.extract(path, suffix='.html', sha256=sha256_file(path))
    # Typed for the classifier, while today's routes still catch the limit or the decoder failure they knew.
    assert type(raised.value) is expected
    assert raised.value.cause == {
        'hang': 'time_limit', 'memory': 'memory_limit', 'crash': 'decoder_crash', 'reply': 'decoder_reply',
        'unavailable': 'decoder_start', 'start': 'decoder_start'}[mode]


_DAMAGED_AFTER = '''
import json, sys
from daecore.document_extraction import worker
request, damaged_from, served = sys.argv[1], int(sys.argv[2]), 0
while sys.stdin.buffer.read(1) == b'.':
    path, suffix, digest, output = json.loads(open(request, 'rb').read())
    if served >= damaged_from:
        with open(output, 'x', encoding='utf-8') as result:
            json.dump({'input_sha256': digest, 'text': '', 'extraction': {}, 'disposition': 'malformed',
                       'reason': 'malformed_document'}, result)
    else:
        worker.extract(path, suffix, digest, output)
    served += 1
    sys.stdout.buffer.write(b'.')
    sys.stdout.buffer.flush()
'''


def test_only_a_fresh_decoder_reports_a_damaged_file(tmp_path, monkeypatch):
    from daecore.subprocesses import python_command

    first, second = (fixtures.html(tmp_path / f'guide-{index}.html') for index in range(2))
    second.write_bytes(second.read_bytes() + b'<!-- second -->')
    # Each stand-in decoder calls every document after its first one damaged.
    monkeypatch.setattr(extraction, 'python_module_command',
                        lambda _module, request: [*python_command(_DAMAGED_AFTER), request, '1'])
    with extraction.ExtractionSession() as session:
        session.extract(first, suffix='.html', sha256=sha256_file(first))
        reused = session._resources.worker.child
        assert session.extract(second, suffix='.html', sha256=sha256_file(second)).disposition == 'parsed'
        assert session._resources.worker.child.pid != reused.pid
    monkeypatch.setattr(extraction, 'python_module_command',
                        lambda _module, request: [*python_command(_DAMAGED_AFTER), request, '0'])
    with extraction.ExtractionSession() as session:
        assert session.extract(first, suffix='.html', sha256=sha256_file(first)).disposition == 'malformed'


def test_bytes_that_change_while_decoded_say_so(tmp_path):
    path = fixtures.html(tmp_path / 'guide.html')
    with extraction.ExtractionSession() as session:
        # The decoder reads bytes other than the ones the parent fingerprinted.
        changed = session.extract(path, suffix='.html', sha256='0' * 64)
    assert (changed.disposition, changed.reason, changed.cause) == ('malformed', 'source_changed', 'input_changed')


def test_parse_cleanup_failure_is_not_hidden_by_a_handled_exception(monkeypatch):
    session = extraction.ExtractionSession()
    monkeypatch.setattr(session, 'stop_worker', lambda: (_ for _ in ()).throw(
        DocumentExtractionError('injected stop refusal')))
    try:
        try:
            raise RuntimeError('an unrelated failure the caller is handling')
        except RuntimeError:
            with pytest.raises(DocumentExtractionError, match='stop refusal'):
                with source_text_overrides(None, extraction_session=session):
                    pass
    finally:
        session.close()


def test_distinct_sessions_never_keep_two_decoder_heaps_alive(tmp_path):
    path = fixtures.html(tmp_path / 'guide.html')
    with extraction.ExtractionSession() as first, extraction.ExtractionSession() as second:
        first.extract(path, suffix='.html', sha256=sha256_file(path))
        child = first._resources.worker.child
        second.extract(path, suffix='.html', sha256=sha256_file(path))
        assert child.poll() == 0
        assert second._resources.worker.child.poll() is None


def test_failed_stop_keeps_the_worker_owned_for_cleanup_retry(tmp_path, monkeypatch):
    from daecore.subprocesses import python_command

    path = fixtures.html(tmp_path / 'guide.html')
    session = extraction.ExtractionSession()
    try:
        with monkeypatch.context() as fault:
            fault.setattr(extraction, 'python_module_command', lambda *_: python_command(
                'import sys,time; sys.stdin.buffer.read(1); time.sleep(60)'))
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
            assert session._root.is_dir()
            assert session._cleanup.alive
    finally:
        session.close()
    assert child.poll() is not None
    assert not session._root.exists()


def test_failed_finalizer_keeps_leases_until_the_next_decoder_retries_stop(tmp_path, monkeypatch):
    path = fixtures.html(tmp_path / 'guide.html')
    session = extraction.ExtractionSession()
    session.extract(path, suffix='.html', sha256=sha256_file(path))
    root = session._root
    worker = session._resources.worker
    child = worker.child
    try:
        with monkeypatch.context() as fault:
            def refuse():
                raise DocumentExtractionError('injected stop refusal')
            fault.setattr(worker, 'close', refuse)
            with pytest.raises(DocumentExtractionError, match='stop refusal'):
                session._cleanup()
            assert not session._cleanup.alive
            del session
            assert root.is_dir()
            with extraction.ExtractionSession() as blocked:
                with pytest.raises(DocumentExtractionError, match='stop refusal'):
                    blocked.extract(path, suffix='.html', sha256=sha256_file(path))
                assert blocked._resources.worker is None
        with extraction.ExtractionSession() as next_session:
            next_session.extract(path, suffix='.html', sha256=sha256_file(path))
            assert child.poll() is not None
            assert not root.exists()
    finally:
        worker.close()


@pytest.mark.parametrize('entry', ['parser', 'live document'])
@pytest.mark.parametrize('failed_stop', [False, True])
def test_a_checked_copy_is_kept_until_its_decoder_finishes(tmp_path, monkeypatch, entry, failed_stop):
    from daecore.config import load_config
    from daecore.retrieval.build.source_selection import live_sources
    from daecore.subprocesses import python_command
    from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
    from tests._authority_fixtures import sync_authority_with_registry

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
        if entry == 'parser':
            return parse_auto_outcome(path, 'docs', {}, root).input_text
        register_workspace(WorkspaceEntry('ws-a', 'Workspace', str(root)))
        sync_authority_with_registry()
        proof = live_sources(load_config(repo_root=root), load_registry())
        return '\n'.join(text for _, _, _, _, text in proof.dependency_texts())

    monkeypatch.setattr(extraction.ExtractionSession, 'extract', observe)
    try:
        with monkeypatch.context() as fault:
            if failed_stop:
                fault.setattr(extraction, 'python_module_command', lambda *_: python_command(
                    'import sys,time; sys.stdin.buffer.read(1); time.sleep(60)'))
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


def test_cleanup_reclaims_a_checked_parser_input_after_its_process_is_killed(tmp_path):
    import os
    import subprocess
    import sys

    from daecore.operation_files import WorkArea
    from tests._helpers.watching import wait_for

    home = tmp_path / 'home'
    area = WorkArea(home)
    guide = fixtures.pdf(tmp_path / 'guide.pdf')
    ready = tmp_path / 'reading'
    # Stop inside the native parser, after its input has been checked and before it starts a decoder.
    script = """
import sys
from pathlib import Path
from unittest.mock import patch
from daecore.document_extraction.session import ExtractionSession
from daecore.parsers.auto import parse_auto_outcome

guide, ready = map(Path, sys.argv[1:])
extract = ExtractionSession.extract
def reading(self, path, **kwargs):
    assert path.read_bytes() == guide.read_bytes()
    ready.touch()
    sys.stdin.buffer.read(1)
    return extract(self, path, **kwargs)
with patch.object(ExtractionSession, 'extract', reading):
    parse_auto_outcome(guide, 'docs', {}, guide.parent)
"""
    with subprocess.Popen([sys.executable, '-c', script, str(guide), str(ready)],
                          env={**os.environ, 'DAECORE_HOME': str(home)}, stdin=subprocess.PIPE) as child:
        try:
            wait_for(lambda: ready.exists() or child.poll() is not None)
            assert ready.exists() and child.poll() is None
            [group] = area.root.glob('parser-input-*')
            assert (group / 'payload').read_bytes() == guide.read_bytes()
            assert {r.path: r.status for r in area.collect()}[group] == 'deferred'
        finally:
            child.kill()
            child.wait(timeout=10)

    assert (group / 'payload').is_file()
    assert {r.path: r.status for r in WorkArea(home).collect()}[group] == 'removed'
    assert not group.exists() and guide.is_file()
