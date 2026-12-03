"""Observe real decoder processes and the requests each workspace run sends them."""
from __future__ import annotations

from contextlib import closing
from dataclasses import replace

import pytest

from daecore import runtime_use
from daecore.document_extraction import frames
from daecore.retrieval import file_ingest
from daecore.retrieval.build.source_selection import LiveSources
from daecore.server.lifecycle import ServingContext
from tests._helpers.decoder_program import command as decoder_command
from tests.indexing.test_ledger_candidate import _Workspaces
from tests.indexing.test_sweep import _NOTE, _T0, _embed, _Workspace

pytestmark = pytest.mark.usefixtures('held_decoder', 'index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _page(label):
    return f'<html><body><p>Evidence from {label}.</p></body></html>'.encode()


@pytest.fixture
def decoders(monkeypatch):
    """Keep the Popen handle and actual outgoing requests, including requests to a replacement child."""
    children = {}
    requests = {}
    popen = runtime_use.runtime_popen
    send = frames.send
    command = decoder_command()

    def start(argv, **kwargs):
        child = popen(argv, **kwargs)
        if argv == command:
            children[child] = requests[child.stdin] = []
        return child

    def sending(stream, tag, number, body=b''):
        send(stream, tag, number, body)
        if stream in requests:
            requests[stream].append((tag, number, body))

    monkeypatch.setattr(runtime_use, 'runtime_popen', start)
    monkeypatch.setattr(frames, 'send', sending)
    return children


def test_real_build_rolls_after_32_and_an_isolated_watched_edit_starts_one(tmp_path, decoders):
    files = {f'{i:02}.html': _page(i) for i in range(33)}
    work = _Workspaces(tmp_path, {'ws-a': files})
    first, second = decoders
    expected = [(b'.html', i % 32 + 1, data) for i, data in enumerate(files.values())]
    assert decoders[first] == expected[:32]
    assert decoders[second] == expected[32:]
    assert first.poll() == second.poll() == 0

    edited = _page('a watched edit')
    work.write('ws-a', '00.html', edited)
    config = work.workspace('ws-a').config
    with ServingContext(config) as serving:
        assert serving.file_turns.observe(config, 'docs/00.html', embed=_embed) == 'indexed'
        first, second, edit = decoders
        assert decoders[edit] == [(b'.html', 1, edited)]
        assert edit.poll() == 0


def test_interleaved_read_only_proofs_and_early_close(tmp_path, decoders):
    work = _Workspaces(tmp_path, {'ws-a': {'seed.md': _NOTE}, 'ws-b': {'seed.md': _NOTE}})
    for workspace in ('ws-a', 'ws-b'):
        for i in range(3):
            label = 'shared bytes' if i == 0 or workspace == 'ws-a' else f'{workspace}-{i}'
            work.write(workspace, f'{i}.html', _page(label))
    a, b = (LiveSources((work.workspace(ws),)).dependency_texts() for ws in ('ws-a', 'ws-b'))
    with closing(a), closing(b):
        assert 'shared bytes' in next(a)[-1]
        assert 'shared bytes' in next(b)[-1]
        assert 'ws-b-1' in next(b)[-1]
        assert 'shared bytes' in next(a)[-1]
    # Switching releases both the old child and its cached reply, even when the next file has identical bytes.
    assert [[body for _tag, _n, body in requests] for requests in decoders.values()] == [
        [_page('shared bytes')], [_page('shared bytes'), _page('ws-b-1')], [_page('shared bytes')]]
    assert all(child.poll() == 0 for child in decoders)


@pytest.mark.parametrize('route', ['candidate', 'served'])
def test_a_later_pass_renews_git_dates_and_keeps_the_decoder(tmp_path, decoders, route):
    from daecore.ignore_policy import WorkspaceIgnore
    from daecore.retrieval import sweep
    from daecore.storage.index import file_ledger
    from tests._helpers.git import run_git
    from tests.indexing.test_sweep import _candidate

    work = _Workspace(tmp_path, {'docs/seed.md': _NOTE}, git=True)
    key = 'docs/revision.html'
    first_date, second_date = '2026-10-01T00:00:00Z', '2026-10-02T00:00:00Z'
    dates = []

    def commit_revision(label, date):
        work.write(key, _page(label))
        run_git(work.root, 'add', '--', key)
        run_git(work.root, 'commit', '-qm', label, date=date)

    def after_pass(conn):
        row, = conn.execute('SELECT recorded_at, time_basis FROM documents WHERE source_path = ?', (key,))
        dates.append(tuple(row))
        if len(dates) == 1:
            commit_revision('second revision', second_date)

    commit_revision('first', first_date)
    if route == 'candidate':
        def survey():
            if decoders:
                after_pass(conn)
            return work.survey()

        policy = work.policy()
        with _candidate(work) as (_, conn):
            sweep.settle_candidate(
                work.config, conn, 'ws-a', work.root, survey_for=survey, sources=work.sources(),
                policy_sha256=policy.policy_hash, ignore_rules_for=lambda: WorkspaceIgnore(work.root, policy.ignore_patterns),
                embed=_embed, now=_T0)
    else:
        assert key in work.sweep(_T0).due

        def again(_key, _action):
            with work.connect() as conn:
                after_pass(conn)
                if len(dates) == 1:
                    file_ledger.mark(conn, 'ws-a', {key: 'read'}, _T0.isoformat())
                    conn.commit()

        with ServingContext(work.config) as serving:
            assert serving.file_turns.drain_ready(work.config, embed=_embed, now=_T0, on_turn=again).end == 'empty'
    assert dates == [(first_date, 'last_committed'), (second_date, 'last_committed')]
    [child] = decoders
    assert decoders[child] == [(b'.html', 1, _page('first')), (b'.html', 2, _page('second revision'))]
    assert child.poll() == 0


@pytest.mark.parametrize('failure', [RuntimeError, KeyboardInterrupt], ids=['failure', 'cancellation'])
def test_served_drain_reaps_worker_when_interrupted_after_a_turn(tmp_path, decoders, failure):
    work = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    keys = [f'docs/{i}.html' for i in range(2)]
    for key in keys:
        work.write(key, _page(key))
    assert set(work.sweep(_T0).due) == set(keys)

    def stop(key, action):
        assert (key, action) == (keys[0], 'indexed')
        [active] = decoders
        assert active.poll() is None
        raise failure('interrupt the drain')

    with ServingContext(work.config) as serving:
        # Keep the traceback's FileRun alive so its finalizer cannot stand in for an explicit stop.
        with pytest.raises(failure, match='interrupt the drain') as caught:
            serving.file_turns.drain_ready(work.config, embed=_embed, now=_T0, on_turn=stop)
        assert caught.value.__traceback__ is not None
        [stopped] = decoders
        assert stopped.poll() == 0
        assert serving.file_turns.drain_ready(work.config, embed=_embed, now=_T0).counts == {'indexed': 1}
        _, replacement = decoders
        assert decoders[replacement] == [(b'.html', 1, _page(keys[1]))]
        assert replacement.poll() == 0


def test_one_verified_reply_per_run_keyed_by_bytes_format_and_reader(tmp_path, decoders, monkeypatch):
    from daecore.document_extraction import providers
    from daecore.documents import native

    work = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    corpus = file_ingest.CorpusPass.without_history(at=_T0.timestamp())
    source = work.sources()['docs']
    original, changed = _page('identical bytes'), _page('new bytes')
    titles = []
    read_native = native.read_native

    def checked(*args, **kwargs):
        result = read_native(*args, **kwargs)
        titles.append(result.title)
        return result

    monkeypatch.setattr(native, 'read_native', checked)
    # Hold the reader's identity equal across formats to exercise the separate format check.
    identity = providers.decoder_identity('html')
    monkeypatch.setattr(providers, 'decoder_identity', lambda _format: identity)
    with file_ingest.FileRun('ws-b') as wrong_run:
        path = work.write('docs/first.html', original)
        with pytest.raises(ValueError, match='different workspace'):
            file_ingest.read_document(work.config, source, path, corpus=corpus, run=wrong_run)
        assert not decoders
    with file_ingest.FileRun('ws-a') as run:
        def read(name, data, owner=source):
            path = work.write('docs/' + name, data)
            return file_ingest.read_document(work.config, owner, path, corpus=corpus, run=run)

        first = read('first.html', original)
        second = read('second.htm', original)
        [child] = decoders
        assert first.id != second.id
        assert titles == ['first', 'second']
        assert decoders[child] == [(b'.html', 1, original)]
        other = replace(source, parser_options={'title_from_filename': False})
        assert read('third.html', original, other).id != first.id
        read('fourth.html', changed, other)
        read('fifth.html', original, other)
        assert decoders[child] == [(b'.html', 1, original), (b'.html', 2, original),
                                   (b'.html', 3, changed), (b'.html', 4, original)]
        # Equal bytes under another format must actually reach that reader.
        assert read('wrong.pdf', original, other) is None
        assert (b'.pdf', 5, original) in decoders[child]
    assert all(child.poll() is not None for child in decoders)


@pytest.mark.parametrize('still_blocked', [False, True])
def test_an_owed_stop_is_retried_before_the_batch_moves_to_another_file(tmp_path, monkeypatch, still_blocked):
    from daecore.document_extraction import DocumentExtractionError, session
    from tests._helpers import extracted_documents
    from tests.indexing.test_file_ingest import _ingest, _workspaces

    root = _workspaces(tmp_path, **{'ws-a': {'seed.md': _NOTE}})['ws-a']
    for name in ('first', 'next'):
        (root / 'docs' / f'{name}.html').write_bytes(_page(name))
    stop = session.stop_process_tree
    attempts = []

    def stopping(child, failure):
        attempts.append(child)
        if len(attempts) == 1 or still_blocked:
            failure.add_note('injected stop refusal')
        else:
            stop(child, failure)

    with file_ingest.FileRun('ws-a') as run:
        with monkeypatch.context() as fault:
            extracted_documents.answer_with(fault, 'hang')
            fault.setattr(session.limits, 'WORKER_SECONDS', .1)
            fault.setattr(session, 'stop_process_tree', stopping)
            if still_blocked:
                with pytest.raises(DocumentExtractionError, match='could not be stopped'):
                    _ingest(root, 'first.html', run=run)
            else:
                assert _ingest(root, 'first.html', run=run).action == 'attempt'
            child, retry = attempts
            assert child is retry
            assert (child.poll() is None) == still_blocked
        if not still_blocked:
            assert _ingest(root, 'next.html', run=run).action == 'indexed'
    assert child.poll() is not None
