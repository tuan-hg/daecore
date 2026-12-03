"""Observe controlled failures, persistence, recovery, and the file/proof routes that wait for a reader."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from daecore.document_extraction import level
from daecore.document_extraction.session import decoder_command
from daecore.runtime_enrollment import enroll_runtime
from tests.indexing.test_sweep import _NOTE, _T0, _Workspace

pytestmark = pytest.mark.usefixtures('isolated_daecore_home')


def runtime(home, suffix):
    from daecore.security.key_material import home_identity

    home_identity(home=home, create=True)
    path = home / 'runtime' / ('daecore-' + suffix)
    path.mkdir(parents=True)
    enroll_runtime(path)
    return level.RuntimeLevel(home, path), path


class Program:
    """The store and the transport are real. These observations select the host conditions for each ledger case."""

    def __init__(self, store):
        self.enrollment = store.key[1]
        self.evidence = dict.fromkeys(level.protections(sys.platform), 'denied')
        self.checks = 0
        self.starts = 0

    def measure(self, outside):
        self.checks += 1
        return self.evidence

    def __call__(self):
        self.starts += 1
        return subprocess.Popen(decoder_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL)


def test_inconclusive_checks_neither_erase_nor_confirm_a_failure(tmp_path):
    from daecore.held_lock import acquire_held_lock

    store, path = runtime(tmp_path / 'installation', 'a')
    program = Program(store)
    good = program.evidence.copy()
    assert store.check(program.measure).state == 'held'
    with acquire_held_lock(store.path.with_suffix('.lock'), purpose='decoder-level'):
        assert store.check(lambda _: pytest.fail('busy probe'), force=True).state == 'held'
    program.evidence = {}
    assert store.check(program.measure, force=True).state == 'held'
    program.evidence = {**good, 'read': 'allowed'}
    assert store.check(program.measure, force=True).state == 'moment'
    # A failure stays through a check that proves nothing, and the next failure of that protection confirms it.
    assert store.check(lambda _: {}).state == 'moment'
    assert store.check(program.measure).allowed == ('read',)
    # Below ends only when every protection is shown denied in one check.
    assert store.check(lambda _: {**good, 'network': 'unconfirmed'}).state == 'below'
    assert store.check(lambda _: good).state == 'held'
    # A failure ends when that protection is shown denied, even beside an inconclusive one.
    assert store.check(program.measure, force=True).state == 'moment'
    assert store.check(lambda _: {**good, 'network': 'unconfirmed'}).state == 'held'
    program.evidence = {**good, 'write': 'unsupported'}
    assert store.check(program.measure, force=True).state == 'moment'
    other, _ = runtime(store.home, 'b')
    assert other.observed().state == 'moment'
    reopened = level.RuntimeLevel(store.home, path)
    assert reopened.check(program.measure).unsupported == ('write',)
    assert store.check(lambda _: {}).state == 'below'
    assert store.check(lambda _: good).state == 'held'
    assert reopened.observed().state == 'held'


def test_cli_checks_once_and_a_session_sees_other_threads_and_process_publications(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.document_extraction.session import ExtractionSession
    from daecore.file_hash import sha256_file
    from daecore.file_read import ReadFailed

    store, path = runtime(tmp_path / 'installation', 'a')
    program = Program(store)
    other, _ = runtime(store.home, 'b')
    with pytest.raises(ValueError, match='enrollment'), other.activate(program, daemon=True):
        pass
    document = tmp_path / 'test.html'
    document.write_bytes(b'<p>Verified content</p>')
    def read(session):
        return session.extract(document, suffix='.html', sha256=sha256_file(document)).disposition
    with store.activate(program, daemon=False), ExtractionSession() as decoder, ThreadPoolExecutor(1) as threads:
        assert threads.submit(read, decoder).result() == 'parsed'
        assert program.starts == program.checks == 1
        facts = level.decoder_identity('html')
        assert facts['level'] == {'win32': 'windows-appcontainer-job', 'linux': 'linux-seccomp',
                                  'darwin': 'macos-sandbox'}[sys.platform]
        assert facts['policy_revision'] == 1
        peer = level.RuntimeLevel(store.home, path)
        missing = {**program.evidence, 'network': 'allowed'}
        assert peer.check(lambda _: missing, force=True).state == 'moment'
        assert peer.check(lambda _: missing).state == 'below'
        with pytest.raises(ReadFailed, match='decoder_level'):
            threads.submit(read, decoder).result()
        assert level.decoder_identity('html') == facts
        level.check_daemon_sweep()  # A CLI's sweeps and builds do not remeasure.
        assert program.checks == 1
    with store.activate(program, daemon=False):
        assert store.observed().state == 'held' and program.checks == 2
    with store.activate(program, daemon=False):
        assert program.checks == 2


@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
def test_daemon_checks_first_survey_then_only_due_unheld_sweeps(tmp_path):
    from daecore.server.lifecycle import ServingContext
    from tests.indexing.test_file_ingest import _served, _workspaces

    roots = _workspaces(tmp_path, **{scope: {'seed.md': _NOTE} for scope in ('ws-a', 'ws-b')})
    config = _served(roots['ws-a'])
    complete = dict.fromkeys(roots, 'complete')
    store, _ = runtime(tmp_path / 'installation', 'a')
    program = Program(store)
    store.check(program.measure)  # Existing held installation.
    with store.activate(program, daemon=True), ServingContext(config) as serving:
        assert program.checks == 1  # Binding never blocks readiness.
        watchers = serving.watchers
        program.evidence['read'] = 'allowed'
        assert watchers.reconcile_documents('startup') == complete
        assert program.checks == 2 and store.observed().state == 'moment'
        assert watchers.reconcile_documents('timer') == complete
        assert program.checks == 2  # No survey on this idle tick.
        assert serving.file_turns.request(config, 'lost notification') == 'owed'
        assert watchers.reconcile_documents('timer') == complete
        assert program.checks == 3 and store.observed().state == 'below'
        program.evidence['read'] = 'denied'
        assert watchers.reconcile_documents('startup') == complete
        assert watchers.reconcile_documents('startup') == complete
        assert program.checks == 4 and store.observed().state == 'held'


@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
def test_earlier_passages_wait_and_recover_with_both_proofs(tmp_path):
    from daecore.ignore_policy import WorkspaceIgnore
    from daecore.retrieval import sweep
    from daecore.retrieval.build.ledger_candidate import ProofIncomplete, sealed_document_texts
    from daecore.retrieval.build.source_selection import LiveSources
    from daecore.server.lifecycle import ServingContext
    from tests.indexing.test_sweep import _embed

    work = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    store, _ = runtime(tmp_path / 'installation', 'a')
    program = Program(store)
    first, second = 'docs/old.html', 'docs/new.html'
    work.write(first, b'<p>Previously verified passages</p>')
    with store.activate(program, daemon=False):
        assert work.settle(_T0)[first] == 'indexed'
    old = work.row(first)
    assert json.loads(old.verdict_reader)['decoder']['policy_revision'] == level.POLICY_REVISION
    now = _T0 + timedelta(days=1)
    work.write(first, b'<p>A different document</p>')
    work.write(second, b'<p>A newly arrived document</p>')
    with store.activate(program, daemon=True):
        missing = {**program.evidence, 'network': 'allowed'}
        store.check(lambda _: missing, force=True)
        assert store.check(lambda _: missing).state == 'below'
        assert {first, second} <= work.sweep(now).due.keys()
        with ServingContext(work.config) as serving:
            assert serving.file_turns.drain_ready(work.config, embed=_embed, now=now).end == 'waiting'
        assert work.settle(now) == {}
        kept, new = work.row(first), work.row(second)
        assert kept.passage_count == old.passage_count and kept.stored_fingerprint == old.stored_fingerprint
        assert kept.verdict == 'indexed' and new.verdict is None
        assert program.starts == 1
        for row in (kept, new):
            assert row.pending == 'read' and row.attempt_count is None and row.attempt_cause is None
        policy = work.policy()
        with work.connect() as conn:
            sweep.settle_candidate(work.config, conn, 'ws-a', work.root, survey_for=work.survey, sources=work.sources(),
                                   policy_sha256=policy.policy_hash,
                                   ignore_rules_for=lambda: WorkspaceIgnore(work.root, policy.ignore_patterns),
                                   embed=_embed, now=now + timedelta(minutes=1))
        assert (work.row(first), work.row(second)) == (kept, new)
        with work.connect() as conn, pytest.raises(ProofIncomplete, match='no current read'):
            list(sealed_document_texts(conn))
        from daecore.retrieval.build.ledger_candidate import CandidateWorkspace
        from daecore.workspace.registry import load_registry

        workspace = CandidateWorkspace.from_policy(work.config, load_registry().get('ws-a'), work.policy())
        with pytest.raises(ProofIncomplete, match='no current decoder read'):
            list(LiveSources((workspace,)).dependency_texts())
    with store.activate(program, daemon=False):
        assert work.settle(now + timedelta(days=1)) == {second: 'indexed', first: 'indexed'}
        assert work.row(first).stored_fingerprint != old.stored_fingerprint
        assert work.row(second).verdict_reader == old.verdict_reader
        with work.connect() as conn:
            assert list(sealed_document_texts(conn))


@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
def test_watched_native_changes_decided_without_decoding_while_below(tmp_path, monkeypatch):
    from daecore.retrieval import file_ingest
    from daecore.server.lifecycle import ServingContext
    from tests.indexing.test_sweep import _embed

    work = _Workspace(tmp_path, {'docs/witness.md': _NOTE})
    store, _ = runtime(tmp_path / 'installation', 'a')
    program = Program(store)
    keys = ['docs/' + kind + '.html' for kind in ('delete', 'cloud', 'reuse', 'folder', 'oversized')]
    with store.activate(program, daemon=False):
        for key in keys:
            work.write(key, b'<p>Kept contents</p>')
        work.settle(_T0)
        assert all(work.row(key).passage_count for key in keys)
        prior_starts = program.starts
        leaked = {**program.evidence, 'network': 'allowed'}
        store.check(lambda _: leaked, force=True)
        store.check(lambda _: leaked)
        deleted, cloud, same, folder, oversized = keys
        with ServingContext(work.config) as serving:
            turns = serving.file_turns
            (work.root / deleted).unlink()
            assert turns.observe(work.config, deleted, embed=_embed) == 'withdrawn'
            assert work.row(deleted) is None
            (work.root / folder).unlink()
            (work.root / folder).mkdir()
            assert turns.observe(work.config, folder, embed=_embed) == 'withdrawn'
            assert work.row(folder) is None
            assert turns.observe(work.config, same, embed=_embed) == 'reused'
            monkeypatch.setattr('daecore.input_budget.HTML_INPUT_BYTES', 16)
            work.write(oversized, b'x' * 17)
            assert turns.observe(work.config, oversized, embed=_embed) == 'left_out'
            assert work.row(oversized).reason == 'file_limit'
            monkeypatch.setattr(file_ingest, 'content_locality', lambda info: 'nonlocal')
            assert turns.observe(work.config, cloud, embed=_embed) == 'left_out'
            assert work.row(cloud).reason == 'not_local'
        assert program.starts == prior_starts


@pytest.mark.parametrize('code', ['SIGSYS', 'SIGKILL', 'SIGXCPU'])
@pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')
def test_classified_system_stops_keep_passages(tmp_path, monkeypatch, code):
    import signal

    from daecore.document_extraction import posix_launcher, session

    work = _Workspace(tmp_path, {'docs/sample.html': b'<p>Earlier text</p>'})
    key = 'docs/sample.html'
    prior = work.row(key)
    work.write(key, b'<p>Changed native input</p>')
    # Exercise the platform exit classifier and the ledger route on every test host.
    for name, value in [('SIGSYS', 31), ('SIGKILL', 9), ('SIGXCPU', 24)]:
        if not hasattr(signal, name):
            monkeypatch.setattr(signal, name, value, raising=False)
    class Stopped:
        def wait(self, timeout):
            return -getattr(signal, code)
    def stopped(*args, **kwargs):
        posix_launcher.DecoderProcess.classify_exit(Stopped(), Path(key), kwargs['sha256'], 0)
    monkeypatch.setattr(session.ExtractionSession, 'extract', stopped)
    assert work.settle(_T0 + timedelta(days=1))[key] == 'attempt'
    row = work.row(key)
    assert row.attempt_cause == ('time_limit' if code == 'SIGXCPU' else 'decoder_failure')
    assert row.attempt_crashes is None and row.stored_fingerprint == prior.stored_fingerprint
