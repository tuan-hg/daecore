"""A live discovery delta judges its file against the receipt the served generation pins now, and an
ignore-file change asks for an ordinary rescan."""
from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from daecore.admission import receipt as receipts
from daecore.admission.discovery import CandidateFingerprint, DiscoveryInventory
from daecore.admission.report import AdmissionReport, FileVerdict
from daecore.retrieval import delta as delta_module
from daecore.retrieval import workspace_resolution
from daecore.storage.index import connections, metadata
from tests._helpers.serving_index import generation_lease_when_free
from tests._helpers.watching import wait_for

GUIDE = 'notes/guide.md'


@dataclass(frozen=True)
class _CarriedConfig:
    """The workspace fields the receipt refresh reads and replaces."""

    workspace_id: str
    repo_root: Path
    index_path: Path
    admission_report: object
    policy_hash: str
    sources: tuple = ()
    discovery_inventory: object = None


def _receipt(root: Path, policy_hash: str, content: bytes, tag: str, *, ignore_files=()) -> AdmissionReport:
    inventory = DiscoveryInventory(
        (CandidateFingerprint(GUIDE, hashlib.sha256(content).hexdigest()),), ignore_sha256=policy_hash,
        ignore_files=ignore_files,
    )
    return AdmissionReport(
        root=root,
        admitted=(FileVerdict(GUIDE, 'admit', 'eligible', 'fixture', discovered_by='cascade'),),
        # Names the receipt a delta was judged against: taking one file again keeps every other verdict.
        rejected=(FileVerdict(f'receipt-{tag}.md', 'reject', 'extraction', 'fixture'),), discovery_inventory=inventory,
    )


def _receipt_tags(report) -> list[str]:
    return [verdict.rel_path for verdict in report.rejected]


def _publish(index_path: Path, policy, report) -> None:
    """Write the workspace manifest a build publishes for these sources and this receipt."""
    discovered = workspace_resolution.sources_from_admission_report(
        report, subtype='cascade', reserved_names=tuple(source.name for source in policy.sources),
    )
    payload = workspace_resolution.workspace_manifest_payload(tuple(policy.sources) + tuple(discovered), report)
    with closing(connections.open_db(index_path)) as conn:
        metadata.set_meta(conn, workspace_resolution.ws_source_manifest_key('ws-test'), json.dumps(payload))
        conn.commit()


def _publish_declared_only(index_path: Path, sources=()) -> None:
    """Write the receipt-free manifest a build publishes once discovery is off."""
    payload = workspace_resolution.workspace_manifest_payload(tuple(sources), None)
    with closing(connections.open_db(index_path)) as conn:
        metadata.set_meta(conn, workspace_resolution.ws_source_manifest_key('ws-test'), json.dumps(payload))
        conn.commit()


@pytest.fixture
def discovered_corpus(monkeypatch, request):
    """A served cascade workspace whose published receipt lists ``request.param`` as the ignore files its walk read."""
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.config import LiveReindexConfig, load_authority_document, resolve_workspace_policy
    from daecore.daemon import sync_policy
    from daecore.server.lifecycle import close_serving, get_context
    from daecore.workspace.registry import load_registry
    from tests._helpers.serving_index import create_index
    from tests._helpers.watching import CorpusHarness
    from tests._server_test_helpers import configured_server

    configured_server(
        'schema_version = 2\n'
        '[[workspace."ws-test".sources]]\n'
        'name = "docs"\npath = "docs"\nfiles = ["*"]\n'
        '[workspace."ws-test".discovery]\ncascade = true\n',
        live_reindex=LiveReindexConfig(quiet_window_ms=50, max_wait_ms=50),
    )
    root = Path(load_registry().get('ws-test').root_path)
    (root / 'docs').mkdir()
    guide = root / 'notes' / 'guide.md'
    guide.parent.mkdir()
    guide.write_bytes(b'# Guide\n\nOriginal notes.\n')
    observers = []

    def observer():
        instance = PollingObserver(timeout=60)
        observers.append(instance)
        return instance

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    serving = get_context()
    base = serving.config().index_path
    create_index(base)
    with closing(connections.open_db(base)) as conn:
        metadata.set_meta(conn, 'config_hash', serving.config().registry_signature)
        metadata.set_meta(conn, 'authority_geometry_hash', serving.config().authority_geometry_hash)
        conn.commit()
    policy = resolve_workspace_policy(load_authority_document(), 'ws-test')
    ignore_files = getattr(request, 'param', ())
    if ignore_files:
        (root / '.gitignore').write_bytes(b'drafts/\n')
    _publish(base, policy, _receipt(
        root, policy.policy_hash, guide.read_bytes(), 'before-update',
        ignore_files=tuple((str(root / path), in_tree, digest) for path, in_tree, digest in ignore_files),
    ))
    serving.watchers.start_corpus()
    yield SimpleNamespace(
        harness=CorpusHarness(serving, root, observers), base=base, root=root, policy=policy, guide=guide,
    )
    close_serving()


def test_a_delta_uses_the_receipt_published_after_its_workspace_was_routed(discovered_corpus, monkeypatch):
    corpus = discovered_corpus
    # The watcher routed this workspace under the old receipt. A rebuild in
    # another process then publishes a newer one.
    corpus.guide.write_bytes(b'# Guide\n\nEdited notes.\n')
    current = _receipt(corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'after-update')
    _publish(corpus.base, corpus.policy, current)
    monkeypatch.setattr(receipts, 'receipt_for_file', lambda *_args, **_kwargs: current)
    judged = []

    def delta(config, _path, **_kwargs):
        judged.append(_receipt_tags(config.admission_report))
        return {'action': 'modified', 'source_path': GUIDE, 'inserted': 1, 'deleted': 1,
                'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)

    corpus.harness.emit(FileModifiedEvent(str(corpus.guide)))

    wait_for(lambda: corpus.harness.receipts('modified'))
    assert judged == [['receipt-after-update.md']]
    assert not corpus.harness.receipts('error')


def test_an_unreadable_published_receipt_defers_the_delta_until_it_reads(discovered_corpus, monkeypatch):
    import sqlite3

    corpus = discovered_corpus
    # A publication after routing admitted a file the carried receipt never saw.
    sibling = corpus.root / 'notes' / 'sibling.md'
    sibling.write_bytes(b'# Sibling\n')
    carried = _receipt(corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'before-update')
    _publish(corpus.base, corpus.policy, replace(
        carried,
        admitted=carried.admitted + (FileVerdict('notes/sibling.md', 'admit', 'eligible', 'fixture'),),
        discovery_inventory=replace(carried.discovery_inventory, candidates=(
            *carried.discovery_inventory.candidates,
            CandidateFingerprint('notes/sibling.md', hashlib.sha256(sibling.read_bytes()).hexdigest()),
        )),
    ))
    corpus.guide.write_bytes(b'# Guide\n\nEdited notes.\n')
    current = _receipt(corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'before-update')
    monkeypatch.setattr(receipts, 'receipt_for_file', lambda *_args, **_kwargs: current)
    judged = []

    def delta(config, _path, **_kwargs):
        judged.append(sorted(item.rel_path for item in config.admission_report.admitted))
        return {'action': 'modified', 'source_path': GUIDE, 'inserted': 1, 'deleted': 1,
                'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    read_meta, failed = metadata.get_meta, []

    def get_meta(conn, key):
        if key == workspace_resolution.ws_source_manifest_key('ws-test') and not failed:
            failed.append(key)
            raise sqlite3.OperationalError('disk I/O error')
        return read_meta(conn, key)

    monkeypatch.setattr(metadata, 'get_meta', get_meta)

    corpus.harness.emit(FileModifiedEvent(str(corpus.guide)))

    wait_for(lambda: corpus.harness.receipts('modified'))
    assert [row['error'] for row in corpus.harness.receipts('error')] == ['disk I/O error']
    assert judged == [[GUIDE, 'notes/sibling.md']]


def test_a_publication_that_newly_rejects_a_deleted_path_routes_it_to_discovery(discovered_corpus, monkeypatch):
    corpus = discovered_corpus
    deleted = corpus.root / 'notes' / 'rejected.md'
    previous = _receipt(corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'before-update')
    # Published after routing: the carried receipt never heard of this path.
    _publish(corpus.base, corpus.policy, replace(
        previous,
        rejected=(FileVerdict('notes/rejected.md', 'reject', 'extraction', 'fixture'),),
        discovery_inventory=replace(previous.discovery_inventory, candidates=(
            *previous.discovery_inventory.candidates, CandidateFingerprint('notes/rejected.md', 'f' * 64),
        )),
    ))
    gone = replace(previous, admitted=(), discovery_inventory=replace(previous.discovery_inventory, candidates=()))
    monkeypatch.setattr(receipts, 'receipt_for_file',
                        lambda _root, path, **_kwargs: gone if path == deleted else previous)
    judged = []

    def delta(config, path, **kwargs):
        if path == deleted:
            judged.append((kwargs.get('refresh_discovered_admission'), config.admission_report.rejected))
        return {'action': 'deleted' if path == deleted else 'modified',
                'source_path': path.relative_to(corpus.root).as_posix(),
                'inserted': 0, 'deleted': 0, 'unchanged': 0, 'chunk_count': 0}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)

    corpus.harness.emit(FileDeletedEvent(str(deleted)))

    wait_for(lambda: corpus.harness.receipts('deleted'))
    # Discovery handling drops the path from the receipt instead of leaving it rejected.
    assert judged == [(True, ())]


def _route_under_new_policy(corpus, request, stanza):
    """Queue an edit under the fixture's policy, then apply ``stanza(authority text)`` before the event can run.

    Returns the applied policy and a release that lets the queued event take the lease.
    """
    from daecore.config import (
        authority_config_path,
        load_authority_document,
        resolve_workspace_policy,
    )

    held = ExitStack()
    request.addfinalizer(held.close)
    held.enter_context(generation_lease_when_free(corpus.base))
    corpus.guide.write_bytes(b'# Guide\n\nEdited notes.\n')
    corpus.harness.emit(FileModifiedEvent(str(corpus.guide)))
    authority = authority_config_path()
    authority.write_text(stanza(authority.read_text(encoding='utf-8')), encoding='utf-8')
    applied = resolve_workspace_policy(load_authority_document(), 'ws-test')
    assert applied.policy_hash != corpus.policy.policy_hash
    return applied, held.close


def _stub_admission(corpus, monkeypatch, tag: str) -> list:
    """Take the file with ``tag`` under whatever policy is asked; record each judged delta."""
    monkeypatch.setattr(receipts, 'receipt_for_file', lambda _root, _path, **kwargs: _receipt(
        corpus.root, kwargs['policy_hash'], corpus.guide.read_bytes(), tag,
    ))
    judged = []

    def delta(config, _path, **_kwargs):
        judged.append((config.policy_hash, _receipt_tags(config.admission_report)))
        return {'action': 'modified', 'source_path': GUIDE, 'inserted': 1, 'deleted': 1,
                'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    return judged


def _apply_current_revision(corpus) -> None:
    """Record that the served generation applied the current authority, as its publication does."""
    from daecore.server import watch_routing
    from daecore.workspace.registry import load_registry

    signature = watch_routing.automatic_corpus_config(corpus.harness.serving.config(), load_registry()).registry_signature
    with closing(connections.open_db(corpus.base)) as conn:
        metadata.set_meta(conn, 'config_hash', signature)
        conn.commit()


def _worker_revision_checks(monkeypatch, *, fail_first: bool = False) -> list:
    """Record each applied-revision check the corpus queue worker makes; optionally fail the first."""
    import sqlite3
    import threading

    from daecore import config as configuration

    checks, check = [], configuration.corpus_revision_is_applied

    def observed(config):
        if threading.current_thread().name != 'daecore-corpus-change-queue':
            return check(config)
        checks.append(config)
        if fail_first and len(checks) == 1:
            raise sqlite3.OperationalError('disk I/O error')
        return check(config)

    monkeypatch.setattr(configuration, 'corpus_revision_is_applied', observed)
    return checks


@pytest.mark.parametrize(('stanza', 'discovers'), [
    (lambda text: text + '\n[workspace."ws-test".ignore]\npatterns = ["notes/**"]\n', True),
    (lambda text: text.replace('cascade = true', 'cascade = false'), False),
], ids=['now-ignored', 'discovery-off'])
def test_an_event_routed_before_another_policy_waits_for_it_and_never_writes_its_receipt(
    discovered_corpus, monkeypatch, request, stanza, discovers,
):
    corpus = discovered_corpus
    applied, release = _route_under_new_policy(corpus, request, stanza)
    if discovers:
        receipt = _receipt(corpus.root, applied.policy_hash, corpus.guide.read_bytes(), 'applied')
        _publish(corpus.base, applied, replace(
            receipt, admitted=(), discovery_inventory=replace(receipt.discovery_inventory, candidates=()),
        ))
    else:
        _publish_declared_only(corpus.base, applied.sources)
    before = workspace_resolution.workspace_manifest_envelope('ws-test', corpus.base)
    judged = _stub_admission(corpus, monkeypatch, 'routed')
    checks = _worker_revision_checks(monkeypatch)

    release()

    # The new policy is published but not yet applied: nothing can decide the event, so it waits.
    wait_for(lambda: len(checks) >= 2 and corpus.harness.serving.watchers.snapshot()['corpus']['queue_depth'] == 1)
    assert judged == []
    _apply_current_revision(corpus)

    def drained():
        queue = corpus.harness.serving.watchers.snapshot()['corpus']
        return (queue['queue_depth'], queue['inflight'], queue['dirty_scopes'], queue['blocked_scopes']) == (0, 0, 0, 0)

    wait_for(drained)
    assert judged == []
    assert workspace_resolution.workspace_manifest_envelope('ws-test', corpus.base) == before
    assert not corpus.harness.receipts('error')


@pytest.mark.parametrize('unreadable', [False, True], ids=['readable', 'revision-unreadable-once'])
def test_an_event_routed_before_another_policy_was_published_runs_under_that_policy(
    discovered_corpus, monkeypatch, request, unreadable,
):
    corpus = discovered_corpus
    applied, release = _route_under_new_policy(
        corpus, request, lambda text: text + '\n[workspace."ws-test".ignore]\npatterns = ["drafts/**"]\n',
    )
    _publish(corpus.base, applied,
             _receipt(corpus.root, applied.policy_hash, corpus.guide.read_bytes(), 'applied'))
    _apply_current_revision(corpus)
    judged = _stub_admission(corpus, monkeypatch, 'applied')
    checks = _worker_revision_checks(monkeypatch, fail_first=unreadable)

    release()

    wait_for(lambda: corpus.harness.receipts('modified'))
    # A routing view that could not be read decides nothing; the retained event runs once it can.
    assert len(checks) == (2 if unreadable else 1)
    assert judged == [(applied.policy_hash, ['receipt-applied.md'])]
    assert not corpus.harness.receipts('error')


def test_only_a_published_receipt_for_the_current_policy_replaces_the_carried_one(tmp_path):
    from tests._helpers.serving_index import create_index

    index = tmp_path / 'index.db'
    create_index(index)
    receipt = _receipt(tmp_path, 'a' * 64, b'# Guide\n', 'carried')
    carried = _CarriedConfig(
        workspace_id='ws-test', repo_root=tmp_path, index_path=index, admission_report=receipt,
        policy_hash='a' * 64, discovery_inventory=receipt.discovery_inventory,
    )
    declared_only = replace(carried, admission_report=None)
    no_declared_sources = SimpleNamespace(sources=())

    # Nothing published: the carried receipt is all there is.
    assert workspace_resolution.with_published_discovery(carried) is carried
    # A workspace without a discovery receipt has nothing to reread.
    assert workspace_resolution.with_published_discovery(declared_only) is declared_only
    # A publication under another policy, or without a receipt, makes the carried config obsolete.
    _publish(index, no_declared_sources, _receipt(tmp_path, 'b' * 64, b'# Guide\n', 'other-policy'))
    with pytest.raises(workspace_resolution.WorkspaceConfigObsolete):
        workspace_resolution.with_published_discovery(carried)
    _publish_declared_only(index)
    with pytest.raises(workspace_resolution.WorkspaceConfigObsolete):
        workspace_resolution.with_published_discovery(carried)
    # The receipt published under the current policy replaces the carried one.
    _publish(index, no_declared_sources, _receipt(tmp_path, 'a' * 64, b'# Guide\n', 'published'))
    refreshed = workspace_resolution.with_published_discovery(carried)
    assert _receipt_tags(refreshed.admission_report) == ['receipt-published.md']
    assert [source.origin for source in refreshed.sources] == ['discovered']


def _resealed(envelope: dict) -> str:
    """A manifest whose digest matches its altered contents."""
    material = {key: value for key, value in envelope.items() if key != 'payload_sha256'}
    digest = hashlib.sha256(json.dumps(
        material, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(',', ':'),
    ).encode('utf-8')).hexdigest()
    return json.dumps({**material, 'payload_sha256': digest})


@pytest.mark.parametrize(('damage', 'message'), [
    ('empty', 'Expecting value'),
    ('digest', 'failed verification'),
    ('inventory', 'no discovery inventory'),
    ('sources', 'no source list'),
])
def test_published_state_that_cannot_be_trusted_is_never_mistaken_for_none(tmp_path, damage, message):
    from tests._helpers.serving_index import create_index

    index = tmp_path / 'index.db'
    create_index(index)
    receipt = _receipt(tmp_path, 'a' * 64, b'# Guide\n', 'carried')
    carried = _CarriedConfig(
        workspace_id='ws-test', repo_root=tmp_path, index_path=index, admission_report=receipt,
        policy_hash='a' * 64, discovery_inventory=receipt.discovery_inventory,
    )
    _publish(index, SimpleNamespace(sources=()), receipt)
    key = workspace_resolution.ws_source_manifest_key('ws-test')
    with closing(connections.open_db(index)) as conn:
        envelope = json.loads(metadata.get_meta(conn, key))
        raw = {
            'empty': lambda: '',
            'digest': lambda: json.dumps({**envelope, 'payload_sha256': '0' * 64}),
            'inventory': lambda: _resealed({
                **envelope, 'admission_report': {**envelope['admission_report'], 'discovery_inventory': None},
            }),
            'sources': lambda: _resealed({**envelope, 'config': {**envelope['config'], 'sources': 'none'}}),
        }[damage]()
        metadata.set_meta(conn, key, raw)
        conn.commit()

    with pytest.raises(ValueError, match=message):
        workspace_resolution.with_published_discovery(carried)


class _Rescans(list):
    """Records each workspace the watcher hands over for an ordinary rescan."""

    def __call__(self, scope):
        self.append(scope)


_DRAFTS_DIGEST = hashlib.sha256(b'drafts/\n').hexdigest()


@pytest.mark.parametrize(('discovered_corpus', 'rescanned'), [
    ((('.gitignore', True, _DRAFTS_DIGEST),), []),
    ((('.gitignore', True, hashlib.sha256(b'old/\n').hexdigest()),), ['ws-test']),
], ids=['unchanged', 'edited-while-stopped'], indirect=['discovered_corpus'])
def test_starting_the_watcher_rescans_a_workspace_whose_ignore_files_changed(discovered_corpus, rescanned):
    watchers = discovered_corpus.harness.serving.watchers
    handed = _Rescans()

    watchers.reconcile_corpus(on_available=handed)

    assert handed == rescanned
    assert [row['scope'] for row in discovered_corpus.harness.receipts('config_rebuild_queued')
            if row.get('trigger') == 'ignore-files'] == rescanned


def test_a_gitignore_edit_rescans_its_workspace_unless_discovery_skips_its_folder(discovered_corpus):
    corpus = discovered_corpus
    watchers = corpus.harness.serving.watchers
    handed = _Rescans()
    skipped = corpus.root / 'node_modules' / 'pkg' / '.gitignore'
    skipped.parent.mkdir(parents=True)
    skipped.write_bytes(b'*\n')

    corpus.harness.emit(FileCreatedEvent(str(skipped)))
    watchers.reconcile_corpus(on_available=handed)
    assert handed == []

    (corpus.root / '.gitignore').write_bytes(b'notes/\n')
    corpus.harness.emit(FileCreatedEvent(str(corpus.root / '.gitignore')))
    watchers.reconcile_corpus(on_available=handed)
    assert handed == ['ws-test']


def _pause_reasons() -> dict[str, str]:
    from daecore.corpus_pause import read_corpus_pauses

    return {pause.scope: pause.reason for pause in read_corpus_pauses()}


@pytest.mark.parametrize('case', ['failing', 'lease-held'])
def test_a_failing_rescan_pauses_the_installation_and_a_held_lease_is_backpressure(
    discovered_corpus, monkeypatch, case,
):
    from daecore.config import load_authority_document
    from daecore.retrieval import rebuild
    from daecore.server.config_observer import ConfigObserver
    from daecore.storage.index.generations import GenerationLeaseHeldError

    corpus = discovered_corpus
    watchers = corpus.harness.serving.watchers
    attempts = []

    def unavailable(*_args, **_kwargs):
        attempts.append(case)
        raise (GenerationLeaseHeldError if case == 'lease-held' else OSError)('the index is busy')

    monkeypatch.setattr(rebuild, 'rebuild_index', unavailable)
    observer = ConfigObserver(
        serving=corpus.harness.serving, baseline_doc=load_authority_document(),
        rebuild_workspace=watchers.rebuild_workspace, rebuild_all=watchers.rebuild_all,
        synchronous=True, retry_base_seconds=0,
    )
    (corpus.root / '.gitignore').write_bytes(b'notes/\n')
    corpus.harness.emit(FileCreatedEvent(str(corpus.root / '.gitignore')))
    watchers.reconcile_corpus(on_available=observer.dispatch_scope)

    for _tick in range(6):
        observer.poll()
    if case == 'lease-held':
        # Another publisher's lease is backpressure: retried every tick, never counted, never paused.
        assert len(attempts) >= 4 and _pause_reasons() == {}
    else:
        assert len(attempts) == 3 and _pause_reasons() == {'*': 'global_config_rebuild_failed'}
