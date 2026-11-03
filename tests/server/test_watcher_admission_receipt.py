"""A live discovery delta judges its file against the receipt the served generation pins now."""
from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, closing
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from watchdog.events import FileCreatedEvent, FileDeletedEvent, FileModifiedEvent

from daecore.admission import cascade, prototypes
from daecore.admission.discovery import CandidateFingerprint, DiscoveryInventory
from daecore.retrieval import delta as delta_module
from daecore.retrieval import workspace_resolution
from daecore.retrieval.build import discovery, ingest
from daecore.storage.index import connections, metadata
from tests._helpers.watching import wait_for

GUIDE = 'notes/guide.md'
# The admission identities this runtime reports; a receipt stamped otherwise was decided under another policy.
_RUNTIME = {'prototype': 'prototype|runtime', 'embedder': 'embedder|runtime', 'student': 'student-runtime'}
# Stamped by the runtime before an update that brought other inference libraries.
_BEFORE_UPDATE = {**_RUNTIME, 'embedder': 'embedder|admission-runtime=old'}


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


def _receipt(
    root: Path, policy_hash: str, content: bytes, tag: str, *, identities=_RUNTIME, ignore_files=(),
) -> cascade.AdmissionReport:
    inventory = DiscoveryInventory(
        (CandidateFingerprint(GUIDE, hashlib.sha256(content).hexdigest()),), ignore_sha256=policy_hash,
        ignore_files=ignore_files,
    )
    return cascade.AdmissionReport(
        root=root,
        admitted=(cascade.FileVerdict(GUIDE, 'admit', 'stage1', 'fixture', discovered_by='cascade'),),
        # Names the receipt a delta was judged against: admitting one file again keeps every other verdict.
        rejected=(cascade.FileVerdict(f'receipt-{tag}.md', 'reject', 'stage1', 'fixture'),),
        unsure=(), discovery_inventory=inventory,
        prototype_fingerprint=identities['prototype'], embedder_fingerprint=identities['embedder'],
        student_fingerprint=identities['student'],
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


@dataclass(frozen=True)
class _Served:
    """What the published receipt records: admission identities and the ignore files its walk read."""

    identities: dict
    ignore_files: tuple = ()


@pytest.fixture
def discovered_corpus(monkeypatch, request):
    """A served cascade workspace whose published receipt carries ``request.param`` (default: current identities).

    The parameter is the receipt's admission identities, or a `_Served` that
    also lists the ignore files the receipt's walk read.
    """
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
    monkeypatch.setattr(discovery, 'current_admission_identities', lambda _model: dict(_RUNTIME))
    serving = get_context()
    base = serving.config().index_path
    create_index(base)
    with closing(connections.open_db(base)) as conn:
        metadata.set_meta(conn, 'config_hash', serving.config().registry_signature)
        metadata.set_meta(conn, 'authority_geometry_hash', serving.config().authority_geometry_hash)
        conn.commit()
    policy = resolve_workspace_policy(load_authority_document(), 'ws-test')
    served = getattr(request, 'param', _RUNTIME)
    if not isinstance(served, _Served):
        served = _Served(served)
    if served.ignore_files:
        (root / '.gitignore').write_bytes(b'drafts/\n')
    _publish(base, policy, _receipt(
        root, policy.policy_hash, guide.read_bytes(), 'before-update', identities=served.identities,
        ignore_files=tuple((str(root / path), in_tree, digest) for path, in_tree, digest in served.ignore_files),
    ))
    serving.watchers.start_corpus()
    yield SimpleNamespace(
        harness=CorpusHarness(serving, root, observers), base=base, root=root, policy=policy, guide=guide,
    )
    close_serving()


def test_a_delta_uses_the_receipt_published_after_its_workspace_was_routed(discovered_corpus, monkeypatch):
    corpus = discovered_corpus
    # The watcher routed this workspace under the old receipt. A rebuild in
    # another process then publishes the receipt the current runtime decides.
    corpus.guide.write_bytes(b'# Guide\n\nEdited notes.\n')
    current = _receipt(corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'after-update')
    _publish(corpus.base, corpus.policy, current)
    monkeypatch.setattr(prototypes, 'admission_bands', lambda _model: None)
    monkeypatch.setattr(cascade, 'classify_discovery_file', lambda *_args, **_kwargs: current)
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
        admitted=carried.admitted + (cascade.FileVerdict('notes/sibling.md', 'admit', 'stage1', 'fixture'),),
        discovery_inventory=replace(carried.discovery_inventory, candidates=(
            *carried.discovery_inventory.candidates,
            CandidateFingerprint('notes/sibling.md', hashlib.sha256(sibling.read_bytes()).hexdigest()),
        )),
    ))
    corpus.guide.write_bytes(b'# Guide\n\nEdited notes.\n')
    current = _receipt(corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'before-update')
    monkeypatch.setattr(prototypes, 'admission_bands', lambda _model: None)
    monkeypatch.setattr(cascade, 'classify_discovery_file', lambda *_args, **_kwargs: current)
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
        rejected=(cascade.FileVerdict('notes/rejected.md', 'reject', 'stage1', 'fixture'),),
        discovery_inventory=replace(previous.discovery_inventory, candidates=(
            *previous.discovery_inventory.candidates, CandidateFingerprint('notes/rejected.md', 'f' * 64),
        )),
    ))
    gone = replace(previous, admitted=(), discovery_inventory=replace(previous.discovery_inventory, candidates=()))
    monkeypatch.setattr(prototypes, 'admission_bands', lambda _model: None)
    monkeypatch.setattr(cascade, 'classify_discovery_file',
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
    from daecore.storage.index.generations import GenerationLeaseHeldError, generation_lease

    held = ExitStack()
    request.addfinalizer(held.close)

    def leased() -> bool:
        # The watcher's startup replay of the fixture's edit holds the lease
        # while it applies; a slow host can still be applying it here.
        try:
            held.enter_context(generation_lease(corpus.base))
        except GenerationLeaseHeldError:
            return False
        return True

    wait_for(leased)
    corpus.guide.write_bytes(b'# Guide\n\nEdited notes.\n')
    corpus.harness.emit(FileModifiedEvent(str(corpus.guide)))
    authority = authority_config_path()
    authority.write_text(stanza(authority.read_text(encoding='utf-8')), encoding='utf-8')
    applied = resolve_workspace_policy(load_authority_document(), 'ws-test')
    assert applied.policy_hash != corpus.policy.policy_hash
    return applied, held.close


def _stub_admission(corpus, monkeypatch, tag: str) -> list:
    """Classify with ``tag`` under whatever policy is asked; record each judged delta."""
    monkeypatch.setattr(prototypes, 'admission_bands', lambda _model: None)
    monkeypatch.setattr(cascade, 'classify_discovery_file', lambda _root, _path, **kwargs: _receipt(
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


@pytest.mark.parametrize(('field', 'receipt_value', 'current_value', 'shown'), [
    ('prototype_fingerprint', 'prototype|bands=a1', 'prototype|bands=b2', 'prototype bands=a1 -> bands=b2'),
    ('embedder_fingerprint', 'model|admission-runtime=d4c8', 'model|admission-runtime=7f05',
     'embedder admission-runtime=d4c8 -> admission-runtime=7f05'),
    ('student_fingerprint', 'student-old', 'student-new', 'student student-old -> student-new'),
])
def test_a_receipt_from_another_admission_policy_is_refused_before_admission_runs(
    tmp_path, monkeypatch, field, receipt_value, current_value, shown,
):
    name = field.removesuffix('_fingerprint')
    guide = tmp_path / 'notes' / 'guide.md'
    guide.parent.mkdir()
    guide.write_bytes(b'# Guide\n')
    receipt = replace(_receipt(tmp_path, 'a' * 64, guide.read_bytes(), 'same'), **{field: receipt_value})
    monkeypatch.setattr(discovery, 'current_admission_identities', lambda _model: {**_RUNTIME, name: current_value})
    monkeypatch.setattr(prototypes, 'admission_bands', lambda _model: None)

    def classify(*_args, **_kwargs):
        raise AssertionError('a receipt from another policy reached admission')

    monkeypatch.setattr(cascade, 'classify_discovery_file', classify)
    config = SimpleNamespace(
        repo_root=tmp_path, admission_report=receipt, embedder_model='model',
        ignore_patterns=(), policy_hash='a' * 64,
    )

    with pytest.raises(discovery.DiscoveryPolicyDriftError) as caught:
        ingest.reconcile_discovered_admission(config, GUIDE, present=True)

    assert caught.value.drifted == {name: (receipt_value, current_value)}
    assert shown in str(caught.value)


def test_the_runtime_identities_are_the_ones_single_file_admission_stamps(tmp_path):
    from daecore.admission.identity import admission_embedder_fingerprint
    from daecore.storage.index.model_policy import EMBED_MODEL

    guide = tmp_path / GUIDE
    guide.parent.mkdir()
    guide.write_bytes(b'# Release review\n\nThe team reviews each release on Friday.\n')
    no_cache = SimpleNamespace(lookup_many=lambda *_args: {}, store_many=lambda _rows: None)
    # No embedder: a model-free pass stamps the same identities a full one does.
    stamped = cascade.classify_discovery_file(
        tmp_path, guide, embedder_fingerprint=admission_embedder_fingerprint(EMBED_MODEL),
        bands=prototypes.admission_bands(EMBED_MODEL), decision_cache=no_cache,
    )

    assert stamped.student_fingerprint, 'the packaged student must take part in the comparison'
    assert discovery.current_admission_identities(EMBED_MODEL) == {
        'prototype': stamped.prototype_fingerprint,
        'embedder': stamped.embedder_fingerprint,
        'student': stamped.student_fingerprint,
    }
    assert discovery.admission_identity_drift(stamped, EMBED_MODEL) == {}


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


def _admission_requests(corpus) -> list[str]:
    return [row['scope'] for row in corpus.harness.receipts('config_rebuild_queued')
            if row.get('trigger') == 'admission-drift']


def _observer(corpus, *, synchronous: bool):
    """The daemon's configuration observer over this corpus, retrying at once."""
    from daecore.config import load_authority_document
    from daecore.server.config_observer import ConfigObserver

    watchers = corpus.harness.serving.watchers
    return ConfigObserver(
        serving=corpus.harness.serving, baseline_doc=load_authority_document(),
        rebuild_workspace=watchers.rebuild_workspace, rebuild_all=watchers.rebuild_all,
        readmission_failed=watchers.readmission_failed,
        synchronous=synchronous, retry_base_seconds=0,
    )


class _Dispatcher(list):
    """Records each workspace the watcher hands to the configuration observer for admission."""

    def __call__(self, scope, *, readmission=False):
        assert readmission, 'an admission request must say so, or its failure pauses everything'
        self.append(scope)


class _Rescans(list):
    """Records each workspace the watcher hands over for an ordinary rescan."""

    def __call__(self, scope, *, readmission=False):
        assert not readmission, 'a rescan is an ordinary rebuild, not an admission request'
        self.append(scope)


_DRAFTS_DIGEST = hashlib.sha256(b'drafts/\n').hexdigest()


@pytest.mark.parametrize(('discovered_corpus', 'rescanned'), [
    (_Served(_RUNTIME, (('.gitignore', True, _DRAFTS_DIGEST),)), []),
    (_Served(_RUNTIME, (('.gitignore', True, hashlib.sha256(b'old/\n').hexdigest()),)), ['ws-test']),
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


@pytest.mark.parametrize('discovered_corpus', [_BEFORE_UPDATE], indirect=True)
def test_an_edit_judged_by_a_receipt_from_another_policy_waits_for_its_workspace_admission(
    discovered_corpus, monkeypatch,
):
    corpus = discovered_corpus
    watchers = corpus.harness.serving.watchers
    classified = []

    def classify(_root, _path, **kwargs):
        classified.append(kwargs['policy_hash'])
        return _receipt(corpus.root, kwargs['policy_hash'], corpus.guide.read_bytes(), 'admitted-again')

    monkeypatch.setattr(prototypes, 'admission_bands', lambda _model: None)
    monkeypatch.setattr(cascade, 'classify_discovery_file', classify)
    judged = []

    def delta(config, _path, **_kwargs):
        judged.append(_receipt_tags(config.admission_report))
        return {'action': 'modified', 'source_path': GUIDE, 'inserted': 1, 'deleted': 1,
                'unchanged': 0, 'chunk_count': 1}

    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    dispatched = _Dispatcher()

    corpus.guide.write_bytes(b'# Guide\n\nEdited after the update.\n')
    corpus.harness.emit(FileModifiedEvent(str(corpus.guide)))

    # The edit was judged, deferred and kept, with no admission run against the stale receipt.
    wait_for(lambda: watchers.snapshot()['corpus']['oldest_deferred_age_seconds'] is not None)
    for _tick in range(2):
        watchers.reconcile_corpus(on_available=dispatched)
    assert dispatched == ['ws-test'] and _admission_requests(corpus) == ['ws-test']
    assert watchers.snapshot()['corpus']['readmission_pending'] == ['ws-test']
    assert classified == [] and judged == []
    # The background rebuild publishes a receipt decided under the current policy.
    _publish(corpus.base, corpus.policy, _receipt(
        corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'rebuilt',
    ))
    watchers.workspaces_republished(('ws-test',))

    wait_for(lambda: corpus.harness.receipts('modified'))
    assert judged == [['receipt-rebuilt.md']]
    assert watchers.snapshot()['corpus']['readmission_pending'] == []
    assert dispatched == ['ws-test']
    assert not corpus.harness.receipts('error')


@pytest.mark.parametrize(('discovered_corpus', 'requested'), [
    (_RUNTIME, []), (_BEFORE_UPDATE, ['ws-test']),
], ids=['current', 'another-policy'], indirect=['discovered_corpus'])
def test_starting_the_watcher_asks_for_admission_only_when_the_served_receipt_drifted(
    discovered_corpus, requested,
):
    watchers = discovered_corpus.harness.serving.watchers
    dispatched = _Dispatcher()

    def not_ready(_scope, **_kwargs):
        raise OSError('configuration observer not ready')

    # No edit is needed: routing read the served receipt when the watcher started.
    # A hand-over that fails keeps the request for the next tick.
    assert watchers.reconcile_corpus(on_available=not_ready) is None
    for _tick in range(2):
        watchers.reconcile_corpus(on_available=dispatched)

    assert dispatched == requested and _admission_requests(discovered_corpus) == requested
    assert watchers.snapshot()['corpus']['readmission_pending'] == requested


@pytest.mark.parametrize('discovered_corpus', [_BEFORE_UPDATE], indirect=True)
@pytest.mark.parametrize('published', [_RUNTIME, _BEFORE_UPDATE], ids=['admitted-again', 'still-another-policy'])
def test_a_receipt_still_drifted_after_admission_pauses_the_workspace_instead_of_rebuilding_again(
    discovered_corpus, monkeypatch, published,
):
    from daecore.corpus_pause import read_corpus_pause

    corpus = discovered_corpus
    watchers = corpus.harness.serving.watchers
    _stub_admission(corpus, monkeypatch, 'rebuilt')
    dispatched = _Dispatcher()
    watchers.reconcile_corpus(on_available=dispatched)
    assert dispatched == ['ws-test']
    _publish(corpus.base, corpus.policy, _receipt(
        corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'rebuilt', identities=published,
    ))
    watchers.workspaces_republished(('ws-test',))
    # A caller that read the receipt the rebuild replaced reports the old drift.
    config = SimpleNamespace(
        workspace_id='ws-test', index_path=corpus.base, repo_root=corpus.root, embedder_model='model',
    )
    drift = {'embedder': (_BEFORE_UPDATE['embedder'], _RUNTIME['embedder'])}

    if published is _RUNTIME:
        outcome = watchers.readmission_needed(config, drift)
    else:
        # The startup replay retries against the drifted receipt and briefly holds the lease.
        outcome = wait_for(lambda: watchers.readmission_needed(config, drift))

    watchers.reconcile_corpus(on_available=dispatched)
    assert dispatched == ['ws-test']
    pause = read_corpus_pause(scope='ws-test')
    if published is _RUNTIME:
        # The served receipt is current: nothing is left to admit, and nothing pauses.
        assert outcome is None and pause is None
        assert watchers.snapshot()['corpus']['readmission_pending'] == []
        # The replayed edit applies under the current receipt, which settles the workspace.
        wait_for(lambda: corpus.harness.receipts('modified'))
        # Settled, a later receipt from another policy asks for admission again.
        _publish(corpus.base, corpus.policy, _receipt(
            corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'later', identities=_BEFORE_UPDATE,
        ))
        assert watchers.readmission_needed(config, drift) is None
        watchers.reconcile_corpus(on_available=dispatched)
        assert dispatched == ['ws-test', 'ws-test'] and read_corpus_pause(scope='ws-test') is None
    else:
        assert outcome is True
        assert (pause.reason, pause.required_action) == ('admission_policy_drift', 'daecore refresh')
        assert [row['reason'] for row in corpus.harness.receipts('watcher_paused')] == ['admission_policy_drift']


@pytest.mark.parametrize('discovered_corpus', [_BEFORE_UPDATE], indirect=True)
def test_the_guard_waits_while_a_publication_may_be_replacing_the_receipt(discovered_corpus):
    import threading

    from daecore.corpus_pause import read_corpus_pause
    from daecore.storage.index.generations import GenerationLeaseHeldError, generation_lease

    corpus = discovered_corpus
    watchers = corpus.harness.serving.watchers
    watchers.reconcile_corpus(on_available=_Dispatcher())
    config = SimpleNamespace(
        workspace_id='ws-test', index_path=corpus.base, repo_root=corpus.root, embedder_model='model',
    )
    drift = {'embedder': (_BEFORE_UPDATE['embedder'], _RUNTIME['embedder'])}
    held, release = threading.Event(), threading.Event()

    def publisher():
        with ExitStack() as stack:
            def take_lease():
                try:
                    stack.enter_context(generation_lease(corpus.base))
                except GenerationLeaseHeldError:  # the startup replay holds it for a moment
                    return False
                return True

            wait_for(take_lease)
            held.set()
            assert release.wait(5)

    thread = threading.Thread(target=publisher)
    thread.start()
    try:
        assert held.wait(5)
        # The rebuild lands while a publication owns the lease: its receipt may
        # replace this one, so nothing pauses. Marked any earlier, the startup
        # replay could pause the workspace before the lease is taken.
        watchers.workspaces_republished(('ws-test',))
        assert watchers.readmission_needed(config, drift) is None
        assert read_corpus_pause(scope='ws-test') is None
    finally:
        release.set()
        thread.join(5)
    # The startup replay may still take the lease for a moment between its retries.
    assert wait_for(lambda: watchers.readmission_needed(config, drift)) is True
    assert read_corpus_pause(scope='ws-test').reason == 'admission_policy_drift'


@pytest.mark.parametrize('discovered_corpus', [_BEFORE_UPDATE], indirect=True)
def test_a_workspace_turned_off_is_not_reported_as_awaiting_admission(discovered_corpus):
    from daecore.workspace.config_transaction import set_workspace_disabled

    watchers = discovered_corpus.harness.serving.watchers

    def pending():
        corpus = watchers.snapshot()['corpus']
        return corpus['readmission_pending'], corpus['readmission_pending_count']

    assert pending() == (['ws-test'], 1)
    set_workspace_disabled('ws-test', True)
    assert pending() == ([], 0)


def _pause_reasons() -> dict[str, str]:
    from daecore.corpus_pause import read_corpus_pauses

    return {pause.scope: pause.reason for pause in read_corpus_pauses()}


@pytest.mark.parametrize('discovered_corpus', [_BEFORE_UPDATE], indirect=True)
@pytest.mark.parametrize('case', [
    'failing', 'lease-held', 'configuration-first', 'configuration-after', 'refreshed-meanwhile',
])
def test_a_failing_admission_pauses_only_its_workspace_and_a_held_lease_is_backpressure(
    discovered_corpus, monkeypatch, case,
):
    from daecore.retrieval import rebuild
    from daecore.storage.index.generations import GenerationLeaseHeldError

    corpus = discovered_corpus
    watchers = corpus.harness.serving.watchers
    _stub_admission(corpus, monkeypatch, 'refreshed')
    attempts = []

    def unavailable(*_args, **_kwargs):
        attempts.append(case)
        if case == 'refreshed-meanwhile' and len(attempts) == 3:
            # A refresh in another process publishes a current receipt during the last attempt.
            _publish(corpus.base, corpus.policy, _receipt(
                corpus.root, corpus.policy.policy_hash, corpus.guide.read_bytes(), 'refreshed',
            ))
        raise (GenerationLeaseHeldError if case == 'lease-held' else OSError)('the index is busy')

    monkeypatch.setattr(rebuild, 'rebuild_index', unavailable)
    observer = _observer(corpus, synchronous=True)
    if case == 'configuration-first':
        # A configuration change queued for the same workspace keeps its installation-wide handling.
        observer.dispatch_scope('ws-test')

    watchers.reconcile_corpus(on_available=observer.dispatch_scope)
    if case == 'configuration-after':
        # A configuration change for a workspace queued for admission takes it over.
        observer.dispatch_scope('ws-test')

    if case == 'lease-held':
        for _tick in range(6):
            observer.poll()
        # Another publisher's lease is backpressure: retried every tick, never counted, never paused.
        assert len(attempts) >= 4 and _pause_reasons() == {}
    elif case == 'failing':
        # The last failure pauses this workspace alone. The guard behind it may
        # meet the startup replay's lease, which only asks the observer to retry.
        wait_for(lambda: observer.poll() or _pause_reasons())
        assert len(attempts) >= 3 and _pause_reasons() == {'ws-test': 'admission_rebuild_failed'}
    elif case == 'refreshed-meanwhile':
        # The served receipt was repaired before the last failure counted: nothing pauses.
        wait_for(lambda: observer.poll() or (
            len(attempts) >= 3 and watchers.snapshot()['corpus']['readmission_pending'] == []
        ))
        for _tick in range(3):
            observer.poll()
        assert _pause_reasons() == {}
    else:
        for _tick in range(6):
            observer.poll()
        # In either order the configuration handling owns the failures. Every
        # dispatch restarts its budget, so the second dispatch bought one more
        # attempt before the installation pause.
        assert len(attempts) == 4 and _pause_reasons() == {'*': 'global_config_rebuild_failed'}


@pytest.mark.parametrize('discovered_corpus', [_BEFORE_UPDATE], indirect=True)
def test_an_admission_request_for_a_running_configuration_rebuild_keeps_its_handling(
    discovered_corpus, monkeypatch,
):
    import threading

    from daecore.retrieval import rebuild

    corpus = discovered_corpus
    watchers = corpus.harness.serving.watchers
    _stub_admission(corpus, monkeypatch, 'unused')
    running, release = threading.Event(), threading.Event()
    attempts = []

    def failing(*_args, **_kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            running.set()
            assert release.wait(5)
        raise OSError('the index is busy')

    monkeypatch.setattr(rebuild, 'rebuild_index', failing)
    observer = _observer(corpus, synchronous=False)
    observer.dispatch_scope('ws-test')
    assert running.wait(5)
    # While that configuration rebuild runs, the watcher hands over admission for the same workspace.
    watchers.reconcile_corpus(on_available=observer.dispatch_scope)
    release.set()

    wait_for(lambda: observer.poll() or _pause_reasons())
    assert _pause_reasons() == {'*': 'global_config_rebuild_failed'}
