"""Native-import reconciliation, consent, and visibility boundary tests."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.memory import consent as memory_consent
from daecore.memory.consent import (
    CONSENT_SCHEMA_VERSION,
    NativeConsentError,
    consent_state,
)
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
    select_consented_native_memory_sources,
)
from daecore.memory.native_providers import SOURCE_CLAUDE, SOURCE_CODEX
from daecore.memory.store import MemoryStore
from daecore.sync.consent import connect_registered_workspaces
from daecore.workspace.registry import load_registry
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.native_import import (
    _claude_project_dir_name,
    _config,
    _grant_consent,
    _revoke_consent,
    _select_consented_sources,
    _wire_home,
)
from tests._helpers.read_facts import observed_facts

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _registered_claude_memory(fake_home, tmp_path, *, disabled=False):
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    project = tmp_path / 'sample-app'
    project.mkdir()
    register_workspace(WorkspaceEntry(
        workspace_id='ws-sample', display_name='sample-app', root_path=str(project),
        disabled=disabled,
    ))
    memory = fake_home / '.claude' / 'projects' / _claude_project_dir_name(project) / 'memory'
    memory.mkdir(parents=True)
    return memory


def test_a_registered_workspaces_memory_connects_without_a_second_approval(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = _registered_claude_memory(fake_home, tmp_path)
    (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')
    scratch = fake_home / '.claude' / 'projects' / '-tmp-scratch' / 'memory'
    scratch.mkdir(parents=True)
    (scratch / 'feedback_other.md').write_text('An unregistered project.', encoding='utf-8')
    discovered = discover_native_memory_sources(fake_home, include_empty=True)

    (connected,) = connect_registered_workspaces(discovered, load_registry())

    state = consent_state()
    assert list(state) == [connected]
    assert state[connected]['enabled'] is True and state[connected]['workspace_id'] == 'ws-sample'
    selected = select_consented_native_memory_sources(
        discovered, state=state, include_all_consent=True,
    )
    report = import_native_memory_sources(_config(tmp_path), selected)
    assert report.records_imported == 1
    assert 'Use Decimal' in MemoryStore(_config(tmp_path)).list_records()[0].content


def test_a_disconnected_workspace_stays_disconnected(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = _registered_claude_memory(fake_home, tmp_path)
    (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')
    (source,) = discover_native_memory_sources(fake_home)
    _grant_consent(source)
    _revoke_consent(source)

    assert connect_registered_workspaces([source], load_registry()) == ()
    assert consent_state()[source.consent_key]['enabled'] is False


def test_folders_someone_refused_stay_out_when_their_parent_is_registered(tmp_path, monkeypatch):
    from daecore.sync.consent import decline_install_sources
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    fake_home = _wire_home(monkeypatch, tmp_path)
    repo = tmp_path / 'repo'
    for name in ('one', 'two'):
        (repo / name).mkdir(parents=True)
        memory = fake_home / '.claude' / 'projects' / _claude_project_dir_name(repo / name) / 'memory'
        memory.mkdir(parents=True)
        (memory / 'feedback_rules.md').write_text(f'Rules for {name}.', encoding='utf-8')
    decline_install_sources(discover_native_memory_sources(fake_home))
    assert len(consent_state()) == 2
    register_workspace(WorkspaceEntry(
        workspace_id='ws-repo', display_name='repo', root_path=str(repo),
    ))

    # The workspace that now holds both folders is not a new decision about them.
    discovered = discover_native_memory_sources(fake_home, include_empty=True)

    assert {source.workspace_id for source in discovered} == {'ws-repo'}
    assert connect_registered_workspaces(discovered, load_registry()) == ()
    assert len(consent_state()) == 2


@pytest.mark.parametrize('still_connected', [True, False])
def test_a_folder_another_source_lists_never_connects_by_itself(tmp_path, monkeypatch, still_connected):
    from daecore.sync.consent import decline_install_sources
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    fake_home = _wire_home(monkeypatch, tmp_path)
    mono = tmp_path / 'mono'
    (mono / 'sub').mkdir(parents=True)
    register_workspace(WorkspaceEntry(
        workspace_id='ws-mono', display_name='mono', root_path=str(mono),
    ))
    for project in (mono, mono / 'sub'):
        memory = fake_home / '.claude' / 'projects' / _claude_project_dir_name(project) / 'memory'
        memory.mkdir(parents=True)
        (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')
    discovered = discover_native_memory_sources(fake_home, include_empty=True)
    if still_connected:
        assert connect_registered_workspaces(discovered, load_registry())
    else:
        decline_install_sources(discovered)
    register_workspace(WorkspaceEntry(
        workspace_id='ws-sub', display_name='sub', root_path=str(mono / 'sub'),
    ))

    # A nested workspace is not a new decision, and connecting the folder again would mirror it twice.
    discovered = discover_native_memory_sources(fake_home, include_empty=True)

    assert {source.workspace_id for source in discovered} == {'ws-mono'}
    assert connect_registered_workspaces(discovered, load_registry()) == ()


def test_a_disabled_workspace_connects_nothing(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = _registered_claude_memory(fake_home, tmp_path, disabled=True)
    (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')

    discovered = discover_native_memory_sources(fake_home, include_empty=True)

    assert connect_registered_workspaces(discovered, load_registry()) == ()
    assert consent_state() == {}


def test_an_empty_workspace_folder_connects_with_its_first_memory(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    memory = _registered_claude_memory(fake_home, tmp_path)

    assert connect_registered_workspaces(
        discover_native_memory_sources(fake_home, include_empty=True), load_registry(),
    ) == ()
    assert consent_state() == {}

    (memory / 'feedback_rules.md').write_text('Use Decimal for money.', encoding='utf-8')

    assert len(connect_registered_workspaces(
        discover_native_memory_sources(fake_home, include_empty=True), load_registry(),
    )) == 1


def test_consent_is_codex_user_wide_and_unregistered_claude_per_project(
    tmp_path, monkeypatch
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    claude_memory = fake_home / '.claude' / 'projects' / '-tmp-project' / 'memory'
    claude_memory.mkdir(parents=True)
    (claude_memory / 'user_profile.md').write_text('User context.', encoding='utf-8')
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'memory_summary.md').write_text('Summary.', encoding='utf-8')
    sources = discover_native_memory_sources(fake_home)

    _grant_consent(*sources)

    state = consent_state()
    assert 'imported:codex' in state
    assert 'imported:claude-code:-tmp-project' in state
    assert all(state[source.consent_key]['enabled'] is True for source in sources)
    payload = json.loads((fake_home / '.daecore' / 'external_imports.json').read_text(
        encoding='utf-8',
    ))
    assert payload['schema_version'] == CONSENT_SCHEMA_VERSION


@pytest.mark.parametrize(
    'schema_version',
    [None, True, str(CONSENT_SCHEMA_VERSION), 0, CONSENT_SCHEMA_VERSION + 1],
)
def test_consent_reader_refuses_noncurrent_schema(
    tmp_path,
    monkeypatch,
    schema_version,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    receipt = fake_home / '.daecore' / 'external_imports.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(
        json.dumps({
            'schema_version': schema_version,
            'sources': [{
                'consent_key': 'imported:codex',
                'kind': SOURCE_CODEX,
                'enabled': True,
            }],
        }),
        encoding='utf-8',
    )

    with pytest.raises(NativeConsentError, match='unsupported schema'):
        consent_state()


def test_corrupt_consent_never_deletes_an_imported_projection(
    tmp_path, monkeypatch,
):
    from daecore.memory import index_projection

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'Projection must survive an unreadable consent ledger.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    store = MemoryStore(cfg)
    try:
        record = store.list_records()[0]
    finally:
        store.close()
    (fake_home / '.daecore' / 'external_imports.json').write_text(
        '{broken', encoding='utf-8',
    )
    monkeypatch.setattr(
        index_projection,
        'remove_record',
        lambda *_args: pytest.fail('uncertain consent deleted an index row'),
    )

    with pytest.raises(NativeConsentError, match='are damaged at'):
        index_projection.project_record(object(), record, [])


def test_memory_search_reads_consent_once_for_the_whole_imported_population(
    tmp_path, monkeypatch,
):
    from daecore.memory.search import search_memory

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        '# Notes\n\n## One\nShared query token alpha.\n\n'
        '## Two\nShared query token beta.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    real_consent_state = memory_consent.consent_state
    reads = 0

    def counted_consent_state():
        nonlocal reads
        reads += 1
        return real_consent_state()

    monkeypatch.setattr(memory_consent, 'consent_state', counted_consent_state)
    store = MemoryStore(cfg)
    try:
        assert search_memory(store, 'shared query token', limit=None)
    finally:
        store.close()

    assert reads == 1


def _browsed(store, word):
    """What an exact read of ``word`` lists under the consent saved now."""
    from daecore.memory.filter_request import compile_filters
    from daecore.server.reads.exact import Request, read_exact_page
    from daecore.server.scoping import CorpusWorkspaceSelection

    request = Request(compile_filters({'contains': word}, resolve_workspace=lambda value: value))
    return read_exact_page(request, searcher=None, memory_database=store.database,
                           selection=CorpusWorkspaceSelection.pinned(),
                           policy_snapshot=lambda: {'consent': consent_state()}).matches


def test_revoked_source_is_hidden_from_every_content_read_before_cleanup(
    tmp_path, monkeypatch,
):
    from daecore.memory.action_preflight import (
        MemoryActionIntent,
        MemoryActionRefusal,
        prepare_memory_action,
    )
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.consent import imported_record_is_eligible
    from daecore.memory.correction import CorrectionError
    from daecore.memory.evidence_inspection import (
        StaleEvidenceReference,
        inspect_evidence,
    )
    from daecore.memory.search import MemorySearchHit, search_memory
    from daecore.retrieval.context_composer import prepare_memory_context

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'Revoked native evidence must stop serving before mirror cleanup.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    store = MemoryStore(cfg)
    try:
        record = store.list_records()[0]
        _revoke_consent(source)

        assert search_memory(store, 'revoked native evidence', limit=None) == []
        prefetched = [MemorySearchHit(record=record, score=1.0, reasons=['hybrid=1'],
            memory_revision=store.observe(record.id).memory_revision, read_facts=observed_facts(store, record.id),
        )]
        context = prepare_memory_context(
            hits=prefetched,
        )
        assert context['items'] == []
        assert context['filtered_reasons'] == {'source_consent_revoked': 1}
        assert imported_record_is_eligible(record) is False
        prepared = prepare_memory_action(
            MemoryActionIntent.ANNOTATE,
            store=store,
            target_memory_ids=[record.id],
            content='must not annotate disconnected content',
        )
        assert isinstance(prepared, MemoryActionRefusal)
        assert prepared.code == 'source_disconnected'
        with pytest.raises(CorrectionError, match='disconnected native source'):
            annotate_record(
                store,
                record.id,
                content='must also fail at the commit boundary',
                expected_revisions=reviewed_revisions(store, record.id),
            )
        with pytest.raises(StaleEvidenceReference, match='disconnected native source'):
            inspect_evidence(record.id, store=store)
        assert _browsed(store, 'revoked') == ()
    finally:
        store.close()


def test_consent_reader_requires_explicit_current_key(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    receipt = fake_home / '.daecore' / 'external_imports.json'
    receipt.parent.mkdir(parents=True)
    receipt.write_text(
        json.dumps({
            'schema_version': CONSENT_SCHEMA_VERSION,
            'sources': [{
                'kind': SOURCE_CODEX,
                'source_path': str(fake_home / '.codex' / 'memories'),
                'enabled': True,
            }],
        }),
        encoding='utf-8',
    )

    with pytest.raises(NativeConsentError, match='has no consent_key'):
        consent_state()


def test_concurrent_consent_updates_preserve_every_source(tmp_path, monkeypatch):
    fake_home = _wire_home(monkeypatch, tmp_path)
    claude_memory = fake_home / '.claude' / 'projects' / '-tmp-project' / 'memory'
    claude_memory.mkdir(parents=True)
    (claude_memory / 'user_profile.md').write_text('User context.', encoding='utf-8')
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'memory_summary.md').write_text('Summary.', encoding='utf-8')
    sources = discover_native_memory_sources(fake_home)
    overlap = threading.Barrier(len(sources))

    def _record(source):
        overlap.wait(timeout=5)
        _grant_consent(source)

    with ThreadPoolExecutor(max_workers=len(sources)) as pool:
        list(pool.map(_record, sources))

    state = consent_state()
    assert set(state) == {source.consent_key for source in sources}
    assert list((fake_home / '.daecore').glob('.external_imports.json.*.tmp')) == []


def test_confirm_detected_never_reconnects_a_disconnected_source(
    tmp_path,
    monkeypatch,
):
    """Detaching is an operator decision; sync must not quietly undo it.

    `--confirm-detected` decided "newly detected" against the ENABLED source
    list, so a disconnected source — absent from that list but emphatically not
    undecided — looked new. One global sync then re-consented it and reimported
    every record the operator had just removed.
    """
    from daecore.memory import native_import as ni

    fake_home = _wire_home(monkeypatch, tmp_path)
    root = tmp_path / 'alpha'
    root.mkdir()
    memory = (fake_home / '.claude' / 'projects'
              / _claude_project_dir_name(root) / 'memory')
    memory.mkdir(parents=True)
    (memory / 'feedback_rules.md').write_text('alpha rule.', encoding='utf-8')
    claude = [
        s for s in ni.discover_native_memory_sources(fake_home)
        if s.kind == SOURCE_CLAUDE
    ]
    assert claude, 'fixture must produce a Claude source'
    _grant_consent(*claude)
    for source in claude:
        _revoke_consent(source)

    selected = _select_consented_sources(fake_home)

    assert selected == [], 'a disconnected source must stay disconnected'
    state = memory_consent.consent_state()
    for source in claude:
        assert state[source.consent_key]['enabled'] is False
    contents = {r.content for r in MemoryStore(_config(tmp_path)).list_records()}
    assert not any('alpha rule' in c for c in contents)


def test_sync_never_consents_a_genuinely_new_source(tmp_path, monkeypatch):
    """Catch-up never grants consent; new sources stay unconsented."""

    fake_home = _wire_home(monkeypatch, tmp_path)
    cfg = _config(tmp_path)
    root = cfg.repo_root
    root.mkdir()
    memory = (fake_home / '.claude' / 'projects'
              / _claude_project_dir_name(root) / 'memory')
    memory.mkdir(parents=True)
    (memory / 'feedback_rules.md').write_text('beta rule.', encoding='utf-8')
    assert not memory_consent.consent_state(), 'ledger starts empty'

    selected = _select_consented_sources(fake_home)

    assert selected == []
    assert not memory_consent.consent_state()
    contents = {r.content for r in MemoryStore(cfg).list_records()}
    assert not any('beta rule' in c for c in contents)
