"""Removing one source's imported memories deletes exactly what was reviewed."""
from __future__ import annotations

import json

import pytest

from daecore.memory.canonical.record_holds import PayloadFailure, create_hold
from daecore.memory.consent import (
    consent_state,
)
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
    native_mirror_record_ids,
    remove_native_mirror,
)
from daecore.memory.native_providers import SOURCE_CLAUDE, SOURCE_CODEX
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.native_import import (
    _config,
    _grant_consent,
    _revoke_consent,
    _select_consented_sources,
    _wire_home,
)

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_native_mirror_ids_are_read_only_before_store_provisioning(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'memory_summary.md').write_text('Summary.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)

    record_ids = native_mirror_record_ids(_config(tmp_path), 'imported:codex')

    assert record_ids == ()
    assert list((fake_home / '.daecore').rglob('store.enc')) == []


def test_native_mirror_removal_deletes_only_the_reviewed_source(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    claude_memory = fake_home / '.claude' / 'projects' / '-tmp-project' / 'memory'
    claude_memory.mkdir(parents=True)
    (claude_memory / 'feedback_rules.md').write_text(
        'Claude-specific durable rule.',
        encoding='utf-8',
    )
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'Codex-specific durable note.',
        encoding='utf-8',
    )
    sources = discover_native_memory_sources(fake_home)
    _grant_consent(*sources)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, sources)
    before = MemoryStore(cfg)
    codex_ids = {
        record.id
        for record in before.list_records(include_inactive=True)
        if record.origin_subtype == SOURCE_CODEX
    }
    claude_ids = {
        record.id
        for record in before.list_records(include_inactive=True)
        if record.origin_subtype == SOURCE_CLAUDE
    }
    before.close()

    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    _revoke_consent(
        next(source for source in sources if source.kind == SOURCE_CODEX)
    )
    deleted = remove_native_mirror(cfg, 'imported:codex', record_ids)

    after = MemoryStore(cfg)
    records = after.list_records(include_inactive=True)
    events = after.list_events()
    obligations = after.database.pending_projection()
    after.close()
    assert deleted == len(codex_ids) == len(record_ids)
    assert {record.id for record in records} == claude_ids
    assert all(event.record_id not in codex_ids for event in events)
    assert {
        obligation.record_id
        for obligation in obligations
        if obligation.op == 'delete'
    } == codex_ids
    assert consent_state()['imported:codex']['enabled'] is False
    assert consent_state()['imported:claude-code:-tmp-project']['enabled'] is True

    selected = _select_consented_sources(fake_home)
    sync_report = import_native_memory_sources(cfg, selected)
    assert sync_report.records_imported == 0
    assert {
        record.id
        for record in MemoryStore(cfg).list_records(include_inactive=True)
    } == claude_ids


def test_revoked_source_cannot_repopulate_a_reviewed_native_mirror(
    tmp_path,
    monkeypatch,
):
    """A late importer cannot recreate rows after disconnect revokes consent."""
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    source_file = codex_memory / 'MEMORY.md'
    source_file.write_text('# Notes\n\n## One\nInitial note.', encoding='utf-8')
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    _revoke_consent(source)

    (codex_memory / 'memory_summary.md').write_text(
        'A second imported record arrived after the preview.',
        encoding='utf-8',
    )
    changed_source = discover_native_memory_sources(fake_home)[0]
    late = import_native_memory_sources(cfg, [changed_source])

    assert late.records_imported == 0
    assert late.errors == ['imported:codex: native source is not connected']
    assert native_mirror_record_ids(cfg, 'imported:codex') == record_ids
    assert remove_native_mirror(cfg, 'imported:codex', record_ids) == len(record_ids)
    with pytest.raises(ValueError, match='changed after removal planning'):
        remove_native_mirror(cfg, 'imported:codex', record_ids)

    assert consent_state()['imported:codex']['enabled'] is False
    assert MemoryStore(cfg).list_records(include_inactive=True) == []


def test_mirror_removal_refuses_when_consent_state_disappears(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'A mirror that still requires consent authority.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    (fake_home / '.daecore' / 'external_imports.json').unlink()

    with pytest.raises(ValueError, match='changed after removal planning'):
        remove_native_mirror(cfg, 'imported:codex', record_ids)

    assert native_mirror_record_ids(cfg, 'imported:codex') == record_ids


def test_native_mirror_removal_includes_a_held_imported_record(
    tmp_path,
    monkeypatch,
):
    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'memory_summary.md').write_text(
        'A mirrored record that will be held.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(fake_home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    store = MemoryStore(cfg)
    record = store.list_records(include_inactive=True)[0]
    conn = store.database._connection()
    raw = conn.execute(
        'SELECT payload FROM records WHERE id = ?',
        (record.id,),
    ).fetchone()['payload']
    payload = json.loads(raw)
    payload['schema_version'] = -1
    held_payload = json.dumps(payload, sort_keys=True)
    conn.execute(
        'UPDATE records SET payload = ? WHERE id = ?',
        (held_payload, record.id),
    )
    assert create_hold(
        conn,
        record_id=record.id,
        raw_payload=held_payload,
        failure=PayloadFailure('payload_schema_invalid', -1),
        current_runtime_identity='native-mirror-test',
    )
    conn.commit()
    store.close()

    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    assert record_ids == (record.id,)
    _revoke_consent(source)

    assert remove_native_mirror(cfg, 'imported:codex', record_ids) == 1
    after = MemoryStore(cfg)
    assert after.database._connection().execute(
        'SELECT COUNT(*) FROM records WHERE id = ?',
        (record.id,),
    ).fetchone()[0] == 0
    assert after.database._connection().execute(
        'SELECT COUNT(*) FROM record_holds WHERE record_id = ?',
        (record.id,),
    ).fetchone()[0] == 0
    after.close()


def test_native_mirror_removal_scrubs_owned_citations_of_the_removed_records(
    tmp_path,
    monkeypatch,
):
    """Disconnect revokes the source's text everywhere: a citation to a removed
    mirror record goes with its quote, on the body, in notes, in correction
    reasons and inside the immutable history, exactly as erasure does."""
    from daecore.memory.canonical.retry_outcomes import MutationInvocation
    from daecore.memory.correction import supersede_record
    from daecore.memory.records.citations import CitationInput
    from daecore.transfer.members import MEMBER_RECORD, MemberValidator

    fake_home = _wire_home(monkeypatch, tmp_path)
    codex_memory = fake_home / '.codex' / 'memories'
    codex_memory.mkdir(parents=True)
    (codex_memory / 'MEMORY.md').write_text(
        'The staging cluster uses port 3001.',
        encoding='utf-8',
    )
    sources = discover_native_memory_sources(fake_home)
    _grant_consent(*sources)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, sources)

    store = MemoryStore(cfg)
    (imported,) = [
        record for record in store.list_records(include_inactive=True)
        if record.origin_subtype == SOURCE_CODEX
    ]
    # A quote is placed in the note file, which holds the words but not the
    # title line the parser puts before them.
    quote = 'The staging cluster uses port 3001.'
    request = {'content': 'Our deployment notes agree with the mirrored host note.'}
    with MutationInvocation(store, 'remember', request) as invocation:
        citing = store.remember(
            request['content'], citations=(CitationInput(imported.id, target_quote=quote),),
        ).record
        invocation.complete({'tool': 'remember', 'outcome': 'created', 'ok': True,
                             'duration_ms': 0.0, 'id': citing.id}, [citing.id])
    stale = store.remember('The old interval was five seconds.').record
    supersede_record(
        store, stale.id, CorrectionRequest(
            reason='corrected against the host note', expected_revisions=reviewed_revisions(store, stale.id),
        ),
    )
    assert store.get(citing.id).citations
    store.close()

    record_ids = native_mirror_record_ids(cfg, 'imported:codex')
    _revoke_consent(next(source for source in sources if source.kind == SOURCE_CODEX))
    assert remove_native_mirror(cfg, 'imported:codex', record_ids) == 1

    after = MemoryStore(cfg)
    owned = after.get(citing.id)
    events = after.list_events()
    with MutationInvocation(after, 'remember', request) as replay:
        assert replay.replay['outcome'] == 'created' and replay.availability == 'unavailable'
        assert 'id' not in replay.replay
    assert after.database._connection().execute('SELECT result_json FROM mutation_invocations').fetchone()[0] is None
    assert after.database._connection().execute('SELECT count(*) FROM mutation_invocation_references').fetchone()[0] == 0
    after.close()
    assert owned.citations == []
    # The locators into the note file go with their entries.
    for revoked in (imported.id, quote, 'MEMORY.md'):
        assert revoked not in repr(owned.to_dict())
        for event in events:
            assert revoked not in repr(event.to_dict()), event.to_dict()
    for event in events:
        assert event.record_id != imported.id
    MemberValidator().observe(MEMBER_RECORD, owned.to_dict())
