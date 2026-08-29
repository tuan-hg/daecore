"""CLI behavior for `daecore reports inspect` — the `inspect_memory` mirror.

The rendering fidelity of the inspection payload itself is pinned in
tests/memory/test_evidence_inspection.py; these tests cover the CLI seams: reference
parsing, exit codes, the stale-reference failure, and the audit event.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes, inspect_commands
from daecore.evidence_identity import abbreviate
from tests._helpers.evidence_ids import mem_ref


def _args(**overrides):
    base = dict(
        inspect_target=mem_ref('x'),
        memory_id=None,
        format='json',
        include_bodies=False,
        cursor=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


@pytest.fixture
def cli_seams(monkeypatch):
    """Neutralize config/lane/audit seams so tests drive only the CLI logic."""
    monkeypatch.setattr(inspect_commands, '_load_config', lambda _a: SimpleNamespace())
    monkeypatch.setattr(inspect_commands, '_open_lanes', lambda _c: (None, None))
    monkeypatch.setattr(
        inspect_commands, '_write_inspection_audit', lambda *_a, **_kw: None,
    )


def _stub_core(monkeypatch, *, result=None, error=None):
    import daecore.memory.evidence_inspection as core

    calls: dict[str, object] = {}

    def _inspect(reference, **kwargs):
        calls['reference'] = reference
        calls['kwargs'] = kwargs
        if error is not None:
            raise error
        return dict(result)

    monkeypatch.setattr(core, 'inspect_memory', _inspect)
    return calls


def test_direct_reference_routes_through_the_core_as_json(
    monkeypatch, capsys, cli_seams,
):
    calls = _stub_core(
        monkeypatch, result={'reference': mem_ref('x'), 'lane': 'owned_memory'},
    )

    code = inspect_commands.cmd_inspect(
        _args(cursor='issued-token', include_bodies=True),
    )

    assert code == exit_codes.OK
    assert calls['reference'] == mem_ref('x')
    # The CLI threads the issued continuation and the body knob into the
    # shared core instead of paginating or expanding on its own.
    assert calls['kwargs']['cursor'] == 'issued-token'
    assert calls['kwargs']['include_bodies'] is True
    payload = json.loads(capsys.readouterr().out)
    assert payload['reference'] == mem_ref('x')


def test_record_form_uses_the_explicit_memory_id(monkeypatch, capsys, cli_seams):
    calls = _stub_core(
        monkeypatch, result={'reference': mem_ref('9'), 'lane': 'owned_memory'},
    )

    code = inspect_commands.cmd_inspect(
        _args(inspect_target='record', memory_id=mem_ref('9')),
    )

    assert code == exit_codes.OK
    assert calls['reference'] == mem_ref('9')


def test_record_form_without_memory_id_is_a_usage_error(capsys, cli_seams):
    code = inspect_commands.cmd_inspect(_args(inspect_target='record'))

    assert code == exit_codes.USAGE
    assert 'usage: daecore reports inspect record' in capsys.readouterr().err


def test_stale_reference_fails_explicitly_with_a_recall_hint(
    monkeypatch, capsys, cli_seams,
):
    from daecore.memory.evidence_inspection import StaleEvidenceReference

    _stub_core(
        monkeypatch,
        error=StaleEvidenceReference('no current occurrence for chunk c-old'),
    )

    code = inspect_commands.cmd_inspect(_args(inspect_target='c-old'))

    err = capsys.readouterr().err
    assert code == exit_codes.FAILED
    assert 'stale or unknown evidence reference' in err
    assert 'daecore search' in err, 'the fix is a fresh recall, never retargeting'


@pytest.mark.usefixtures('canonical_store_authority')
def test_owned_record_inspection_end_to_end_markdown(monkeypatch, capsys, tmp_path):
    from daecore.memory.correction import annotate_record
    from daecore.memory.store import MemoryStore

    store = MemoryStore(tmp_path / 'store')
    record = store.remember('Rollback uses the previous generation pointer.').record
    annotation = annotate_record(
        store,
        record.id,
        content='Verified against the recovery implementation.',
        evidence_refs=[record.id],
        runtime='codex',
        now=datetime(2026, 8, 29, 12, tzinfo=UTC),
    )
    annotated_event = next(
        event for event in store.list_events() if event.reason == 'annotation added'
    )
    config = SimpleNamespace(memory_root=str(tmp_path / 'home' / 'memory'))
    monkeypatch.setattr(inspect_commands, '_load_config', lambda _a: config)
    # cmd_inspect owns closing the handles it is given.
    monkeypatch.setattr(inspect_commands, '_open_lanes', lambda _c: (store, None))

    code = inspect_commands.cmd_inspect(
        _args(inspect_target=record.id, format='markdown'),
    )

    out = capsys.readouterr().out
    assert code == exit_codes.OK
    assert f'# Evidence: {abbreviate(record.id)}' in out
    assert 'lane: `owned_memory`' in out
    # The lifecycle block shows the derived state AND the event it rests on,
    # so an operator can check the derivation instead of taking it on faith.
    assert '- tier: `short` (mode=`auto`)' in out
    assert '- attention: `active`' in out
    assert '- basis event: `created` at' in out
    assert '- policy: `owned-lifecycle`' in out
    assert 'Rollback uses the previous generation pointer.' in out
    assert '## Annotations' in out
    assert '`2026-08-29T12:00:00Z` by `codex`' in out
    assert 'Verified against the recovery implementation.' in out
    assert abbreviate(annotated_event.event_id) in out
    assert abbreviate(annotation['target_id']) in out
    assert '- evidence:' in out
    # The operator audit event validated against the vocabulary and landed.
    audit = tmp_path / 'home' / 'audit.jsonl'
    assert f'- audit_log: `{audit}`' in out
    assert record.id in audit.read_text(encoding='utf-8')
