"""Hidden exact-reference tier recovery control."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes
from daecore.cli.memory_commands.verbs import cmd_memory_tier
from daecore.memory.records.lifecycle import TierMode
from tests._helpers.evidence_ids import corp_ref, imp_ref
from tests._helpers.records import make_record


def test_tier_refuses_an_abbreviation_before_opening_the_store(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        'daecore.cli.memory_commands.verbs._memory_store',
        lambda _args: (_ for _ in ()).throw(AssertionError('store opened')),
    )

    code = cmd_memory_tier(
        SimpleNamespace(id='mem_abcdef123456', mode='long', json=True),
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload['ok'] is False
    assert payload['code'] == 'tier.invalid_reference'


@pytest.mark.parametrize('reference', [imp_ref('imported'), corp_ref('corpus')])
def test_tier_refuses_source_owned_references_before_opening_the_store(
    reference, monkeypatch, capsys,
) -> None:
    monkeypatch.setattr(
        'daecore.cli.memory_commands.verbs._memory_store',
        lambda _args: (_ for _ in ()).throw(AssertionError('store opened')),
    )

    code = cmd_memory_tier(
        SimpleNamespace(id=reference, mode='long', json=True),
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload['ok'] is False
    assert payload['code'] == 'tier.invalid_reference'


def test_tier_passes_the_exact_reference_and_emits_one_stable_result(
    monkeypatch, capsys,
) -> None:
    record = make_record('exact tier target')
    record.tier_mode = TierMode.PINNED_LONG
    calls = []

    class Store:
        def set_tier_mode(self, reference, mode):
            calls.append((reference, mode))
            return record

        def close(self):
            pass

    monkeypatch.setattr(
        'daecore.cli.memory_commands.verbs._memory_store',
        lambda _args: Store(),
    )

    code = cmd_memory_tier(
        SimpleNamespace(id=record.id, mode='long', json=True),
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.OK
    assert calls == [(record.id, TierMode.PINNED_LONG)]
    assert payload == {
        'attention': 'active',
        'effective_tier': 'long',
        'memory_id': record.id,
        'ok': True,
        'schema_version': 1,
        'tier_mode': 'pinned_long',
    }


def test_tier_store_open_failure_is_one_contracted_json_error(
    monkeypatch, capsys,
) -> None:
    record = make_record('exact unavailable tier target')
    monkeypatch.setattr(
        'daecore.cli.memory_commands.verbs._memory_store',
        lambda _args: (_ for _ in ()).throw(RuntimeError('store open failed')),
    )

    code = cmd_memory_tier(
        SimpleNamespace(id=record.id, mode='auto', json=True),
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert code == exit_codes.FAILED
    assert payload['ok'] is False
    assert payload['code'] == 'tier.failed'
    assert 'store open failed' in payload['error']
    assert 'Traceback' not in captured.out + captured.err


@pytest.mark.parametrize('json_mode', [False, True])
def test_tier_store_access_contention_is_a_typed_busy_failure(
    json_mode, monkeypatch, capsys,
) -> None:
    from daecore.memory.canonical.access_lock import StoreAccessBusyError

    record = make_record('exact busy tier target')

    class Store:
        def set_tier_mode(self, _reference, _mode):
            raise StoreAccessBusyError('replacement owns the store lease')

        def close(self):
            pass

    monkeypatch.setattr(
        'daecore.cli.memory_commands.verbs._memory_store',
        lambda _args: Store(),
    )

    code = cmd_memory_tier(
        SimpleNamespace(id=record.id, mode='auto', json=json_mode),
    )
    captured = capsys.readouterr()

    assert code == exit_codes.FAILED
    assert 'Traceback' not in captured.out + captured.err
    if json_mode:
        assert json.loads(captured.out)['code'] == 'tier.store_busy'
    else:
        assert 'memory store busy' in captured.err


@pytest.mark.parametrize('json_mode', [False, True])
def test_tier_store_write_failure_stays_inside_the_typed_boundary(
    json_mode, monkeypatch, capsys,
) -> None:
    from daecore.memory.store import MemoryStoreWriteError

    record = make_record('exact tier target with failed persistence')

    class Store:
        def set_tier_mode(self, _reference, _mode):
            raise MemoryStoreWriteError('durable tier commit failed')

        def close(self):
            pass

    monkeypatch.setattr(
        'daecore.cli.memory_commands.verbs._memory_store',
        lambda _args: Store(),
    )

    code = cmd_memory_tier(
        SimpleNamespace(id=record.id, mode='auto', json=json_mode),
    )
    captured = capsys.readouterr()

    assert code == exit_codes.FAILED
    assert 'Traceback' not in captured.out + captured.err
    if json_mode:
        assert json.loads(captured.out)['code'] == 'tier.store_io_failed'
    else:
        assert 'memory store I/O failed' in captured.err


def test_tier_close_failure_after_commit_remains_a_typed_success(
    monkeypatch, capsys,
) -> None:
    record = make_record('tier target with close failure')
    record.tier_mode = TierMode.PINNED_LONG

    class Store:
        def set_tier_mode(self, _reference, _mode):
            return record

        def close(self):
            raise OSError('close failed after commit')

    monkeypatch.setattr(
        'daecore.cli.memory_commands.verbs._memory_store',
        lambda _args: Store(),
    )

    code = cmd_memory_tier(
        SimpleNamespace(id=record.id, mode='long', json=True),
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.OK
    assert payload['ok'] is True
    assert payload['memory_id'] == record.id
    assert payload['warnings'] == ['store_close_failed_after_commit']
