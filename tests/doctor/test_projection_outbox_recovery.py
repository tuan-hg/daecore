"""Projection-outbox advice follows the index that is serving now."""
from types import SimpleNamespace

import pytest

from daecore.doctor.checks import encryption
from tests.doctor.test_projection_outbox_health import _check, _obligation


@pytest.mark.parametrize(('stored', 'expected'), [('current', True), ('old', False)])
def test_served_schema_probe_compares_live_index_metadata(
    monkeypatch, tmp_path, stored, expected,
) -> None:
    from daecore import storage
    from daecore.storage import index_generations

    closed = []
    conn = SimpleNamespace(close=lambda: closed.append(True))
    monkeypatch.setattr(index_generations, 'resolve_index_path', lambda path: path)
    monkeypatch.setattr(storage, 'open_db_readonly', lambda _path: conn)
    monkeypatch.setattr(
        storage,
        'get_meta',
        lambda _conn, _key: (
            str(storage.SCHEMA_VERSION) if stored == 'current' else '0'
        ),
    )

    result = encryption._served_index_schema_current(
        SimpleNamespace(index_path=tmp_path / 'index.db'),
    )

    assert result is expected
    assert closed == [True]


def test_capped_work_on_current_index_names_record_recovery(monkeypatch) -> None:
    monkeypatch.setattr(
        encryption, '_served_index_schema_current', lambda _config: True,
    )
    finding = _check(monkeypatch, [
        _obligation(
            attempts=5,
            last_error='table chunks has no column named geometry_version',
        ),
    ])

    assert finding.status == 'ACTIVATION'
    assert '`daecore refresh --all`' not in finding.message
    assert '`daecore restart`' not in finding.message
    assert 'supersede or forget' in finding.message
    assert 'already current' in finding.message


def test_outdated_index_prescribes_rebuild_without_error_text(monkeypatch) -> None:
    monkeypatch.setattr(
        encryption, '_served_index_schema_current', lambda _config: False,
    )
    finding = _check(monkeypatch, [_obligation(age_minutes=10)])

    assert finding.status == 'ACTIVATION'
    assert '`daecore refresh --all`' in finding.message
    assert 'older than this runtime' in finding.message


def test_unknown_index_state_names_the_missing_proof(monkeypatch) -> None:
    monkeypatch.setattr(
        encryption, '_served_index_schema_current', lambda _config: None,
    )
    finding = _check(monkeypatch, [_obligation(age_minutes=10)])

    assert finding.status == 'ACTIVATION'
    assert 'could not verify the serving index version' in finding.message
    assert '`daecore refresh --all`' in finding.message
    assert 'Resolve the reported error' not in finding.message


def test_current_index_with_uncapped_work_will_retry_automatically(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        encryption, '_served_index_schema_current', lambda _config: True,
    )
    finding = _check(monkeypatch, [
        _obligation(
            age_minutes=10,
            last_error='table chunks has no column named geometry_version',
        ),
    ])

    assert finding.status == 'ACTIVATION'
    assert 'background worker will retry automatically' in finding.message
    assert '`daecore refresh --all`' not in finding.message
    assert 'supersede or forget' not in finding.message
