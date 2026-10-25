"""Unapproved relocation destinations cannot require unbounded metadata reads."""
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon.relocation_state import (
    RELOCATION_MARKER_NAME,
    RELOCATION_METADATA_MAX_BYTES,
    RelocationStateError,
    read_relocation_marker,
)


def test_large_profile_backup_round_trips_with_private_custody(tmp_path, monkeypatch):
    from daecore import home_activation
    from daecore.daemon.relocation_copy import (
        read_source_backup,
        relocation_record_path,
        reserve_source_backup,
        seal_source_backup,
    )
    from daecore.private_files import control_descriptor, create_private_directory

    # Exercise the POSIX format on either test host without changing global os.
    monkeypatch.setattr(home_activation, 'os', SimpleNamespace(name='posix'))
    monkeypatch.setattr(Path, 'home', classmethod(lambda _cls: tmp_path))
    body = b'# original profile\n' * 100000
    preimages = tuple(home_activation.ActivationPreimage(
        tmp_path / name, True, hashlib.sha256(body).hexdigest(), body,
    ) for name in ('.bashrc', '.zshrc'))
    source, target = [tmp_path / name for name in ('source', 'target')]
    plan = home_activation.ActivationPlan(True, True, None, str(target),
        tuple(str(item.path) for item in preimages), 'profile activation', preimages)
    create_private_directory(source)
    journal_id = 'a' * 32
    reserve_source_backup(source, target, journal_id=journal_id, activation=plan)
    seal_source_backup(source, journal_id=journal_id)
    marker = relocation_record_path(journal_id) / 'payload'
    with control_descriptor(marker, private=True):
        pass
    assert marker.stat().st_size > RELOCATION_METADATA_MAX_BYTES
    record = read_source_backup(source)
    restored = home_activation.activation_plan_from_payload(record['activation'], target=target)
    assert restored.preimages == plan.preimages


def test_backup_writer_refuses_unrecoverable_metadata_before_publication(tmp_path, monkeypatch):
    from daecore.daemon import relocation_copy
    from daecore.private_files import create_private_directory

    backup = tmp_path / 'backup'
    create_private_directory(backup)
    monkeypatch.setattr(relocation_copy, 'RELOCATION_BACKUP_METADATA_MAX_BYTES', 100)
    with pytest.raises(RelocationStateError, match='metadata budget'):
        relocation_copy.reserve_source_backup(backup, tmp_path / 'target', journal_id='b' * 32, activation=None)
    assert list(backup.iterdir()) == []


def test_oversized_destination_marker_is_refused_before_reading(tmp_path, monkeypatch):
    marker = tmp_path / RELOCATION_MARKER_NAME
    with marker.open('wb') as stream:
        stream.truncate(RELOCATION_METADATA_MAX_BYTES + 1)
    monkeypatch.setattr(os, 'read', lambda *_: pytest.fail('oversized marker reached read'))
    with pytest.raises(RelocationStateError, match='byte limit'):
        read_relocation_marker(tmp_path)


@pytest.mark.parametrize('payload', [b'[' * 50000 + b']' * 50000, b'{"n":' + b'9' * 5000 + b'}'],
                         ids=['excessive-depth', 'overlong-integer'])
def test_deep_or_overlong_numeric_metadata_is_a_typed_refusal(tmp_path, payload):
    (tmp_path / RELOCATION_MARKER_NAME).write_bytes(payload)
    with pytest.raises(RelocationStateError, match='valid JSON'):
        read_relocation_marker(tmp_path)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX FIFO')
def test_fifo_marker_is_refused_without_waiting_for_a_writer(tmp_path):
    os.mkfifo(tmp_path / RELOCATION_MARKER_NAME)
    with pytest.raises(RelocationStateError, match='regular file'):
        read_relocation_marker(tmp_path)
