"""Doctor coverage for filesystem virtualization risk."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor import checks  # noqa: E402
from daecore.doctor.signals import DoctorFinding  # noqa: E402
from daecore.setup.fs_probe import FsVirtualizationFinding  # noqa: E402


def test_fs_virtualization_ok_when_home_is_local_and_no_ack(monkeypatch):
    monkeypatch.setattr(checks, 'probe_daecore_home', lambda: None)
    monkeypatch.setattr(checks, 'read_virtualization_ack', lambda: None)

    assert checks._check_fs_virtualization() == DoctorFinding(
        'fs-virtualization',
        'OK',
        'Daecore home is not under a known virtualized filesystem.',
    )


def test_fs_virtualization_fails_when_home_is_virtualized_without_ack(monkeypatch, tmp_path):
    finding = FsVirtualizationFinding(
        kind='onedrive-cldflt',
        path=tmp_path / 'OneDrive' / '.daecore',
        detail='OneDrive-backed path',
        action_hint='Move DAECORE_HOME to a local-only path.',
    )
    monkeypatch.setattr(checks, 'probe_daecore_home', lambda: finding)
    monkeypatch.setattr(checks, 'read_virtualization_ack', lambda: None)

    _finding_1 = checks._check_fs_virtualization()
    name, status, message = _finding_1.name, _finding_1.status, _finding_1.message
    assert name == 'fs-virtualization'
    assert status == 'FAIL'
    assert 'virtualized filesystem' in message
    assert '--force-virtualized-fs' in message


def test_fs_virtualization_ack_warns_forever(monkeypatch, tmp_path):
    ack = {
        'fs_virtualization_acknowledged': True,
        'kind': 'dropbox-fs',
        'path': str(tmp_path / 'Dropbox' / '.daecore'),
        'action_hint': 'Move DAECORE_HOME to a local-only path.',
    }
    monkeypatch.setattr(checks, 'probe_daecore_home', lambda: None)
    monkeypatch.setattr(checks, 'read_virtualization_ack', lambda: ack)

    _finding_2 = checks._check_fs_virtualization()
    name, status, message = _finding_2.name, _finding_2.status, _finding_2.message
    assert name == 'fs-virtualization'
    assert status == 'WARN'
    assert 'fs_virtualization_acknowledged' in message
    assert 'dropbox-fs' in message
