"""Doctor coverage for filesystem virtualization risk."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from daecore.doctor.checks import runtime as checks  # noqa: E402
from daecore.doctor.signals import DoctorFinding  # noqa: E402
from daecore.storage.fs_safety import FsSafetyVerdict  # noqa: E402


def test_fs_virtualization_ok_when_home_is_local_and_no_ack(monkeypatch, tmp_path):
    verdict = FsSafetyVerdict('safe', 'ok', 'local filesystem', tmp_path, False)
    monkeypatch.setattr(checks, 'probe_path_safety', lambda _path: verdict)
    monkeypatch.setattr(checks, 'read_virtualization_ack', lambda: None)

    assert checks._check_fs_virtualization(None) == DoctorFinding(
        'fs-virtualization',
        'OK',
        'memory store is on a safe local filesystem',
        detail=(
            f'Filesystem safety rule=ok; final_path={tmp_path}; '
            'override_ack=not applicable. local filesystem'
        ),
    )


def test_fs_virtualization_fails_when_home_is_virtualized_without_ack(monkeypatch, tmp_path):
    virtualized_home = tmp_path / 'OneDrive' / '.daecore'
    verdict = FsSafetyVerdict(
        'unsafe',
        'name-advisory',
        'OneDrive-backed path',
        virtualized_home,
        True,
    )
    monkeypatch.setattr(checks, 'probe_path_safety', lambda _path: verdict)
    monkeypatch.setattr(checks, 'read_virtualization_ack', lambda: None)

    _finding_1 = checks._check_fs_virtualization(None)
    name, status, message = _finding_1.name, _finding_1.status, _finding_1.message
    assert name == 'fs-virtualization'
    assert status == 'FAIL'
    assert 'rule=name-advisory' in message
    assert f'final_path={virtualized_home}' in message
    assert 'override_ack=available but not present' in message
    assert '--force-virtualized-fs' in message


def test_fs_virtualization_ack_warns_forever(monkeypatch, tmp_path):
    ack = {
        'fs_virtualization_acknowledged': True,
        'kind': 'dropbox-fs',
        'path': str(tmp_path / 'Dropbox' / '.daecore'),
        'action_hint': 'Move DAECORE_HOME to a local-only path.',
    }
    virtualized_home = tmp_path / 'Dropbox' / '.daecore'
    verdict = FsSafetyVerdict(
        'unsafe',
        'name-advisory',
        'Dropbox-backed path',
        virtualized_home,
        True,
    )
    monkeypatch.setattr(checks, 'probe_path_safety', lambda _path: verdict)
    monkeypatch.setattr(checks, 'read_virtualization_ack', lambda: ack)

    _finding_2 = checks._check_fs_virtualization(None)
    name, status, message = _finding_2.name, _finding_2.status, _finding_2.message
    assert name == 'fs-virtualization'
    assert status == 'WARN'
    assert 'fs_virtualization_acknowledged' in message
    assert 'rule=name-advisory' in message
    assert 'override_ack=applies and is present' in message
    assert 'dropbox-fs' in message


def test_fs_virtualization_hard_rule_fails_even_with_ack(monkeypatch, tmp_path):
    verdict = FsSafetyVerdict(
        'unsafe',
        'drive-remote',
        'remote drive',
        tmp_path,
        False,
    )
    monkeypatch.setattr(checks, 'probe_path_safety', lambda _path: verdict)
    monkeypatch.setattr(
        checks,
        'read_virtualization_ack',
        lambda: {'fs_virtualization_acknowledged': True},
    )

    finding = checks._check_fs_virtualization(None)

    assert finding.status == 'FAIL'
    assert 'rule=drive-remote' in finding.message
    assert 'override_ack=does not apply' in finding.message


def test_fs_virtualization_retired_marker_has_restore_hint(monkeypatch, tmp_path):
    verdict = FsSafetyVerdict(
        'unsafe',
        'retired-marker',
        'retained relocate backup',
        tmp_path,
        False,
    )
    monkeypatch.setattr(checks, 'probe_path_safety', lambda _path: verdict)
    monkeypatch.setattr(checks, 'read_virtualization_ack', lambda: None)

    finding = checks._check_fs_virtualization(None)

    assert finding.status == 'FAIL'
    assert 'rule=retired-marker' in finding.message
    assert 'restore or adopt' in finding.message


def test_fs_virtualization_probes_effective_relocated_store_home(monkeypatch, tmp_path):
    system_home = tmp_path / 'system-home'
    relocated_home = tmp_path / 'relocated-store'
    config = SimpleNamespace(memory_root=relocated_home / 'memory')
    probed: list[Path] = []
    verdict = FsSafetyVerdict(
        'unsafe',
        'drive-remote',
        'remote drive',
        relocated_home,
        False,
    )

    safe = FsSafetyVerdict('safe', 'ok', 'local', system_home, False)

    def probe(path):
        probed.append(path)
        return verdict if path == relocated_home else safe

    monkeypatch.setattr(checks, 'probe_path_safety', probe)
    monkeypatch.setattr(checks, 'read_virtualization_ack', lambda: None)
    monkeypatch.setattr('daecore.paths.home', lambda: system_home)

    finding = checks._check_fs_virtualization(config)

    assert probed == [system_home, relocated_home]
    assert finding.status == 'FAIL'
    assert 'rule=drive-remote' in finding.message


def test_fs_virtualization_fails_when_system_home_is_unsafe_after_relocation(
    monkeypatch,
    tmp_path,
):
    system_home = tmp_path / 'unsafe-system'
    relocated_home = tmp_path / 'safe-store'
    config = SimpleNamespace(memory_root=relocated_home / 'memory')
    probed = []

    def probe(path):
        probed.append(path)
        if path == system_home:
            return FsSafetyVerdict(
                'unsafe', 'cloud-tag', 'cloud-backed system home', path, False,
            )
        return FsSafetyVerdict('safe', 'ok', 'local store home', path, False)

    monkeypatch.setattr(checks, 'probe_path_safety', probe)
    monkeypatch.setattr(checks, 'read_virtualization_ack', lambda: None)
    monkeypatch.setattr('daecore.paths.home', lambda: system_home)

    finding = checks._check_fs_virtualization(config)

    assert probed == [system_home, relocated_home]
    assert finding.status == 'FAIL'
    assert 'system_home' in finding.message
    assert 'rule=cloud-tag' in finding.message


def test_safe_run_check_degrades_fs_refusal_without_crash_label():
    from daecore.doctor import safe_run_check
    from daecore.storage.fs_safety import StoreFsUnsafeError

    def _check_store_reader():
        raise StoreFsUnsafeError('rule=cloud-tag; relocate first')

    finding = safe_run_check(_check_store_reader)

    assert finding.status == 'SKIP'
    assert 'cloud-tag' in finding.message
    assert 'fs-virtualization' in finding.message
    assert 'check crashed' not in finding.message
