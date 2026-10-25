"""Filesystem-safety verdicts without touching real network or reparse paths."""
from __future__ import annotations

import ctypes
import json
import os
import stat
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest


def _configure_safe_windows(monkeypatch, fs_safety) -> None:
    # Replace this owner's OS collaborator, not the process-wide os.name.
    monkeypatch.setattr(fs_safety, 'os', SimpleNamespace(**{
        **vars(os), 'name': 'nt',
        'stat': lambda _path, **_kwargs: SimpleNamespace(st_file_attributes=0, st_reparse_tag=0),
    }))
    monkeypatch.setattr(ctypes, 'windll', SimpleNamespace(
        kernel32=SimpleNamespace(GetDriveTypeW=lambda _root: 3),
    ), raising=False)


def _configure_posix(monkeypatch, fs_safety, platform) -> None:
    monkeypatch.setattr(fs_safety, 'os', SimpleNamespace(**{**vars(os), 'name': 'posix'}))
    monkeypatch.setattr(fs_safety, 'sys', SimpleNamespace(platform=platform))


def _fake_mounts(*lines: str) -> str:
    return '\n'.join(lines) + '\n'


@pytest.fixture(autouse=True)
def _clear_fs_safety_cache():
    from daecore.storage.database import fs_safety

    fs_safety.clear_cache()
    yield
    fs_safety.clear_cache()


def test_unc_final_is_hard_unsafe(monkeypatch):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    resolve = Path.resolve
    monkeypatch.setattr(
        Path, 'resolve',
        lambda path, *args, **kwargs: (Path(r'\\server\share\.daecore')
                                     if path == Path('ignored') else resolve(path, *args, **kwargs)),
    )
    monkeypatch.setattr(
        fs_safety,
        'is_retired',
        lambda _path: pytest.fail('UNC hard denial must precede marker reads'),
    )

    verdict = fs_safety.probe_path_safety(Path('ignored'))

    assert verdict.status == 'unsafe'
    assert verdict.rule == 'unc'
    assert verdict.overridable is False


def test_remote_drive_is_hard_unsafe(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    monkeypatch.setattr(ctypes.windll.kernel32, 'GetDriveTypeW', lambda _root: 4)

    verdict = fs_safety.probe_path_safety(tmp_path)

    assert verdict.status == 'unsafe'
    assert verdict.rule == 'drive-remote'
    assert verdict.overridable is False


def test_missing_drive_root_is_indeterminate(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    monkeypatch.setattr(ctypes.windll.kernel32, 'GetDriveTypeW', lambda _root: 1)

    verdict = fs_safety.probe_path_safety(tmp_path)

    assert verdict.status == 'indeterminate'
    assert verdict.rule == 'resolve-failed'


@pytest.mark.parametrize(
    ('tag', 'rule'),
    [
        (0x9000001A, 'cloud-tag'),
        (0x9000101A, 'cloud-tag'),
        (0x9000001C, 'projfs-tag'),
        (0x8000001E, 'storage-sync-tag'),
    ],
)
def test_cloud_backed_reparse_tag_on_ancestor_is_hard_unsafe(
    monkeypatch,
    tmp_path,
    tag,
    rule,
):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    tagged = tmp_path / 'provider-root'
    final = tagged / 'nested' / '.daecore'
    final.mkdir(parents=True)

    def fake_stat(path, **_kwargs):
        if path == tagged:
            return SimpleNamespace(
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                st_reparse_tag=tag,
            )
        return SimpleNamespace(st_file_attributes=0, st_reparse_tag=0)

    monkeypatch.setattr(fs_safety.os, 'stat', fake_stat)

    verdict = fs_safety.probe_path_safety(final)

    assert verdict.status == 'unsafe'
    assert verdict.rule == rule
    assert verdict.overridable is False


@pytest.mark.parametrize('tag', [0xA0000003, 0xA000000C])
def test_structural_reparse_tag_is_not_denied(monkeypatch, tmp_path, tag):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    final = tmp_path / 'local' / '.daecore'
    final.mkdir(parents=True)

    monkeypatch.setattr(
        fs_safety.os,
        'stat',
        lambda _path, **_kwargs: SimpleNamespace(
            st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
            st_reparse_tag=tag,
        ),
    )

    verdict = fs_safety.probe_path_safety(final)

    assert verdict.status == 'safe'
    assert verdict.rule == 'ok'


def test_unknown_reparse_tag_is_indeterminate_and_refused(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    final = tmp_path / '.daecore'
    final.mkdir()
    monkeypatch.setattr(
        fs_safety.os,
        'stat',
        lambda _path, **_kwargs: SimpleNamespace(
            st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
            st_reparse_tag=0x80000042,
        ),
    )

    verdict = fs_safety.probe_path_safety(final)

    assert verdict.status == 'indeterminate'
    assert verdict.rule == 'unknown-reparse-tag'
    with pytest.raises(fs_safety.StoreFsUnsafeError, match='unknown-reparse-tag'):
        fs_safety.ensure_active_store_fs(final)


def test_name_advisory_is_the_only_overridable_verdict(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    final = tmp_path / 'OneDrive - Example' / '.daecore'

    verdict = fs_safety.probe_path_safety(final)

    assert verdict.status == 'unsafe'
    assert verdict.rule == 'name-advisory'
    assert verdict.overridable is True
    with pytest.raises(fs_safety.StoreFsUnsafeError, match='name-advisory'):
        fs_safety.ensure_active_store_fs(final)
    fs_safety.ensure_active_store_fs(final, ack_present=True)


def test_retired_marker_refuses_active_use(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    marker = fs_safety.retired_marker_path(tmp_path)
    marker.write_text(
        json.dumps({'retired': True, 'reason': 'relocate-backup'}),
        encoding='utf-8',
    )

    verdict = fs_safety.probe_path_safety(tmp_path)

    assert verdict.status == 'unsafe'
    assert verdict.rule == 'retired-marker'
    with pytest.raises(fs_safety.StoreFsUnsafeError, match='retired-marker') as exc_info:
        fs_safety.ensure_active_store_fs(tmp_path)
    assert 'retained backup copy' in str(exc_info.value)


def test_probe_memo_skips_drive_and_stat_probes_on_second_call(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    calls = {'drive': 0, 'stat': 0}

    def fake_drive(_root):
        calls['drive'] += 1
        return 3

    def fake_stat(_path, **_kwargs):
        calls['stat'] += 1
        return SimpleNamespace(st_file_attributes=0, st_reparse_tag=0)

    monkeypatch.setattr(ctypes.windll.kernel32, 'GetDriveTypeW', fake_drive)
    monkeypatch.setattr(fs_safety.os, 'stat', fake_stat)

    first = fs_safety.probe_path_safety(tmp_path)
    after_first = calls.copy()
    second = fs_safety.probe_path_safety(tmp_path)

    assert first == second
    assert calls == after_first
    assert calls['drive'] == 1
    assert calls['stat'] > 0


def test_cached_safe_verdict_reprobes_after_ttl(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    now = [0.0]
    remote = [False]
    drive_calls = [0]

    def drive_type(_root):
        drive_calls[0] += 1
        return fs_safety.DRIVE_REMOTE if remote[0] else 3

    monkeypatch.setattr(fs_safety, '_monotonic', lambda: now[0], raising=False)
    monkeypatch.setattr(ctypes.windll.kernel32, 'GetDriveTypeW', drive_type)
    monkeypatch.setattr(
        fs_safety.os,
        'stat',
        lambda _path, **_kwargs: SimpleNamespace(st_file_attributes=0, st_reparse_tag=0),
    )

    assert fs_safety.probe_path_safety(tmp_path).status == 'safe'
    remote[0] = True
    now[0] = 59.0
    assert fs_safety.probe_path_safety(tmp_path).status == 'safe'
    assert drive_calls == [1]

    now[0] = 61.0
    verdict = fs_safety.probe_path_safety(tmp_path)
    assert verdict.status == 'unsafe'
    assert verdict.rule == 'drive-remote'
    assert drive_calls == [2]


def test_retired_marker_writer_invalidates_cached_safe_verdict(monkeypatch, tmp_path):
    from daecore.daemon.relocation_copy import reserve_source_backup, seal_source_backup
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    assert fs_safety.probe_path_safety(tmp_path).status == 'safe'

    reserve_source_backup(tmp_path, tmp_path.with_name('destination'), journal_id='e' * 32, activation=None)
    seal_source_backup(tmp_path, journal_id='e' * 32)

    verdict = fs_safety.probe_path_safety(tmp_path)
    assert verdict.status == 'unsafe'
    assert verdict.rule == 'retired-marker'


# --- POSIX/macOS network-filesystem detection must fail closed ---


def test_unsupported_posix_probe_is_indeterminate_and_refused(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_posix(monkeypatch, fs_safety, 'unsupported')
    verdict = fs_safety.probe_path_safety(tmp_path)

    assert (verdict.status, verdict.rule) == ('indeterminate', 'mount-probe-failed')
    with pytest.raises(fs_safety.StoreFsUnsafeError, match='mount-probe-failed'):
        fs_safety.ensure_active_store_fs(tmp_path)


@pytest.mark.parametrize('mount_kind,status,rule', [
    ('network', 'unsafe', 'network-fs'),
    ('local', 'safe', 'ok'),
    ('no-match', 'indeterminate', 'mount-probe-failed'),
    ('unreadable', 'indeterminate', 'mount-probe-failed'),
])
def test_linux_mount_probe_selects_longest_prefix_and_fails_closed(
    monkeypatch, tmp_path, mount_kind, status, rule,
):
    from daecore.storage.database import fs_safety

    _configure_posix(monkeypatch, fs_safety, 'linux')
    requested = tmp_path / 'nested' / 'store'

    class PosixSpelling(type(tmp_path)):
        # Keep real temporary filesystem operations on Windows while giving
        # the Linux mount parser the spelling it receives on Linux.
        def __str__(self):
            return super().__str__().replace('\\', '/')

    final = PosixSpelling(requested)
    resolve, read_text = Path.resolve, Path.read_text
    monkeypatch.setattr(Path, 'resolve', lambda path, *a, **kw: final if path == requested else resolve(path, *a, **kw))
    posix = PurePosixPath(str(final))
    root = posix.anchor or posix.parts[0]
    mounts = _fake_mounts(f'/dev/sda1 {root} ext4 rw 0 0')
    if mount_kind == 'network':
        mounts += _fake_mounts(f'server:/export {final.parent} nfs4 rw 0 0')
    elif mount_kind == 'no-match':
        mounts = _fake_mounts(f'/dev/sda1 {final.parent / "elsewhere"} ext4 rw 0 0')

    def read_mounts(path, *args, **kwargs):
        if path == Path('/proc/mounts'):
            if mount_kind == 'unreadable':
                raise OSError('mount table unavailable')
            return mounts
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', read_mounts)
    verdict = fs_safety.probe_path_safety(requested)

    assert (verdict.status, verdict.rule) == (status, rule)
    assert not verdict.overridable
    if status != 'safe':
        with pytest.raises(fs_safety.StoreFsUnsafeError, match=rule):
            fs_safety.ensure_active_store_fs(requested)


def _install_statfs(monkeypatch, *, flags, fstype, result=0):
    from daecore.storage.database import fs_safety

    probed = []

    def statfs(path, buffer):
        probed.append(Path(os.fsdecode(path)))
        buffer._obj.f_flags = flags
        buffer._obj.f_fstypename = fstype
        return result

    # Replace this owner's library loader only; other threads keep the real one.
    monkeypatch.setattr(fs_safety, 'ctypes', SimpleNamespace(**{
        **vars(ctypes), 'CDLL': lambda *_a, **_kw: SimpleNamespace(statfs=statfs),
    }))
    return probed


@pytest.mark.parametrize('flags,fstype,result,status,rule', [
    (0, b'hfs', 0, 'unsafe', 'network-fs'),
    (0x1000, b'apfs', 0, 'safe', 'ok'),
    (0x1000, b'nfs', 0, 'unsafe', 'network-fs'),
    (0x1000, b'apfs', -1, 'indeterminate', 'mount-probe-failed'),
])
def test_macos_mount_probe_uses_flags_and_fstype_and_fails_closed(
    monkeypatch, tmp_path, flags, fstype, result, status, rule,
):
    from daecore.storage.database import fs_safety

    _configure_posix(monkeypatch, fs_safety, 'darwin')
    probed = _install_statfs(monkeypatch, flags=flags, fstype=fstype, result=result)
    verdict = fs_safety.probe_path_safety(tmp_path)

    assert (verdict.status, verdict.rule) == (status, rule)
    assert probed == [tmp_path]
    assert not verdict.overridable
    if status != 'safe':
        with pytest.raises(fs_safety.StoreFsUnsafeError, match=rule):
            fs_safety.ensure_active_store_fs(tmp_path)


def test_macos_mount_probe_uses_the_nearest_existing_ancestor(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_posix(monkeypatch, fs_safety, 'darwin')
    probed = _install_statfs(monkeypatch, flags=0x1000, fstype=b'apfs')
    leaf = tmp_path / 'not-yet-created' / 'nested' / '.daecore'

    assert fs_safety.probe_path_safety(leaf).status == 'safe'
    assert probed == [tmp_path]


# --- A present-but-damaged retired marker must fail closed ---


def test_is_retired_no_marker_is_false(tmp_path):
    from daecore.storage.database import fs_safety

    assert fs_safety.is_retired(tmp_path) is False


def test_is_retired_valid_marker_is_true(tmp_path):
    from daecore.storage.database import fs_safety

    fs_safety.retired_marker_path(tmp_path).write_text(
        json.dumps({'retired': True, 'reason': 'relocate-backup'}),
        encoding='utf-8',
    )

    assert fs_safety.is_retired(tmp_path) is True


def test_is_retired_corrupted_json_fails_closed(tmp_path):
    from daecore.storage.database import fs_safety

    fs_safety.retired_marker_path(tmp_path).write_text(
        '{not valid json', encoding='utf-8',
    )

    assert fs_safety.is_retired(tmp_path) is True


def test_is_retired_empty_file_fails_closed(tmp_path):
    from daecore.storage.database import fs_safety

    fs_safety.retired_marker_path(tmp_path).write_text('', encoding='utf-8')

    assert fs_safety.is_retired(tmp_path) is True


def test_is_retired_unreadable_marker_fails_closed(monkeypatch, tmp_path):
    """A present-but-unreadable marker (e.g. a permissions failure) must
    fail CLOSED (retired), not silently fall back to "not retired" —
    the pre-fix bug caught this under the same ``except OSError`` as a
    genuinely absent file.
    """
    from daecore.storage.database import fs_safety

    marker = fs_safety.retired_marker_path(tmp_path)
    marker.write_text(json.dumps({'retired': True}), encoding='utf-8')

    def raise_permission_error(self, *args, **kwargs):
        raise PermissionError('simulated permission denied')

    monkeypatch.setattr(Path, 'read_text', raise_permission_error)

    assert fs_safety.is_retired(tmp_path) is True


def test_configuration_guard_probes_the_installation_home(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    probed = []
    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    monkeypatch.setattr(
        fs_safety, 'ensure_active_store_fs',
        lambda path, *, ack_present: probed.append((path, ack_present)),
    )

    fs_safety.ensure_active_config_filesystems(object())

    assert probed == [(tmp_path, False)]
