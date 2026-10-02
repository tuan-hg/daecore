"""Filesystem-safety verdicts without touching real network or reparse paths."""
from __future__ import annotations

import json
import stat
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest


def _configure_safe_windows(monkeypatch, fs_safety) -> None:
    monkeypatch.setattr(fs_safety, '_is_windows', lambda: True)
    monkeypatch.setattr(fs_safety, '_drive_type', lambda _root: 3)
    monkeypatch.setattr(
        fs_safety,
        '_stat_no_follow',
        lambda _path: SimpleNamespace(st_file_attributes=0, st_reparse_tag=0),
    )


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

    monkeypatch.setattr(fs_safety, '_is_windows', lambda: True)
    monkeypatch.setattr(
        fs_safety,
        '_resolve_final',
        lambda _path: Path(r'\\server\share\.daecore'),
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
    monkeypatch.setattr(fs_safety, '_drive_type', lambda _root: 4)

    verdict = fs_safety.probe_path_safety(tmp_path)

    assert verdict.status == 'unsafe'
    assert verdict.rule == 'drive-remote'
    assert verdict.overridable is False


def test_missing_drive_root_is_indeterminate(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    monkeypatch.setattr(fs_safety, '_drive_type', lambda _root: 1)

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

    def fake_stat(path):
        if path == tagged:
            return SimpleNamespace(
                st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT,
                st_reparse_tag=tag,
            )
        return SimpleNamespace(st_file_attributes=0, st_reparse_tag=0)

    monkeypatch.setattr(fs_safety, '_stat_no_follow', fake_stat)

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
        fs_safety,
        '_stat_no_follow',
        lambda _path: SimpleNamespace(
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
        fs_safety,
        '_stat_no_follow',
        lambda _path: SimpleNamespace(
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

    monkeypatch.setattr(fs_safety, '_is_windows', lambda: True)
    calls = {'drive': 0, 'stat': 0}

    def fake_drive(_root):
        calls['drive'] += 1
        return 3

    def fake_stat(_path):
        calls['stat'] += 1
        return SimpleNamespace(st_file_attributes=0, st_reparse_tag=0)

    monkeypatch.setattr(fs_safety, '_drive_type', fake_drive)
    monkeypatch.setattr(fs_safety, '_stat_no_follow', fake_stat)

    first = fs_safety.probe_path_safety(tmp_path)
    after_first = calls.copy()
    second = fs_safety.probe_path_safety(tmp_path)

    assert first == second
    assert calls == after_first
    assert calls['drive'] == 1
    assert calls['stat'] > 0


def test_cached_safe_verdict_reprobes_after_ttl(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(fs_safety, '_is_windows', lambda: True)
    now = [0.0]
    remote = [False]
    drive_calls = [0]

    def drive_type(_root):
        drive_calls[0] += 1
        return fs_safety.DRIVE_REMOTE if remote[0] else 3

    monkeypatch.setattr(fs_safety, '_monotonic', lambda: now[0], raising=False)
    monkeypatch.setattr(fs_safety, '_drive_type', drive_type)
    monkeypatch.setattr(
        fs_safety,
        '_stat_no_follow',
        lambda _path: SimpleNamespace(st_file_attributes=0, st_reparse_tag=0),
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
    from daecore.cli.relocate_commands import _write_retired_marker
    from daecore.storage.database import fs_safety

    _configure_safe_windows(monkeypatch, fs_safety)
    assert fs_safety.probe_path_safety(tmp_path).status == 'safe'

    _write_retired_marker(tmp_path, tmp_path / 'source-home')

    verdict = fs_safety.probe_path_safety(tmp_path)
    assert verdict.status == 'unsafe'
    assert verdict.rule == 'retired-marker'


# --- POSIX/macOS network-filesystem detection must fail closed ---


def test_posix_network_mount_is_hard_unsafe(monkeypatch, tmp_path):
    """Through the ``_posix_mount_kind`` seam — no real mount involved."""
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(fs_safety, '_is_windows', lambda: False)
    monkeypatch.setattr(fs_safety, '_posix_mount_kind', lambda _final: 'network')

    verdict = fs_safety.probe_path_safety(tmp_path)

    assert verdict.status == 'unsafe'
    assert verdict.rule == 'network-fs'
    with pytest.raises(fs_safety.StoreFsUnsafeError, match='network-fs'):
        fs_safety.ensure_active_store_fs(tmp_path)


def test_posix_mount_probe_unknown_is_indeterminate_and_refused(monkeypatch, tmp_path):
    """'unknown' ("could not determine") must fail closed, never fall
    through to "confirmed local" — that conflation was the bug."""
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(fs_safety, '_is_windows', lambda: False)
    monkeypatch.setattr(fs_safety, '_posix_mount_kind', lambda _final: 'unknown')

    verdict = fs_safety.probe_path_safety(tmp_path)

    assert verdict.status == 'indeterminate'
    assert verdict.rule == 'mount-probe-failed'
    with pytest.raises(fs_safety.StoreFsUnsafeError, match='mount-probe-failed'):
        fs_safety.ensure_active_store_fs(tmp_path)


def test_posix_mount_kind_local_is_safe(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(fs_safety, '_is_windows', lambda: False)
    monkeypatch.setattr(fs_safety, '_posix_mount_kind', lambda _final: 'local')

    verdict = fs_safety.probe_path_safety(tmp_path)

    assert verdict.status == 'safe'
    assert verdict.rule == 'ok'


def test_linux_mount_kind_network_fstype_is_network(monkeypatch):
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(
        fs_safety,
        '_read_proc_mounts',
        lambda: _fake_mounts(
            '/dev/sda1 / ext4 rw,relatime 0 0',
            'nfs-server:/export /mnt/nfs nfs4 rw,relatime 0 0',
        ),
    )

    kind = fs_safety._linux_mount_kind(PurePosixPath('/mnt/nfs/store/.daecore'))

    assert kind == 'network'


def test_linux_mount_kind_local_fstype_is_local(monkeypatch):
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(
        fs_safety,
        '_read_proc_mounts',
        lambda: _fake_mounts('/dev/sda1 / ext4 rw,relatime 0 0'),
    )

    kind = fs_safety._linux_mount_kind(PurePosixPath('/home/user/.daecore'))

    assert kind == 'local'


def test_linux_mount_kind_longest_prefix_match_wins(monkeypatch):
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(
        fs_safety,
        '_read_proc_mounts',
        lambda: _fake_mounts(
            '/dev/sda1 / ext4 rw,relatime 0 0',
            'nfs-server:/export /mnt/nfs nfs4 rw,relatime 0 0',
        ),
    )

    # "/" is ext4 (local); "/mnt/nfs" is the deeper, network mount — the
    # longest-prefix match must win over the shallower "/" match.
    kind = fs_safety._linux_mount_kind(PurePosixPath('/mnt/nfs/store/.daecore'))

    assert kind == 'network'


def test_linux_mount_kind_no_match_is_unknown_not_local(monkeypatch):
    """The historical bug: the old function returned None on BOTH a read
    failure and a no-match, so a readable /proc/mounts with no matching
    prefix line was silently treated as "confirmed local". It must be
    'unknown' instead.
    """
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(
        fs_safety,
        '_read_proc_mounts',
        lambda: _fake_mounts('/dev/sda1 /home ext4 rw,relatime 0 0'),
    )

    kind = fs_safety._linux_mount_kind(PurePosixPath('/mnt/other/.daecore'))

    assert kind == 'unknown'


def test_linux_mount_kind_unreadable_mounts_is_unknown(monkeypatch):
    from daecore.storage.database import fs_safety

    def raise_oserror():
        raise OSError('simulated /proc/mounts read failure')

    monkeypatch.setattr(fs_safety, '_read_proc_mounts', raise_oserror)

    kind = fs_safety._linux_mount_kind(PurePosixPath('/some/path/.daecore'))

    assert kind == 'unknown'


def test_macos_mount_kind_mnt_local_unset_is_network(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(
        fs_safety,
        '_macos_statfs',
        lambda _path: SimpleNamespace(f_flags=0, f_fstypename=b'hfs'),
    )

    kind = fs_safety._macos_mount_kind(tmp_path)

    assert kind == 'network'


def test_macos_mount_kind_local_flag_and_local_fstype_is_local(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(
        fs_safety,
        '_macos_statfs',
        lambda _path: SimpleNamespace(
            f_flags=fs_safety._MNT_LOCAL, f_fstypename=b'apfs',
        ),
    )

    kind = fs_safety._macos_mount_kind(tmp_path)

    assert kind == 'local'


def test_macos_mount_kind_network_fstype_overrides_local_flag(monkeypatch, tmp_path):
    """A known network ``f_fstypename`` is 'network' even when the
    ``MNT_LOCAL`` flag happens to be set."""
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(
        fs_safety,
        '_macos_statfs',
        lambda _path: SimpleNamespace(
            f_flags=fs_safety._MNT_LOCAL, f_fstypename=b'nfs',
        ),
    )

    kind = fs_safety._macos_mount_kind(tmp_path)

    assert kind == 'network'


def test_macos_mount_kind_statfs_failure_is_unknown(monkeypatch, tmp_path):
    from daecore.storage.database import fs_safety

    monkeypatch.setattr(fs_safety, '_macos_statfs', lambda _path: None)

    kind = fs_safety._macos_mount_kind(tmp_path)

    assert kind == 'unknown'


def test_macos_mount_kind_walks_up_to_existing_ancestor(monkeypatch, tmp_path):
    """A not-yet-created relocate/install target: statfs is probed against
    the nearest EXISTING ancestor, not the (nonexistent) leaf — mirrors
    the Windows reparse-tag probe's parent walk for the same reason.
    """
    from daecore.storage.database import fs_safety

    probed: list[Path] = []

    def fake_statfs(path):
        probed.append(path)
        return SimpleNamespace(f_flags=fs_safety._MNT_LOCAL, f_fstypename=b'apfs')

    monkeypatch.setattr(fs_safety, '_macos_statfs', fake_statfs)

    leaf = tmp_path / 'not-yet-created' / 'nested' / '.daecore'
    kind = fs_safety._macos_mount_kind(leaf)

    assert kind == 'local'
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
