"""Shared native-import fixtures for focused memory test modules."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from daecore.memory.native_import import NativeReconciliation

_RECONCILIATION_BASE = datetime(2030, 1, 1, tzinfo=UTC)


def _wire_home(monkeypatch, tmp_path):
    fake_home = tmp_path / 'home'
    fake_home.mkdir()
    daecore_home = fake_home / '.daecore'
    monkeypatch.setenv('HOME', str(fake_home))
    monkeypatch.setenv('USERPROFILE', str(fake_home))
    monkeypatch.setenv('DAECORE_HOME', str(daecore_home))
    monkeypatch.setenv('DAECORE_MEMORY_HOME', str(daecore_home / 'memory'))
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: fake_home))
    return fake_home


def _config(tmp_path):
    return SimpleNamespace(
        repo_root=tmp_path / 'project',
        memory_root=tmp_path / 'home' / '.daecore' / 'memory',
    )


def _claude_project_dir_name(project_root):
    return ''.join(
        '-' if char in {':', '\\', '/', ' '} else char
        for char in str(project_root.resolve())
    )


def _reconciliation(
    epoch: int,
    *,
    positive_removed_paths: tuple[Path, ...] = (),
) -> NativeReconciliation:
    return NativeReconciliation(
        epoch_id=f'test-epoch-{epoch}',
        observed_at=_RECONCILIATION_BASE + timedelta(seconds=epoch * 10),
        minimum_epoch_separation=timedelta(seconds=10),
        positive_removed_paths=positive_removed_paths,
    )


def _grant_consent(*sources) -> None:
    from daecore.sync.consent import grant_install_sources

    grant_install_sources(list(sources))


def _select_consented_sources(home_dir):
    """Exercise the same full-discovery selection used by explicit catch-up."""
    from daecore.memory import native_import as ni

    discovered = ni.discover_native_memory_sources(
        home_dir,
        include_empty=True,
    )
    return ni.select_consented_native_memory_sources(
        discovered,
        state=ni.consent_state(),
        include_all_consent=True,
    )


def _revoke_consent(source) -> None:
    from daecore.memory import native_import as ni
    from daecore.memory.native_import.consent import (
        _consent_write_guard,
        _save_consent_entries,
        _utc_now,
    )

    with _consent_write_guard():
        entries = ni.consent_state()
        entry = dict(entries[source.consent_key])
        entry['enabled'] = False
        entry['lifecycle'] = 'disconnected'
        entry['updated_at'] = _utc_now()
        entry['disconnected_at'] = entry['updated_at']
        entry['imported_count'] = 0
        entries[source.consent_key] = entry
        _save_consent_entries(entries)
