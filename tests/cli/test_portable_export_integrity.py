"""Portable-export behavior when the encrypted store cannot be read fully."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.cli import exit_codes, portable_commands
from daecore.memory.backend_errors import MemoryStoreIntegrityError


class _Flow:
    def stage(self, *_args, **_kwargs) -> None:
        pass

    def approval_granted(self, **_kwargs) -> None:
        pass


def test_export_refuses_an_incomplete_memory_read(
    monkeypatch,
    tmp_path,
    capsys,
) -> None:
    """A dropped/quarantined row must never yield a success-shaped archive."""
    args = SimpleNamespace(
        archive=str(tmp_path / 'export.tar.gz'),
        non_interactive=True,
        confirm_decrypt_export=True,
        exclude_conversations=False,
    )
    monkeypatch.setattr(
        portable_commands,
        'resolve_master',
        lambda **_kwargs: SimpleNamespace(key=bytes(range(32))),
    )
    monkeypatch.setattr(
        portable_commands,
        '_daecore_home_dir',
        lambda _config: tmp_path / 'home',
    )

    def refuse_incomplete_read(**_kwargs):
        raise MemoryStoreIntegrityError('complete memory read refused')

    monkeypatch.setattr(
        portable_commands,
        '_build_encrypted_archive',
        refuse_incomplete_read,
    )

    rc = portable_commands._cmd_export_encrypted(
        args,
        SimpleNamespace(),
        flow=_Flow(),
    )

    assert rc == exit_codes.FAILED
    assert 'complete memory read refused' in capsys.readouterr().err
    assert not (tmp_path / 'export.tar.gz').exists()
