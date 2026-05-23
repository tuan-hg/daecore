"""CLI behavior for portable generated-memory export/import."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.cli import portable_commands
from daecore.memory.portable import PortableImportResult


def test_cmd_import_restores_archive_then_triggers_refresh(monkeypatch, tmp_path):
    archive = tmp_path / 'portable.jsonl'
    config = SimpleNamespace()
    calls: dict[str, object] = {}

    def _import(config_arg, archive_arg, *, force):
        calls['import'] = (config_arg, archive_arg, force)
        return PortableImportResult(
            archive=archive_arg,
            records_imported=2,
            replaced_existing=False,
        )

    def _refresh(args):
        calls['refresh'] = args
        return 0

    monkeypatch.setattr(portable_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(portable_commands, 'import_portable_archive', _import)
    monkeypatch.setattr(portable_commands, 'cmd_refresh', _refresh)

    args = SimpleNamespace(config=None, archive=str(archive), force=True)

    assert portable_commands.cmd_import(args) == 0
    assert calls['import'] == (config, archive, True)
    assert calls['refresh'] is args
