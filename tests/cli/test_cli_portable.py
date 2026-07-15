"""CLI behavior for portable generated-memory export/import."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.cli import portable_commands
from daecore.memory.portable import PortableImportResult


def _stub_import(calls):
    def _import(config_arg, archive_arg, *, force, allow_unscanned=False):
        calls['import'] = (config_arg, archive_arg, force)
        return PortableImportResult(
            archive=archive_arg,
            records_imported=2,
            replaced_existing=False,
        )
    return _import


def test_cmd_import_with_workspace_rebuilds_index(monkeypatch, tmp_path, capsys):
    """With a workspace registered, import triggers the global rebuild."""
    import daecore.workspace.registry as registry

    archive = tmp_path / 'portable.jsonl'
    config = SimpleNamespace()
    calls: dict[str, object] = {}

    def _refresh(args, **_kwargs):
        calls['refresh'] = args
        return 0

    monkeypatch.setattr(portable_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(portable_commands, 'import_portable_archive', _stub_import(calls))
    monkeypatch.setattr(portable_commands, 'cmd_refresh', _refresh)
    # A registered workspace -> _post_import_refresh rebuilds the global index.
    monkeypatch.setattr(
        registry, 'load_registry',
        lambda: SimpleNamespace(workspaces=[SimpleNamespace(workspace_id='ws-x')]),
    )

    args = SimpleNamespace(config=None, archive=str(archive), force=True)

    assert portable_commands.cmd_import(args) == 0
    assert calls['import'] == (config, archive, True)
    assert calls['refresh'] is args
    assert args.rebuild_global is True
    out = capsys.readouterr().out
    assert out.count('lifecycle: daecore store import') == 1
    assert out.count('  Success! —') == 1


def test_cmd_import_empty_registry_succeeds_without_refresh(
    monkeypatch, tmp_path, capsys,
):
    """A fresh restore (no workspace yet) imports successfully and DEFERS the
    rebuild: records land in the store (recall via the lexical fallback until the
    next absorb/refresh projects them) instead of the import failing on the
    empty-registry `refresh --rebuild-global` reject with records already written.
    """
    import daecore.workspace.registry as registry

    archive = tmp_path / 'portable.jsonl'
    config = SimpleNamespace()
    calls: dict[str, object] = {}

    def _refresh(args):
        calls['refresh'] = args  # must NOT be reached on an empty registry
        return 1

    monkeypatch.setattr(portable_commands, '_load_config', lambda _args: config)
    monkeypatch.setattr(portable_commands, 'import_portable_archive', _stub_import(calls))
    monkeypatch.setattr(portable_commands, 'cmd_refresh', _refresh)
    monkeypatch.setattr(registry, 'load_registry', lambda: None)  # empty registry

    args = SimpleNamespace(config=None, archive=str(archive), force=True)

    # Import succeeds (records were mutated into the store) and does NOT attempt
    # the rejecting rebuild -- no partial-failure exit with imported-but-stuck records.
    assert portable_commands.cmd_import(args) == 0
    assert calls['import'] == (config, archive, True)
    assert 'refresh' not in calls
    rendered = capsys.readouterr().out
    assert 'no workspace registered yet' in rendered
    assert '`daecore absorb` / `daecore refresh`' in rendered
    assert 'lexical fallback' in rendered
    assert rendered.count('  Success! —') == 1
