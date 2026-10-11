"""Public spellings must not rename journaled work or widen its authority."""
import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from daecore.operations import registry


def _load_registry(monkeypatch, path, *, spelling=None, identity=None):
    """Change only declaration data, then run the real import-time validation.

    Mode selection, identity construction and authority logic stay untouched.
    A fresh module also exercises the validation that rejects bad declarations
    before any command can be admitted, without exposing a test-only builder.
    """
    filename = registry.__file__
    tree = ast.parse(Path(filename).read_text(encoding='utf-8'))
    changed = set()
    for node in tree.body:
        if not isinstance(node, ast.AnnAssign) or not isinstance(node.target, ast.Name):
            continue
        name = node.target.id
        if name not in {'_CLI_OPERATION_BASES', '_DYNAMIC_SUFFIXES', '_CLI_AUTHORITY'}:
            continue
        table = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
        assert isinstance(table, ast.Dict)
        for index, key in enumerate(table.keys):
            if isinstance(key, ast.Constant) and key.value == path:
                if spelling is not None:
                    key.value = spelling
                    changed.add(name)
                if identity is not None and name == '_CLI_OPERATION_BASES':
                    table.values[index] = ast.copy_location(ast.Constant(identity), table.values[index])
                    changed.add(name)
    assert {'_CLI_OPERATION_BASES'} <= changed
    if spelling is not None:
        assert '_CLI_AUTHORITY' in changed
    module = ModuleType('daecore.operations.identity_probe')
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(tree, filename, 'exec'), module.__dict__)
    return module


@pytest.mark.parametrize(('path', 'flags', 'expected'), [
    ('absorb', {}, 'daecore.cli.absorb'),
    ('absorb', {'dry_run': True}, 'daecore.cli.absorb.preview'),
    ('unregister', {'dry_run': True}, 'daecore.cli.unregister.preview'),
    ('store restore', {}, 'daecore.cli.store.restore'),
    ('store restore', {'dry_run': True}, 'daecore.cli.store.restore.preview'),
    ('refresh', {}, 'daecore.cli.refresh'),
    ('store relocate', {'dry_run': True}, 'daecore.cli.store.relocate.preview'),
    ('store relocate', {}, 'daecore.cli.store.relocate.apply'),
    ('memory reclassify', {'dry_run': True}, 'daecore.cli.memory.reclassify.preview'),
    ('memory reclassify', {}, 'daecore.cli.memory.reclassify.apply'),
    ('doctor', {}, 'daecore.cli.doctor.deep'),
    ('uninstall', {'dry_run': True}, 'daecore.cli.uninstall.preview'),
    ('uninstall', {}, 'daecore.cli.uninstall.system'),
    ('sync', {}, 'daecore.cli.sync.manual'),
    ('sync', {'sync_mode': 'auto'}, 'daecore.cli.sync.auto'),
    ('sync', {'sync_mode': 'off'}, 'daecore.cli.sync.off'),
    ('sources', {}, 'daecore.cli.reports.sources'),
    ('sync', {'sync_action': 'connect', 'dry_run': True}, 'daecore.cli.sync.connect.preview'),
    ('sync', {'sync_action': 'connect'}, 'daecore.cli.sync.connect.apply'),
    ('sync', {'sync_action': 'disconnect', 'dry_run': True}, 'daecore.cli.sync.disconnect.preview'),
    ('sync', {'sync_action': 'disconnect'}, 'daecore.cli.sync.disconnect.apply'),
    ('forget', {}, 'daecore.cli.forget.schedule'),
    ('forget', {'target': 'status'}, 'daecore.cli.forget.status'),
    ('forget', {'target': 'undo'}, 'daecore.cli.forget.undo'),
])
def test_renamed_route_keeps_identity_modes_and_authority(monkeypatch, path, flags, expected):
    renamed = 'renamed-command'
    before = registry.CLI_ENTRYPOINT_OPERATION_TYPES[path]
    changed = _load_registry(monkeypatch, path, spelling=renamed)
    assert changed.CLI_ENTRYPOINT_OPERATION_TYPES[renamed] == before
    assert changed.operation_type_for_cli(SimpleNamespace(cmd=renamed, **flags)) == expected
    assert {name: descriptor.as_dict() for name, descriptor in changed.OPERATION_REGISTRY.items()} == {
        name: descriptor.as_dict() for name, descriptor in registry.OPERATION_REGISTRY.items()
    }
    assert changed.registry_generation() == registry.registry_generation()
    if path == 'refresh':
        assert before == ('daecore.cli.refresh', 'daecore.cli.refresh.offline')


@pytest.mark.parametrize('identity', [
    'daecore.cli.store.restore',
    # Its expanded preview/apply IDs do not collide: exercise the base guard.
    pytest.param('daecore.cli.store.relocate', id='shared-mode-base'),
    'daecore.cli.refresh.offline',
    'daecore.mcp.health',
    'daecore.background.daemon_scheduler',
    'daecore.http.health',
    'daecore.internal.canonical.store.mutation',
    'daecore.repair.runtime.current_pointer.repair',
])
def test_distinct_routes_cannot_share_an_operation_identity(monkeypatch, identity):
    assert identity in registry.OPERATION_REGISTRY or identity in registry._CLI_OPERATION_BASES.values()
    with pytest.raises(RuntimeError, match='distinct operation identities'):
        _load_registry(monkeypatch, 'absorb', identity=identity)
