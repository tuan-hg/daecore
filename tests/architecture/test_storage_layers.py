"""Storage's imports point down its layers: the database, then the index, then storage's root modules.

The database is one deep module that opens encrypted databases and checks where
they may live; the retrieval index builds on it; and the modules at storage's
root (the metadata store and its schema, store integrity, assurance and
artifact cleanup) build on both. An import between two storage modules may
stay in its layer or go down, never up, whether it runs at module level, when a
function runs, or through a string route; typing-only imports do not count, as
in the loop checks. A storage module no layer holds fails too, so a new module
takes its layer deliberately.
"""
from __future__ import annotations

import pytest

from tests.architecture import _import_graph

PACKAGE = 'daecore.storage'
# Lowest first; the storage package's own module holds only its purpose sentence.
LAYERS = {
    'database': ('daecore.storage.database',),
    'index': ('daecore.storage.index',),
    'root': (
        'daecore.storage.assurance',
        'daecore.storage.assurance_provider',
        'daecore.storage.encrypted_meta_schema',
        'daecore.storage.integrity',
        'daecore.storage.janitor',
        'daecore.storage.meta_store',
    ),
}


def _rank(module: str) -> int | None:
    """The layer a storage module sits in, lowest first, or None when no layer holds it."""
    if module == PACKAGE:
        return -1
    for rank, prefixes in enumerate(LAYERS.values()):
        if any(module == prefix or module.startswith(prefix + '.') for prefix in prefixes):
            return rank
    return None


def _in_storage(module: str) -> bool:
    return module == PACKAGE or module.startswith(PACKAGE + '.')


def _upward(edges) -> list[str]:
    """Imports between two layered storage modules that go up; an unlayered module fails the other check."""
    problems = []
    for source, targets in edges.items():
        source_rank = _rank(source) if _in_storage(source) else None
        if source_rank is None:
            continue
        for target, kinds in targets.items():
            target_rank = _rank(target) if _in_storage(target) else None
            if target_rank is not None and target_rank > source_rank:
                problems.append(f'{source} imports {target} ({", ".join(sorted(kinds))}), above its layer')
    return sorted(problems)


def test_every_storage_module_has_a_layer():
    modules = {module for module in _import_graph.import_graph().modules if _in_storage(module)}
    assert sorted(module for module in modules if _rank(module) is None) == []
    assert sorted(set(LAYERS['root']) - modules) == [], 'a listed root module no longer exists; remove it'


def test_storage_imports_point_down_its_layers():
    problems = _upward(_import_graph.import_graph().edges)
    assert problems == [], '\n'.join(problems)


@pytest.mark.parametrize(
    ('source', 'target', 'kind'),
    [
        ('daecore.storage.database.fs_probe', 'daecore.storage.index.errors', 'module'),
        ('daecore.storage.database.encrypted', 'daecore.storage.index', 'deferred'),
        ('daecore.storage.index.connections', 'daecore.storage.janitor', 'deferred'),
        ('daecore.storage.index.errors', 'daecore.storage.meta_store', 'string'),
    ],
)
def test_an_upward_storage_import_is_found(source, target, kind):
    edges = {module: dict(targets) for module, targets in _import_graph.import_graph().edges.items()}
    edges.setdefault(source, {})[target] = frozenset({kind})
    assert _upward(edges) == [f'{source} imports {target} ({kind}), above its layer']
