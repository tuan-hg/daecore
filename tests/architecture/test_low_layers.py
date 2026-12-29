"""The lowest layers of memory, inference and storage import only the Daecore modules their tables record.

Every other module of their package builds on them, so their own imports are a
contract. Memory's records (the record and event types, their coordinates
and validation) import nothing else in memory; its consent imports
only the provider identities and, once a guard runs, records. Inference's
hardware facts import nothing else in inference, not even the neighbours the
layer check lets them use. A new import, or one moving from call time to module
level, is a deliberate change to the tables below, and an entry no import needs
any more must leave them. Imports count at module level, at call time and
through string routes; typing-only imports do not, as in the loop checks, and
the hardware probe's import, made in the interpreter it inspects, is a
cross-runtime reference rather than an import.

Importing a layer stays light: in a fresh interpreter running this source
tree, it loads no module of its package beyond the layer and its module-level
imports, no other package that its table does not record, and none of NumPy,
ONNX Runtime and the native core that carries the SQLCipher driver. The tables
hold Daecore modules only, so a third-party import is checked only by that
load, and one made when a function runs is outside both checks.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.architecture import _census, _import_graph

LAYERS = {
    'records': 'daecore.memory.records',
    'consent': 'daecore.memory.consent',
    'hardware': 'daecore.inference.hardware',
    'native': 'daecore.storage.native',
}
# Layer -> what its modules import from outside it at module level.
MODULE_LEVEL = {
    'records': frozenset({
        # Citation locators use the document locator grammar.
        'daecore.documents.locators',
        'daecore.documents.outline',
        # A renewed citation names the heading now holding its words by that heading's id.
        'daecore.documents.identity',
        # A quote of a file that is no text document is found by rules of its own.
        'daecore.document_formats',
        'daecore.documents.source_quotes',
        'daecore.source_identity',
        'daecore.digests',  # One spelling of a stored digest; it loads nothing else.
        'daecore.evidence_identity',
        'daecore.evidence_dates',  # Shared date shape; it loads no memory or storage owner.
        'daecore.schema_versions',
        'daecore.time_utils',
    }),
    'consent': frozenset({
        'daecore.read_posture',  # Captured consent during an explicit frozen read.
        'daecore.exception_text',
        # Its files and their locks, and the workspace a source belongs to.
        'daecore.file_replace',
        'daecore.held_lock',
        'daecore.memory.native_providers',
        'daecore.paths',
        'daecore.source_identity',
        'daecore.time_utils',
        'daecore.workspace.identity',
    }),
    # Probes suppress windows and strip one-hop handoffs with the stdlib leaf.
    'hardware': frozenset({'daecore.subprocesses', 'daecore.relay_support.environment',
                           'daecore.runtime_contracts'}),
    'native': frozenset(),
}
# Layer -> what its modules import from outside it only when a function runs.
CALL_TIME = {
    'records': frozenset({
        # Validation checks a mirrored record's header frame by the chunker's rule.
        'daecore.chunking.structural',
        # New memory text must fit one search passage: the embedding model's prepared counter and window.
        'daecore.inference.model.registry',
        'daecore.inference.passage_geometry',
    }),
    'consent': frozenset({
        # The write, and the operation authority that a write or a source transition requires.
        'daecore._atomic_file',
        'daecore.memory.records.coordinates',
        'daecore.operations.context',
        'daecore.operations.contract',
        'daecore.operations.registry',
        'daecore.operations.runtime',
    }),
    # Resolve the executable used to inspect a runtime's accelerator.
    'hardware': frozenset({'daecore.relay_support.spawn_broker', 'daecore.runtime_use'}),
    'native': frozenset(),
}
# Layer -> the packages outside its own that importing it loads; root modules aside.
LOADED_PACKAGES = {
    'records': frozenset({'daecore.documents', 'daecore.relay_support'}),
    # The provider identities qualify names through the workspace identity.
    'consent': frozenset({'daecore.relay_support', 'daecore.workspace'}),
    'hardware': frozenset({'daecore.relay_support'}),
    'native': frozenset(),
}
# Top-level modules that importing a low layer must never load.
HEAVY = frozenset({'numpy', 'onnxruntime', 'daecore_core'})


def _in_layer(layer: str, module: str) -> bool:
    root = LAYERS[layer]
    return module == root or module.startswith(root + '.')


def _package(layer: str) -> str:
    """The top-level package a layer belongs to."""
    return '.'.join(LAYERS[layer].split('.')[:2])


def _layer_imports(layer: str, edges) -> tuple[set[str], set[str]]:
    """What a layer's modules import from outside it: at module level, and only at call time.
    A package is left out when one of its modules is listed, which runs it first anyway."""
    module_level: set[str] = set()
    call_time: set[str] = set()
    for source, targets in edges.items():
        if not _in_layer(layer, source):
            continue
        for target, kinds in targets.items():
            if not _in_layer(layer, target):
                (module_level if 'module' in kinds else call_time).add(target)
    call_time -= module_level

    def explicit(found: set[str], wider: set[str]) -> set[str]:
        return {module for module in found if not any(other.startswith(module + '.') for other in wider)}

    return explicit(module_level, module_level), explicit(call_time, call_time | module_level)


def _unrecorded(layer: str, edges) -> list[str]:
    module_level, call_time = _layer_imports(layer, edges)
    problems = []
    for when, found, recorded in (
        ('module level', module_level, MODULE_LEVEL[layer]),
        ('call time', call_time, CALL_TIME[layer]),
    ):
        problems += [f'{layer} imports {module} at {when}, unrecorded' for module in sorted(found - recorded)]
        problems += [f'{layer} no longer imports {module} at {when}; remove it' for module in sorted(recorded - found)]
    return problems


@pytest.mark.parametrize('layer', sorted(LAYERS))
def test_a_low_layer_imports_only_what_its_tables_record(layer):
    problems = _unrecorded(layer, _import_graph.import_graph().edges)
    assert problems == [], '\n'.join(problems)


@pytest.mark.parametrize(
    ('layer', 'source', 'target', 'kind'),
    [
        ('records', 'daecore.memory.records.schema', 'daecore.memory.store', 'module'),
        ('records', 'daecore.memory.records.validation', 'daecore.memory.canonical.database', 'deferred'),
        ('records', 'daecore.memory.records.origin_rights', 'daecore.chunking.structural', 'module'),
        ('consent', 'daecore.memory.consent', 'daecore.sync.consent', 'deferred'),
        ('consent', 'daecore.memory.consent', 'daecore.memory.native_import', 'module'),
        ('native', 'daecore.storage.native', 'daecore.storage.index.lexical', 'module'),
        ('hardware', 'daecore.inference.hardware', 'daecore.inference.execution', 'module'),
        ('hardware', 'daecore.inference.hardware', 'daecore.inference.accelerator', 'deferred'),
    ],
)
def test_an_unrecorded_low_layer_import_is_found(layer, source, target, kind):
    edges = {module: dict(targets) for module, targets in _import_graph.import_graph().edges.items()}
    edges[source][target] = frozenset({kind})
    assert _unrecorded(layer, edges)


_PROBE = """
import importlib
import json
import sys

import daecore

for name in sys.argv[1:]:
    importlib.import_module(name)
print(json.dumps({'source': daecore.__file__, 'loaded': sorted(sys.modules)}))
"""


def _loaded_by(modules: list[str]) -> list[str]:
    """Every module a fresh interpreter holds after importing ``modules`` from this source tree."""
    source = _census.REPO / 'src'
    probe = subprocess.run(
        [sys.executable, '-c', _PROBE, *modules],
        capture_output=True,
        text=True,
        env={**os.environ, 'PYTHONPATH': str(source)},
        timeout=180,
    )
    assert probe.returncode == 0, f'probe failed:\n{probe.stderr}'
    report = json.loads(probe.stdout)
    assert Path(report['source']).is_relative_to(source), f'the probe imported {report["source"]}'
    return report['loaded']


@pytest.mark.parametrize('layer', sorted(LAYERS))
def test_importing_a_low_layer_stays_light(layer):
    graph = _import_graph.import_graph()
    package = _package(layer)
    loaded = _loaded_by(sorted(module for module in graph.modules if _in_layer(layer, module)))
    above = sorted(
        module for module in loaded
        if module.startswith(package + '.') and not _in_layer(layer, module)
        and module not in MODULE_LEVEL[layer]
    )
    assert above == [], f'importing {layer} loads {package} above it: {above}'
    packages = {
        'daecore.' + module.split('.')[1] for module in loaded
        if module.startswith('daecore.') and not module.startswith(package)
        and _import_graph.package_of(module) != '(root)'
    }
    assert packages == LOADED_PACKAGES[layer]
    assert sorted({module.split('.')[0] for module in loaded} & HEAVY) == []
