"""Frozen eval→daecore surface guards.

``test_eval_import_surface_resolves``: every (module, name) that public eval
code binds from daecore — harvested live from real import nodes AND import
statements inside code-string payloads — must resolve by executing the REAL
import statement in a clean, home-isolated subprocess. Parent-attribute
``hasattr`` is deliberately not the oracle: lazy package facades make
``from pkg import submodule`` succeed where the parent attribute is absent
until the submodule import runs.

``test_provenance_register_is_current``: full-path ``src/daecore/...py``
literals in public eval code are source-identity contracts — eval hashes those
files (or checks ``__file__`` against them) as implementation provenance.
Moving code can leave imports green while the recorded hash no longer binds what ran.
Any refactor slice touching a registered file requires the campaign-quiescence gate.
If this test fails, update the register and owning plan gate consciously.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

from tests.architecture import _census

# Optional top-level extras absent from CI's [dev] install.
KNOWN_OPTIONAL_TOPLEVEL = frozenset({'scipy'})
# Auto section: derivable full-path literals (kept exactly equal to the live
# harvest so drift is loud).
AUTO_PROVENANCE_REGISTER = frozenset({
    'src/daecore/admission/cascade.py', 'src/daecore/admission/cache.py',
    'src/daecore/admission/prototypes.py', 'src/daecore/admission/snapshot.py',
    'src/daecore/admission/student.py',
    'src/daecore/admission/discovery.py', 'src/daecore/config/__init__.py',
    'src/daecore/config/loader.py', 'src/daecore/config/schema.py',
    'src/daecore/chunk_identity.py', 'src/daecore/chunking/contract.py', 'src/daecore/chunking/counter.py',
    'src/daecore/chunking/geometry.py', 'src/daecore/chunking/structural.py',
    'src/daecore/cpu_capacity.py', 'src/daecore/document_formats.py',
    'src/daecore/documents/identity.py', 'src/daecore/file_read.py', 'src/daecore/filesystem_walk.py',
    'src/daecore/inference/admission_teacher.py', 'src/daecore/inference/model/assets.py',
    'src/daecore/inference/model/registry.py', 'src/daecore/inference/roles/lora_reranker.py',
    'src/daecore/inference/providers.py', 'src/daecore/inference/sequence_budget.py', 'src/daecore/json_records.py',
    'src/daecore/model_ids.py', 'src/daecore/parsers/__init__.py',
    'src/daecore/parsers/auto.py',
    'src/daecore/parsers/builtin.py',
    'src/daecore/parsers/_chunks.py',
    'src/daecore/parsers/_csv.py',
    'src/daecore/parsers/_dated.py',
    'src/daecore/parsers/_json.py',
    'src/daecore/parsers/_plain.py',
    'src/daecore/parsers/_registry.py',
    'src/daecore/parsers/_sections.py',
    'src/daecore/parsers/_source.py',
    'src/daecore/retrieval/embedders.py', 'src/daecore/retrieval/build/identity.py',
    'src/daecore/retrieval/build/source.py',
    'src/daecore/retrieval/projection.py',
    'src/daecore/storage/index/schema.py',
})

# Manual section: composed (non-literal) source-identity references that the
# path-literal harvest cannot see, each with its citation.
MANUAL_PROVENANCE_REGISTER = frozenset({
    # eval/classifier/scripts/qualification/throughput.py — binds the literal
    # classifier.py serving-role path, checks runtime.__file__ against it,
    # and hashes that file before and after execution. The v2 receipt does
    # not bind imported modules, including the sibling artifact validator.
    'src/daecore/inference/roles/classifier.py',
})


def test_memory_owns_the_only_projection_outbox_module() -> None:
    owners = {
        path.relative_to(_census.SRC).as_posix()
        for path in _census.SRC.rglob('*projection*outbox*.py')
    }
    assert owners == {'memory/projection_outbox.py'}
    assert importlib.util.find_spec('daecore.memory.projection_outbox') is not None

def test_provenance_register_is_current():
    derived = _census.harvest_provenance_path_literals()
    assert derived == AUTO_PROVENANCE_REGISTER, (
        'source-identity provenance contracts drifted.\n'
        f'new (add to register + plan gate): {sorted(derived - AUTO_PROVENANCE_REGISTER)}\n'
        f'gone (remove consciously): {sorted(AUTO_PROVENANCE_REGISTER - derived)}'
    )
    # The harvest cannot see these, so a move must update them by hand.
    assert [path for path in sorted(MANUAL_PROVENANCE_REGISTER) if not (_census.REPO / path).is_file()] == []


def _probe_source(pairs) -> str:
    lines = [
        'import json, sys',
        'failures = []',
    ]
    for module, name in pairs:
        stmt = f'from {module} import {name}' if name else f'import {module}'
        lines += [
            'try:',
            f'    {stmt}',
            'except BaseException as exc:',
            '    failures.append({'
            f'"stmt": {stmt!r}, '
            '"error": f"{type(exc).__name__}: {exc}"})',
        ]
    lines.append('json.dump(failures, sys.stdout)')
    return '\n'.join(lines)


def test_eval_import_surface_resolves(tmp_path):
    pairs, unparseable = _census.harvest_daecore_bindings()
    assert not unparseable, f'unparseable public eval files: {unparseable}'
    assert pairs, 'harvest returned nothing — census broken, not surface empty'

    home = tmp_path / 'probe-home'
    control = tmp_path / 'probe-control'
    env = {
        key: os.environ[key]
        for key in ('SystemRoot', 'PATH', 'COMSPEC', 'PATHEXT', 'TEMP', 'TMP')
        if key in os.environ
    }
    env.update({
        'PYTHONPATH': str(_census.REPO / 'src'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONIOENCODING': 'utf-8',
        'HOME': str(home),
        'USERPROFILE': str(home),
        'DAECORE_HOME': str(home / '.daecore'),
        'LOCALAPPDATA': str(control / 'local-app-data'),
        'XDG_STATE_HOME': str(control / 'xdg-state'),
    })
    # A file, not ``-c``: 200+ generated statements exceed the Windows
    # command-line length limit (WinError 206).
    probe = tmp_path / 'probe.py'
    # A module may appear both as a plain import (name=None) and through a
    # from-import. Sort explicitly because Python 3 does not order None and str.
    ordered_pairs = sorted(pairs, key=lambda pair: (pair[0], pair[1] or ''))
    probe.write_text(_probe_source(ordered_pairs), encoding='utf-8')
    result = subprocess.run(
        [sys.executable, str(probe)],
        capture_output=True, text=True, timeout=300,
        cwd=str(_census.REPO), env=env,
    )
    assert result.returncode == 0, (
        f'probe interpreter died: rc={result.returncode}\n{result.stderr[-2000:]}'
    )
    failures = json.loads(result.stdout)

    def _optional(failure) -> bool:
        error = failure['error']
        if 'No module named' not in error:
            return False
        missing = error.split("No module named", 1)[1].strip(" '\"").split('.')[0].strip("'\"")
        return missing in KNOWN_OPTIONAL_TOPLEVEL

    hard = [f for f in failures if not _optional(f)]
    assert not hard, (
        'eval-bound daecore names failed to resolve (frozen surface broken):\n'
        + '\n'.join(f"  {f['stmt']}  ->  {f['error']}" for f in hard)
    )
