"""One recovery scenario, projected by the production metadata readers.

The files are tiny scratch metadata, never an installed home or a usable backup.
Most byte counts are illustrative inputs; page counts and database file sizes
come from a real tiny decision cache. Domain owners supply every disclosure.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from daecore.artifact_observation import ArtifactObservation, ArtifactSize, ObservationBudget
from daecore.backup.checkpoint.contracts import (
    CHECKPOINT_SCHEMA_VERSION,
    canonical_json_bytes,
    manifest_authentication,
)
from daecore.backup.checkpoint.inventory import read_managed
from daecore.daemon.runtime import observe_runtime_artifacts
from daecore.resources import encode_resources
from daecore.storage.encrypted_meta_schema import ENCRYPTED_META_SCHEMA_VERSION
from tests._helpers.checkpoints import MASTER_KEY, write_empty_managed_checkpoint

OBSERVED_AT = datetime(2026, 10, 20, 10, tzinfo=UTC)
# Equally wide prefixes keep wrapping identical before snapshots normalize them.
DISPLAY_HOME = Path('C:/state/daecore') if os.name == 'nt' else Path('/_/state/daecore')


def _write_manifest(path, manifest):
    manifest['authentication'] = manifest_authentication(manifest, MASTER_KEY)
    body = canonical_json_bytes(manifest)
    (path / 'manifest.json').write_bytes(body)
    (path / 'manifest.sha256').write_text(hashlib.sha256(body).hexdigest(), encoding='ascii')


def _populate(home, control):
    for suffix in ('active', 'previous'):
        runtime = home / 'runtime' / f'daecore-0.3.0-{suffix}'
        metadata = runtime / 'Lib' / 'site-packages' / 'daecore-0.3.0.dist-info'
        metadata.mkdir(parents=True)
        (metadata / 'METADATA').write_text('Name: daecore\nVersion: 0.3.0\n', encoding='utf-8')
        if suffix == 'active':
            from daecore.daemon.runtime import enroll_runtime, record_runtime_outcome

            enroll_runtime(runtime, control_pool=control)
            record_runtime_outcome(runtime, verified=True)
        pointer = 'current' if suffix == 'active' else 'current.rollback'
        (home / 'runtime' / pointer).write_text(str(runtime), encoding='utf-8')
    root = home / 'recovery' / 'checkpoints'
    for name in ('cp-recent-periodic', 'cp-incompatible', 'cp-unsupported'):
        path = root / name
        write_empty_managed_checkpoint(path, name, OBSERVED_AT, 'a' * 64)
        manifest = json.loads((path / 'manifest.json').read_bytes())
        if name == 'cp-incompatible':
            manifest['canonical']['meta'] = {
                'included': True, 'schema_version': str(ENCRYPTED_META_SCHEMA_VERSION - 1),
                'path': 'canonical/meta.enc', 'ciphertext_sha256': 'b' * 64, 'size_bytes': 1,
                'semantic_sha256': 'c' * 64, 'governed_row_count': 0, 'ledger_sequence': 0,
                'ledger_event_hash': 'd' * 64, 'projection_digest': 'e' * 64,
            }
        elif name == 'cp-unsupported':
            manifest['schema_version'] = CHECKPOINT_SCHEMA_VERSION + 1
        _write_manifest(path, manifest)


def _model_observations(home, budget):
    from daecore.inference.model.assets import BUNDLE_SENTINEL, ArtifactFile, ManagedBundle
    from daecore.inference.model.cache import observe_model_artifacts

    # Redirect only the location selector. The real constructor, metadata
    # parser and observer own every compatibility and cleanup disclosure.
    root = home / 'models'
    with patch.dict(os.environ, {'DAECORE_MODELS_HOME': str(root)}):
        body = b'illustrative model bytes; metadata observation only'
        digest = hashlib.sha256(body).hexdigest()
        for family in ('embedder', 'retained-model'):
            bundle = ManagedBundle(family, 'example/model', 'a' * 40,
                                   (ArtifactFile('model.onnx', 'model.onnx', digest, len(body)),))
            directory = bundle.dir()
            directory.mkdir(parents=True)
            (directory / 'model.onnx').write_bytes(body)
            manifest = bundle.sentinel_payload()
            if family == 'retained-model':
                del manifest['hf_repo']
            (directory / BUNDLE_SENTINEL).write_text(json.dumps(manifest), encoding='utf-8')
        pooled = root / 'blobs' / 'sha256' / digest[:2] / digest
        pooled.parent.mkdir(parents=True)
        pooled.write_bytes(body)
        return tuple(observe_model_artifacts(budget))


def _index_observations(home, budget):
    from daecore.storage.index.generations import observe_generation_artifacts
    from tests._helpers.index_diagnostics import write_diagnostic

    base = home / 'index.db'
    write_diagnostic(base, now=OBSERVED_AT.timestamp(), replacement=False, identity='d' * 32)
    write_diagnostic(base, now=OBSERVED_AT.timestamp(), age_days=1, identity='e' * 32, clock_extended=True)
    with patch('time.time', return_value=OBSERVED_AT.timestamp()):
        return tuple(observe_generation_artifacts(base, budget))


def _relocation_observations(home, budget):
    from daecore.daemon.relocation.copy import reserve_source_backup, seal_source_backup
    from daecore.daemon.relocation.retirement import observe_relocation_artifacts

    source = home.parent / 'previous-home'
    source.mkdir()
    (source / 'accepted').write_bytes(b'illustrative retained copy')
    environment = {'DAECORE_HOME': str(home), 'LOCALAPPDATA': str(home.parent / 'local-app-data'),
                   'XDG_STATE_HOME': str(home.parent / 'xdg-state')}
    with patch.dict(os.environ, environment):
        reserve_source_backup(source, home, journal_id='f' * 32, activation=None)
        seal_source_backup(source, journal_id='f' * 32)
        observed, _roots = observe_relocation_artifacts(budget)
    return tuple(item for item in observed if item.owner == 'relocation')


def _database_observations(home):
    from daecore.admission.cache import AdmissionCachedDecision, AdmissionDecisionCache
    from daecore.daemon_process.database_observation import observe_databases
    from daecore.resources import measure_resources
    from daecore.resources.artifacts import build_observation

    cache = AdmissionDecisionCache(home / 'admission' / 'decisions.sqlite3')
    assert cache.store('a' * 64, 'b' * 64, AdmissionCachedDecision('admit', 'stage3', 'example', .8, False))
    empty = build_observation((), budget=ObservationBudget())
    observed = observe_databases(SimpleNamespace(index_path=home / 'index.db'), home, empty)
    assert observed['state'] == 'available', observed['issues']
    _, items = measure_resources((('Decisions', cache.path.parent),), artifacts=tuple(
        ArtifactObservation.from_dict(item) for item in observed['items']))
    return items


def recovery_gallery():
    """Current owner output shared by status, Doctor and restore previews."""
    gib = 1024**3
    with TemporaryDirectory(prefix='daecore-gallery-') as temporary:
        home = Path(temporary) / 'home'
        control = Path(temporary) / ('DaecoreControl' if os.name == 'nt' else 'daecore-control') / 'control' / 'runtime-use'
        _populate(home, control)
        # A rendering fixture has no latency contract. Keep the real readers
        # and entry limits, but do not turn CI scheduling or fixture creation
        # time into a different screen. Production budget behavior has its own tests.
        budget = ObservationBudget(seconds=float('inf'))
        runtimes = tuple(observe_runtime_artifacts(home, budget))
        models = _model_observations(home, budget)
        indexes = _index_observations(home, budget)
        relocations = _relocation_observations(home, budget)
        databases = _database_observations(home)
        root = home / 'recovery' / 'checkpoints'
        declared = read_managed(root, None, home=home, authenticate=False)
        authenticated = read_managed(root, MASTER_KEY, home=home)
        issues = (*budget.issues, *declared.issues, *authenticated.issues)
        assert not issues, issues

        def display_path(path):
            if Path(path) == home.parent / 'previous-home':
                return DISPLAY_HOME.parent / 'daecore-previous'
            return DISPLAY_HOME / Path(path).relative_to(home)

        def display(item):
            path = str(display_path(item.path))
            runtime = item.owner == 'runtimes'
            ordinary = 2 * gib if item.owner == 'relocation' else gib // 4
            size = ArtifactSize(logical=4 * gib if runtime else ordinary,
                                unique=3 * gib if runtime else ordinary,
                                allocated=5 * gib // 2 if runtime else ordinary,
                                shared=2 * gib if runtime else 0, complete=True)
            verification = replace(item.verification, at=OBSERVED_AT.isoformat()) if item.verification.at else item.verification
            return replace(item, path=path, identity=path if item.identity == item.path else item.identity,
                           verification=verification, size=item.size if item.database else size,
                           members=tuple(str(display_path(member)) for member in item.members))

        observation = {
            'state': 'available', 'observed_at': OBSERVED_AT.isoformat(),
            'items': [display(item).as_dict() for item in (*runtimes, *models, *indexes, *relocations, *databases, *declared.artifacts)], 'issues': [],
        }
        disk = {
            'state': 'available', 'observed_at': OBSERVED_AT.isoformat(),
            'logical_file_bytes': 49 * gib // 4, 'unique_file_bytes': 41 * gib // 4,
            'allocated_bytes': 37 * gib // 4, 'shared_allocated_bytes': 4 * gib,
            'categories': {'Runtimes': 6 * gib, 'Models': 3 * gib // 4, 'Recovery': 3 * gib // 4, 'Memory': gib // 4,
                           'Indexes': gib // 2, 'Relocation copies': 2 * gib},
            'files': 100, 'file_paths': 120, 'entries': 150, 'duration_ms': 15.0,
            'roots': [DISPLAY_HOME.as_posix(), (DISPLAY_HOME.parent / 'daecore-previous').as_posix()], 'issues': [],
        }
        # Validate the same current contract the cache publisher enforces.
        resources = json.loads(encode_resources(disk=disk, hardware=[], artifacts=observation))
        census = replace(authenticated,
                         entries=tuple(replace(entry, path=display_path(entry.path)) for entry in authenticated.entries),
                         artifacts=tuple(display(item) for item in authenticated.artifacts),
                         outcomes=tuple(replace(item, path=display_path(item.path)) for item in authenticated.outcomes))
        return SimpleNamespace(resources=resources, census=census, home=DISPLAY_HOME)
