"""Artifact disclosure preserves evidence without becoming operation authority."""
from __future__ import annotations

import io
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.artifact_observation import ArtifactObservation, ObservationBudget
from daecore.backup.checkpoint.inventory import observe_managed
from daecore.daemon_process.resource_observation import collect_artifacts, refresh_resources
from daecore.resources import FILENAME, read_resources
from daecore.resources.artifacts import render_retained, validate_observation
from tests._helpers.checkpoints import write_empty_managed_checkpoint


def _snapshot(root):
    return {str(path.relative_to(root)): (path.read_bytes(), path.stat().st_mtime_ns)
            if path.is_file() else None for path in root.rglob('*')}


def _environment(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(tmp_path / 'models'))
    return home, SimpleNamespace(index_path=home / 'index.db')


def _publish(config, monkeypatch):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    monkeypatch.setattr('daecore.daemon.runtime.inspect_seed_launcher', lambda: SimpleNamespace(seed_venv=None))
    monkeypatch.setattr('daecore.inference.profile.probe_hardware', lambda: None)
    monkeypatch.setattr('daecore.inference.system.system_details', lambda _: ())
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['daemon-scheduler'], initiator=Initiator.SCHEDULER):
        return refresh_resources(config, checkpoint_observer=observe_managed)


def test_a_database_read_that_ran_late_asks_for_a_quick_retry(tmp_path, monkeypatch):
    _home, config = _environment(tmp_path, monkeypatch)
    late = ObservationBudget()
    late.read_ran_late = True
    monkeypatch.setattr('daecore.daemon_process.database_observation.database_budget', lambda: late)

    assert _publish(config, monkeypatch) is True


@pytest.mark.parametrize(('budget', 'cut_short'), [
    ({}, False),
    ({'seconds': 0}, True),
    ({'entries': 0}, False),
])
def test_only_a_census_its_time_limit_cut_short_asks_for_a_quick_retry(tmp_path, monkeypatch, budget, cut_short):
    """A busy daemon clears within seconds; an entry limit would only repeat."""
    home, config = _environment(tmp_path, monkeypatch)
    monkeypatch.setattr('daecore.daemon_process.resource_observation.ObservationBudget', lambda: ObservationBudget(**budget))

    assert _publish(config, monkeypatch) is cut_short
    assert read_resources(home)['artifacts']['state'] == ('available' if not budget else 'partial')


def test_a_slow_artifact_collection_leaves_database_observation_its_own_time(tmp_path, monkeypatch):
    """The database census budget starts with that census, not with the whole pass."""
    from daecore.daemon_process import resource_observation

    home, config = _environment(tmp_path, monkeypatch)
    now = [time.monotonic()]
    monkeypatch.setattr('daecore.artifact_observation.time', SimpleNamespace(monotonic=lambda: now[0]))
    collect = resource_observation.collect_artifacts

    def slow_collection(*args, **kwargs):
        collection = collect(*args, **kwargs)
        now[0] += 2.5  # longer than the database budget
        return collection

    monkeypatch.setattr(resource_observation, 'collect_artifacts', slow_collection)

    assert _publish(config, monkeypatch) is False
    assert read_resources(home)['artifacts']['state'] == 'available'


def test_background_observation_never_opens_storage_or_resolves_keys(tmp_path, monkeypatch):
    home, config = _environment(tmp_path, monkeypatch)
    cp = home / 'recovery' / 'checkpoints' / 'cp-current'
    write_empty_managed_checkpoint(cp, cp.name, datetime.now(UTC), 'a' * 64)
    broken = cp.parent / 'cp-broken'
    broken.mkdir()
    (broken / 'manifest.json').write_text('{}', encoding='utf-8')
    runtimes = [home / 'runtime' / f'daecore-1.0-{suffix}' for suffix in ('one', 'two')]
    for runtime in runtimes:
        metadata = runtime / 'Lib' / 'site-packages' / 'daecore-1.0.dist-info'
        metadata.mkdir(parents=True)
        (metadata / 'METADATA').write_text('Name: daecore\nVersion: 1.0\n', encoding='utf-8')
    (home / 'runtime' / 'current').write_text(str(runtimes[0]), encoding='utf-8')
    (home / 'runtime' / 'current.rollback').write_text(str(runtimes[0]), encoding='utf-8')
    config.index_path.write_bytes(b'deliberately not a database')
    update = home / 'recovery' / 'updates' / ('a' * 32)
    update.mkdir(parents=True)
    before = _snapshot(home)

    def forbidden(*_args, **_kwargs):
        pytest.fail('observation entered a key, storage or publication boundary')

    monkeypatch.setattr('daecore.security.key_material.resolve_master', forbidden)
    monkeypatch.setattr('daecore.storage.database.open_encrypted_db', forbidden)
    monkeypatch.setattr(Path, 'mkdir', forbidden)
    value = collect_artifacts(config, home, checkpoint_observer=observe_managed).observation
    validate_observation(value)
    items = {item['path']: item for item in value['items']}
    assert items[str(cp)]['verification']['state'] == 'metadata'
    assert 'authenticity' in items[str(cp)]['verification']['scope']
    assert items[str(broken)]['compatibility'] == 'unsupported'
    assert items[str(runtimes[0])]['role'] == 'active_runtime'
    assert items[str(runtimes[1])]['role'] == 'retained_runtime'
    assert items[str(runtimes[0])]['identity'] != items[str(runtimes[1])]['identity']
    assert all(items[str(path)]['version'] == '1.0' for path in runtimes)
    assert items[str(config.index_path)]['role'] == 'active_index'
    assert items[str(update)]['cleanup'] == 'protected'
    rendered = io.StringIO()
    render_retained(value, stream=rendered)
    assert 'unrecognized file' in rendered.getvalue() and 'unsupported format' in rendered.getvalue()
    assert _snapshot(home) == before


def test_artifact_and_total_sizes_share_one_hardlink_census(tmp_path, monkeypatch):
    home, config = _environment(tmp_path, monkeypatch)
    recovery = home / 'recovery' / 'damaged-original'
    recovery.mkdir(parents=True)
    payload = recovery / 'memory'
    payload.write_bytes(b'x' * 8192)
    os.link(payload, recovery / 'alias')
    os.link(payload, tmp_path / 'outside-observed-roots')
    before = _snapshot(recovery)
    _publish(config, monkeypatch)
    value = read_resources(home)
    assert value['disk']['state'] == 'available'
    assert value['disk']['logical_file_bytes'] - value['disk']['unique_file_bytes'] == 8192
    assert value['disk']['categories']['Recovery'] == 8192
    item, = value['artifacts']['items']
    assert item['size']['logical'] == 16384 and item['size']['unique'] == 8192
    assert 0 < item['size']['allocated'] <= value['disk']['allocated_bytes']
    assert item['size']['shared'] == value['disk']['shared_allocated_bytes']
    assert item['size']['shared'] > 0 and item['size']['reclaimable'] is None
    assert item['size']['complete'] and item['cleanup'] == 'protected'
    assert _snapshot(recovery) == before


def test_the_census_counts_the_managed_python_and_other_per_user_files(tmp_path, monkeypatch):
    from _daecore_entry import managed_python_root

    home, config = _environment(tmp_path, monkeypatch)
    if os.name != 'nt':
        monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'data'))
        monkeypatch.setenv('HOME', str(tmp_path / 'user'))
    exact = managed_python_root() / 'cpython-3.14.10-test'
    exact.mkdir(parents=True)
    (exact / 'python').write_bytes(b'p' * 300)
    (managed_python_root().parent / 'left-behind').write_bytes(b'o' * 20)
    _publish(config, monkeypatch)
    disk = read_resources(home)['disk']
    assert disk['state'] == 'available'
    assert disk['categories']['Runtimes'] == 300 and disk['categories']['Other Daecore files'] == 20


def test_cache_validation_rejects_old_and_incoherent_evidence_without_refresh(tmp_path, monkeypatch):
    home, config = _environment(tmp_path, monkeypatch)
    recovery = home / 'backups' / 'copy'
    recovery.mkdir(parents=True)
    _publish(config, monkeypatch)
    original = json.loads((home / FILENAME).read_bytes())
    assert original['artifacts']['items']
    monkeypatch.setattr('daecore.daemon_process.resource_observation.refresh_resources', lambda *_: pytest.fail('foreground refresh'))
    for fault in ('old-schema', 'relative-path', 'boolean-size', 'impossible-allocation'):
        value = json.loads(json.dumps(original))
        item = value['artifacts']['items'][0]
        if fault == 'old-schema':
            value['schema'] = 1
        elif fault == 'relative-path':
            item['path'] = '../outside'
        elif fault == 'boolean-size':
            item['size']['logical'] = True
        else:
            item['size']['shared'] = item['size']['allocated'] + 1
        (home / FILENAME).write_text(json.dumps(value), encoding='utf-8')
        assert read_resources(home)['artifacts']['state'] == 'unavailable', fault


def test_small_observation_budget_discloses_coverage_and_preserves_files(tmp_path, monkeypatch):
    home, config = _environment(tmp_path, monkeypatch)
    for suffix in range(4):
        (home / 'recovery' / 'updates' / str(suffix)).mkdir(parents=True)
    before = _snapshot(home)
    result = collect_artifacts(config, home, checkpoint_observer=observe_managed, budget=ObservationBudget(entries=1)).observation
    assert result['state'] == 'partial'
    assert any('budget' in issue for issue in result['issues'])
    assert _snapshot(home) == before


def test_unknown_index_residue_and_orphaned_sidecars_are_visible(tmp_path, monkeypatch):
    home, config = _environment(tmp_path, monkeypatch)
    unknown = home / 'index.db.unknown'
    orphan = home / 'index.db.gen-0007-wal'
    unknown.write_bytes(b'unknown retained data')
    orphan.write_bytes(b'orphaned sidecar')
    config.index_path.write_bytes(b'primary index')
    companion = home / 'index.db-wal'
    companion.write_bytes(b'current sidecar')
    shared = home / ('index.db.objects-' + 'a' * 32 + '.enc')
    shared.write_bytes(b'shared payload catalog')
    shared_roots = Path(str(shared) + '.roots')
    shared_roots.mkdir()
    before = _snapshot(home)
    value = collect_artifacts(config, home, checkpoint_observer=observe_managed).observation
    items = {item['path']: item for item in value['items']}
    assert items[str(unknown)]['role'] == 'unknown_index_artifact'
    assert items[str(orphan)]['role'] == 'orphaned_index_artifact'
    assert all(items[str(path)]['cleanup'] == 'protected' and items[str(path)]['blockers']
               for path in (unknown, orphan))
    assert str(companion) not in items and str(shared_roots) not in items
    assert str(shared_roots) in items[str(shared)]['members']
    assert _snapshot(home) == before


@pytest.mark.usefixtures('generation_publication_authority')
def test_external_index_counts_current_quarantine_and_nested_diagnostic_evidence(tmp_path, monkeypatch):
    from daecore import resources
    from daecore.storage.index import diagnostics, generations, pointer
    from tests._helpers.index_diagnostics import write_diagnostic

    home, config = _environment(tmp_path, monkeypatch)
    base = tmp_path / 'external' / 'custom.db'
    base.parent.mkdir()
    config.index_path = base
    source = pointer.generation_path(base, 1)
    source.write_bytes(b'failed index bytes' * 1000)
    Path(str(source) + '-wal').write_bytes(b'failed write log' * 1000)
    with generations.generation_lease(base):
        generations.quarantine_next_generation_candidate(base)
    [produced] = list(diagnostics.records(base))
    compact = write_diagnostic(base)
    compact.primary.unlink()
    value = {**compact.value, 'state': 'removed', 'closed_at': compact.value['created_at'] + 8 * 86400}
    compact.path.write_text(json.dumps(value), encoding='utf-8')
    compact.path.rename(compact.path.with_name(compact.path.stem + '.closed.json'))
    unrelated = base.parent / 'unrelated.dat'
    unrelated.write_bytes(b'not part of this index' * 1000)

    collection = collect_artifacts(config, home, checkpoint_observer=observe_managed)
    disk, measured = resources.measure_resources(
        (('Installation', home), *collection.measurement_roots),
        index_family=pointer.index_file_family(base),
        artifacts=tuple(ArtifactObservation.from_dict(row) for row in collection.observation['items']),
    )
    physical = {}
    for root in (home, base.parent, *(path for _category, path in collection.measurement_roots)):
        for path in root.rglob('*'):
            if path.is_file() and path != unrelated:
                info = path.stat()
                physical[info.st_dev, info.st_ino] = info.st_size
    assert disk['unique_file_bytes'] == sum(physical.values())
    assert disk['state'] == 'available', disk['issues']
    [artifact] = [item for item in measured if item.path == str(produced.primary)]
    assert artifact.size.unique == sum(path.stat().st_size for path in (
        produced.primary, Path(str(produced.primary) + '-wal'), produced.path,
    ))
    assert artifact.size.complete


@pytest.mark.parametrize('registered', [True, False])
def test_registered_external_work_is_observed_and_measured_without_collecting(tmp_path, monkeypatch, registered):
    from daecore.daemon.relocation.copy import relocation_work_home
    from daecore.operation_files import WorkArea

    home, config = _environment(tmp_path, monkeypatch)
    area = WorkArea(home, root=tmp_path / WorkArea._publication_name(home))
    with area.allocate('snapshot', state='retained', reason='needed by unfinished recovery') as group:
        group.payload.write_bytes(b'preserve external recovery bytes')
    if not registered:
        registry = home / 'work' / '.publication-roots.json'
        value = json.loads(registry.read_bytes())
        value['roots'][str(area.root)] = None  # Registration interrupted before the root identity was published.
        registry.write_text(json.dumps(value), encoding='utf-8')
    before = _snapshot(tmp_path)
    collection = collect_artifacts(config, home, checkpoint_observer=observe_managed)
    relocation_root = ('Relocation work', WorkArea(relocation_work_home()).root)
    if not registered:
        assert collection.measurement_roots == (relocation_root,)
        assert collection.observation['state'] == 'partial' and collection.observation['items'] == []
        assert 'registration is incomplete' in '; '.join(collection.observation['issues'])
        assert _snapshot(tmp_path) == before
        return
    assert collection.measurement_roots == (('Temporary work', area.root), relocation_root)
    artifact, = collection.observation['items']
    assert artifact['path'] == str(group.path) and artifact['cleanup'] == 'protected'
    assert artifact['retention_reason'] == 'needed by unfinished recovery'
    assert _snapshot(tmp_path) == before
    _publish(config, monkeypatch)
    value = read_resources(home)
    assert str(area.root) in value['disk']['roots']
    artifact, = value['artifacts']['items']
    assert artifact['size']['complete'] and artifact['size']['unique'] >= group.payload.stat().st_size
    assert group.payload.read_bytes() == b'preserve external recovery bytes'


@pytest.mark.parametrize('encoding', ['ascii', 'utf-8'])
def test_retained_files_needing_attention_read_plainly_on_any_terminal(tmp_path, monkeypatch, encoding):
    from daecore.artifact_observation import ArtifactSize

    monkeypatch.setenv('COLUMNS', '32')

    def artifact(name, **changes):
        return ArtifactObservation(**{
            'path': str(tmp_path / name), 'owner': 'runtimes', 'role': 'retained_runtime', 'identity': name,
            'purpose': 'Executable environment', 'compatibility_reason': 'Schema mismatch.',
            'retention_reason': 'A reader still holds this environment.', 'next_action': 'Retry after the reader exits.',
            'size': ArtifactSize(logical=256 << 20, unique=256 << 20), **changes}).as_dict()

    value = {'state': 'available', 'observed_at': '2026-01-01T12:00:00+00:00', 'issues': [], 'items': [
        artifact('old-a', compatibility='incompatible', cleanup='deferred'),
        artifact('old-b', compatibility='incompatible'),
        artifact('held', blockers=('Active process use is unknown; automatic cleanup is blocked.',)),
        artifact('current', role='active_runtime'),
    ]}
    buffer = io.BytesIO()
    with io.TextIOWrapper(buffer, encoding=encoding, errors='strict') as stream:
        render_retained(value, stream=stream)
        stream.flush()
        text = ' '.join(buffer.getvalue().decode(encoding).split())
    # The panel says when the list was checked; this one is months old.
    assert 'Retained files checked ' in text and ' ago (stale)' in text
    # One row per kind and reason, with how many and how much; the full list stays in JSON.
    dot = '·' if encoding == 'utf-8' else '-'
    assert f'retained runtime 2 {dot} 512 MiB {dot} incompatible with this runtime' in text
    assert f'retained runtime 256 MiB {dot} active process use is unknown' in text
    assert '1 more retained file' in text and '`daecore status --json -v` for details' in text
    assert 'current' not in text and 'reader still holds' not in text


def test_an_observation_reads_stale_once_two_refreshes_pass(monkeypatch):
    from datetime import timedelta

    from daecore import time_utils
    from daecore.artifact_observation import REFRESH_SECONDS
    from daecore.resources.artifacts import observed_ago

    instant = datetime(2026, 10, 29, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(time_utils, 'utc_now', lambda: instant)
    two_refreshes = timedelta(seconds=2 * REFRESH_SECONDS)
    assert observed_ago((instant - timedelta(minutes=5)).isoformat()) == '5 min ago'
    assert observed_ago((instant - two_refreshes).isoformat()) == '2 h ago'
    assert observed_ago((instant - two_refreshes - timedelta(seconds=1)).isoformat()) == '2 h ago (stale)'
