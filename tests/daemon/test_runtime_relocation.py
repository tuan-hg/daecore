"""Managed runtime selection and portability at the runtime owner's interface."""
import json
from pathlib import Path

import pytest

from daecore import home_pointer
from daecore.daemon.runtime import (
    enroll_runtime,
    record_runtime_outcome,
    relocation_runtimes,
    runtime_relocation_changes,
)
from daecore.inference.profile import load_state
from daecore.package_install import create_runtime, runtime_executable
from tests._helpers.execution_profile import write_execution_profile

# These tests are about the copy; on one drive a move renames the folder unless told otherwise.
pytestmark = pytest.mark.usefixtures('moves_copy')


def test_runtime_relocation_keeps_each_selector_bound_to_its_copied_runtime(tmp_path, monkeypatch):
    source, target = tmp_path / 'source', tmp_path / 'target'
    home_pointer.record_home(source)
    runtimes = {name: source / 'runtime' / f'daecore-{version}'
                for name, version in (('current', 'new'), ('current.rollback', 'old'))}
    for name, runtime in runtimes.items():
        create_runtime(runtime, initialize=enroll_runtime)
        record_runtime_outcome(runtime, verified=True)
        (runtime.parent / name).write_text(str(runtime), encoding='utf-8')
    assert relocation_runtimes(source) == tuple(sorted(runtimes.values()))
    changes = runtime_relocation_changes(source, target)
    assert {item.relative_path for item in changes} == {'runtime/current', 'runtime/current.rollback'}
    assert {item.relative_path: Path(item.contents.decode('utf-8')) for item in changes} == {
        f'runtime/{name}': target / runtime.relative_to(source) for name, runtime in runtimes.items()}
    assert all((source / 'runtime' / name).read_text(encoding='utf-8') == str(runtime)
               for name, runtime in runtimes.items())
    assert not target.exists()


def test_runtime_relocation_refuses_nonportable_layout_without_changing_it(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    home_pointer.record_home(source)
    runtime = source / 'runtime' / 'daecore-test'
    create_runtime(runtime, initialize=enroll_runtime)
    config = runtime / 'pyvenv.cfg'
    raw = config.read_bytes().replace(b'relocatable = true', b'relocatable = false')
    config.write_bytes(raw)
    with pytest.raises(OSError, match='layout cannot be relocated'):
        relocation_runtimes(source)
    assert config.read_bytes() == raw


def test_no_managed_runtime_needs_no_runtime_relocation(tmp_path):
    assert relocation_runtimes(tmp_path) == ()
    assert runtime_relocation_changes(tmp_path, tmp_path / 'new') == ()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize('source_kind', ['local', 'artifact'])
def test_payload_relocation_keeps_original_runtime_and_selects_the_copy(tmp_path, monkeypatch, source_kind):
    import subprocess

    from daecore.daemon.relocation.copy import read_relocation_record
    from daecore.daemon.relocation.mover import move_home_payload
    from daecore.daemon.relocation.planning import plan_relocate_home
    from daecore.daemon.relocation.state import read_final_receipt
    from daecore.daemon.update.state import UpdateState, read_update_state, update_state_payload
    from daecore.package_install import runtime_executable
    from daecore.relay_support.runtime_selection import read_runtime_pointer
    from daecore.subprocesses import no_window_kwargs

    source, target = tmp_path / 'source', tmp_path / 'target'
    home_pointer.record_home(source)
    runtime = source / 'runtime' / 'daecore-test'
    create_runtime(runtime, initialize=enroll_runtime)
    record_runtime_outcome(runtime, verified=True)
    (runtime.parent / 'current').write_text(str(runtime), encoding='utf-8')
    origin = source / ('local-tree' if source_kind == 'local' else 'package.whl')
    if source_kind == 'local':
        origin.mkdir()
        (origin / 'pyproject.toml').write_bytes(b'[project]\nname="local-source"\n')
    else:
        origin.write_bytes(b'historical artifact')
    provenance = UpdateState(source_kind, '0.2.0', str(runtime), source_path=str(origin), source_hash='a' * 64)
    (source / 'update-state.json').write_text(json.dumps(update_state_payload(provenance)), encoding='utf-8')
    write_execution_profile(runtime_target=runtime, home=source)
    profile_before = (source / 'execution-profile.json').read_bytes()
    result = move_home_payload(plan_relocate_home(source, target))
    assert result.moved, result.detail
    moved = target / 'runtime' / runtime.name
    assert read_runtime_pointer(target / 'runtime' / 'current') == moved
    assert load_state(target).record.active_runtime['runtime_target'] == str(moved)
    assert (source / 'execution-profile.json').read_bytes() == profile_before
    assert read_relocation_record(read_final_receipt(target).journal_id)['target'] == str(target)
    assert read_update_state(target / 'update-state.json').runtime_target == str(moved)
    copied_state = read_update_state(target / 'update-state.json')
    assert copied_state.source_path == (str(target / 'local-tree') if source_kind == 'local' else str(origin))
    assert copied_state.source_hash == provenance.source_hash
    assert read_update_state(source / 'update-state.json') == provenance
    assert runtime_executable(runtime, 'python').exists()
    for root in (runtime, moved):
        probe = subprocess.run([str(runtime_executable(root, 'python')), '-I', '-B', '-c',
                                'import sys; print(sys.prefix); print(sys._daecore_runtime_pin is not None)'],
                               capture_output=True, text=True, check=True, **no_window_kwargs())
        prefix, pinned = probe.stdout.strip().splitlines()
        assert Path(prefix).resolve() == root.resolve()
        assert pinned == 'True'


def test_local_update_source_moves_even_when_the_recorded_runtime_is_external(tmp_path, monkeypatch):
    from daecore.daemon.relocation.mover import move_home_payload
    from daecore.daemon.relocation.planning import plan_relocate_home
    from daecore.daemon.update.state import UpdateState, read_update_state, update_state_payload

    source, target = tmp_path / 'source', tmp_path / 'target'
    origin = source / 'local-tree'
    origin.mkdir(parents=True)
    (origin / 'pyproject.toml').write_bytes(b'[project]\nname="local-source"\n')
    home_pointer.record_home(source)
    state = UpdateState('local', '0.2.0', str(tmp_path / 'separate-seed'),
                        source_path=str(origin), source_hash='a' * 64, source_revision='b' * 40)
    (source / 'update-state.json').write_text(json.dumps(update_state_payload(state)), encoding='utf-8')
    moved = move_home_payload(plan_relocate_home(source, target))
    assert moved.moved, moved.detail
    copied = read_update_state(target / 'update-state.json')
    assert copied.runtime_target == state.runtime_target
    assert copied.source_path == str(target / 'local-tree')
    assert copied.source_revision == state.source_revision
    assert (Path(copied.source_path) / 'pyproject.toml').read_bytes() == (origin / 'pyproject.toml').read_bytes()


def test_a_profile_naming_an_unknown_runtime_in_the_home_refuses_relocation(tmp_path):
    from daecore.daemon.relocation.planning import plan_relocate_home

    source = tmp_path / 'source'
    source.mkdir()
    home_pointer.record_home(source)
    write_execution_profile(runtime_target=source / 'runtime' / 'not-a-runtime', home=source)
    plan = plan_relocate_home(source, tmp_path / 'target')
    assert not plan.allowed and 'outside the verified relocation set' in plan.reason


def test_pending_update_refuses_relocation_before_creating_a_backup(tmp_path, monkeypatch):
    from daecore.daemon.relocation.planning import plan_relocate_home

    source = tmp_path / 'source'
    source.mkdir()
    home_pointer.record_home(source)
    (source / 'pending-update-state.json').write_bytes(b'{}')
    plan = plan_relocate_home(source, tmp_path / 'target')
    assert not plan.allowed and 'unfinished update' in plan.reason
    assert list(source.iterdir()) == [source / 'pending-update-state.json']


@pytest.mark.parametrize('unknown_content', [False, True])
def test_relocation_omits_only_wholly_recognized_runtime_caches(tmp_path, monkeypatch, unknown_content):
    from daecore.daemon.relocation.mover import move_home_payload
    from daecore.daemon.relocation.planning import plan_relocate_home

    source, target = tmp_path / 'source', tmp_path / 'target'
    home_pointer.record_home(source)
    runtime = source / 'runtime/daecore-test'
    create_runtime(runtime, initialize=enroll_runtime)
    record_runtime_outcome(runtime, verified=True)
    cache = runtime / 'package/__pycache__'
    cache.mkdir(parents=True)
    (cache / 'module.cpython-314.pyc').write_bytes(b'disposable fixture bytecode')
    if unknown_content:
        (cache / 'operator-note').write_bytes(b'preserved data')
    moved = move_home_payload(plan_relocate_home(source, target))
    assert moved.moved, moved.detail
    copied_cache = target / cache.relative_to(source)
    assert copied_cache.exists() is unknown_content
    if unknown_content:
        assert (copied_cache / 'operator-note').read_bytes() == b'preserved data'
    assert (cache / 'module.cpython-314.pyc').is_file()


def test_relocation_leaves_the_package_cache_behind(tmp_path, monkeypatch):
    from daecore.daemon.relocation.mover import move_home_payload
    from daecore.daemon.relocation.planning import plan_relocate_home
    from daecore.package_install import PACKAGE_CACHE_NAME

    source, target = tmp_path / 'source', tmp_path / 'target'
    home_pointer.record_home(source)
    runtime = source / 'runtime/daecore-test'
    create_runtime(runtime, initialize=enroll_runtime)
    record_runtime_outcome(runtime, verified=True)
    cached = source / 'runtime' / PACKAGE_CACHE_NAME / 'archive-v0/entry/package.py'
    cached.parent.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(b'a cached package file')
    moved = move_home_payload(plan_relocate_home(source, target))
    assert moved.moved, moved.detail
    assert not (target / 'runtime' / PACKAGE_CACHE_NAME).exists()
    assert runtime_executable(target / runtime.relative_to(source), 'python').is_file()
    assert cached.is_file()


def test_executing_original_can_import_after_copy_without_making_the_copy_look_changed(tmp_path, monkeypatch):
    """A runtime still running from the source writes bytecode there; an undone move must still
    see the copy as holding nothing the source lacks."""
    import subprocess

    from daecore.daemon.relocation.copy import target_is_redundant
    from daecore.daemon.relocation.mover import move_home_payload
    from daecore.daemon.relocation.planning import plan_relocate_home
    from daecore.daemon.relocation.state import read_final_receipt
    from daecore.subprocesses import no_window_kwargs

    source, target = tmp_path / 'source', tmp_path / 'target'
    home_pointer.record_home(source)
    runtime = source / 'runtime/daecore-test'
    create_runtime(runtime, initialize=enroll_runtime)
    record_runtime_outcome(runtime, verified=True)
    sites = [path for path in runtime.rglob('site-packages') if path.is_dir()]
    assert len(sites) == 1
    (sites[0] / 'delayed_import.py').write_bytes(b'VALUE = "imported after relocation"\n')
    child = subprocess.Popen(
        [str(runtime_executable(runtime, 'python')), '-I', '-c',
         'print("ready",flush=True); input(); import delayed_import; print(delayed_import.VALUE,flush=True)'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, **no_window_kwargs(),
    )
    try:
        assert child.stdout.readline().strip() == 'ready'
        moved = move_home_payload(plan_relocate_home(source, target))
        assert moved.moved, moved.detail
        output, errors = child.communicate('\n', timeout=30)
        assert child.returncode == 0, errors
        assert output.strip() == 'imported after relocation'
        assert list((sites[0] / '__pycache__').glob('delayed_import.cpython-*.pyc'))
        journal_id = read_final_receipt(target).journal_id
        assert target_is_redundant(source, target, journal_id=journal_id)
        (target / 'accepted-later').write_bytes(b'something the source never held')
        assert not target_is_redundant(source, target, journal_id=journal_id)
    finally:
        if child.poll() is None:
            child.kill()
        child.wait(timeout=10)


@pytest.mark.parametrize('location', ['default', 'external'])
def test_model_ownership_follows_real_copied_runtime_and_survives_rollback(tmp_path, monkeypatch, location):
    """Models in the home move with it; a model folder named elsewhere stays where it is.

    A folder named explicitly inside the home is refused before any move, because the variable
    would still name the old folder afterwards.
    """
    import hashlib
    import sys

    from daecore.daemon.relocation.mover import move_home_payload
    from daecore.daemon.relocation.planning import plan_relocate_home
    from daecore.inference.model.assets import ArtifactFile, ManagedBundle
    from daecore.inference.model.cache import inspect_model_cache, record_runtime_lease
    from daecore.inference.model.staging import stage_managed_bundle
    from daecore.paths import models_home

    source, target = tmp_path / 'source', tmp_path / 'target'
    home_pointer.record_home(source)
    if location == 'default':
        monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    else:
        monkeypatch.setenv('DAECORE_MODELS_HOME', str(tmp_path / 'shared'))
    runtime = source / 'runtime/daecore-test'
    create_runtime(runtime, initialize=enroll_runtime)
    record_runtime_outcome(runtime, verified=True)
    content = b'verified model fixture'
    bundle = ManagedBundle('embedder', 'example/repo', 'a' * 40,
                           (ArtifactFile('model.onnx', 'model.onnx', hashlib.sha256(content).hexdigest(), len(content)),))

    def download(_repo, filename, *, local_dir, **_kwargs):
        path = Path(local_dir) / filename
        path.write_bytes(content)
        return str(path)

    monkeypatch.setattr('huggingface_hub.hf_hub_download', download)
    stage_managed_bundle(bundle, quiet=True)
    original_lease = record_runtime_lease((bundle,), runtime_path=runtime)
    original_bytes = original_lease.read_bytes()
    plan = plan_relocate_home(source, target)
    moved = move_home_payload(plan)
    assert moved.moved, moved.detail
    copied_runtime = target / runtime.relative_to(source)
    home_pointer.record_home(target)
    leases = [json.loads(path.read_bytes()) for path in (models_home() / 'leases').glob('*.json')]
    assert {entry['runtime_path'] for entry in leases} == {str(runtime), str(copied_runtime)}
    assert original_lease.read_bytes() == original_bytes
    with monkeypatch.context() as current_runtime:
        current_runtime.setattr(sys, 'prefix', str(copied_runtime))
        snapshot = inspect_model_cache(runtime_targets=lambda: (copied_runtime,))
    assert snapshot.protected_bundles == 1
    assert not snapshot.blockers
    # Source and target runtime leases are deliberately retained together: an undone move
    # never touches the source, so a still-running copy keeps its lease.
    assert original_lease.read_bytes() == original_bytes


def test_copied_diagnostic_identity_changes_but_retention_evidence_does_not(tmp_path, monkeypatch):
    from daecore.daemon.relocation.mover import move_home_payload
    from daecore.daemon.relocation.planning import plan_relocate_home
    from daecore.storage.index import diagnostics
    from tests._helpers.index_diagnostics import write_diagnostic

    source, target = tmp_path / 'source', tmp_path / 'target'
    source.mkdir()
    home_pointer.record_home(source)
    original = write_diagnostic(source / 'index.db', sidecars={'-wal': 'WAL diagnostic'})
    original_bytes = original.path.read_bytes()
    result = move_home_payload(plan_relocate_home(source, target))
    assert result.moved, result.detail
    copied = diagnostics.read_record(target / 'index.db', target / original.path.relative_to(source))
    assert copied.evidence == original.evidence
    assert copied.retention == original.retention
    assert {key: value for key, value in copied.value.items() if key != 'members'} == {
        key: value for key, value in original.value.items() if key != 'members'}
    for member in copied.value['members']:
        assert tuple(member['identity']) == diagnostics.file_identity(Path(str(copied.primary) + member['suffix']))
    assert copied.value['members'] != original.value['members']
    assert original.path.read_bytes() == original_bytes
