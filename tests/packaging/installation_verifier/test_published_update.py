"""The published-update profile: its local index, and what its exercise accepts as success."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from installation_verifier import (
    local_index,
    payload_identity,
    published_update,
    runner,
    update_drills,
)

from tests._helpers.wheels import minimal_wheel

ROOT = Path(__file__).resolve().parents[3]


def _wheel(folder: Path, name: str, version: str) -> Path:
    return minimal_wheel(folder, name, version)


def _install(tmp_path: Path, index: str, *, default_index: Path) -> str:
    target = tmp_path / 'installed'
    subprocess.run(
        [sys.executable, '-m', 'uv', 'pip', 'install', '--no-config', '--python', sys.executable, '--no-deps',
         '--target', str(target), 'demopkg'],
        check=True, capture_output=True, cwd=tmp_path,
        env={**_inherited(), 'UV_INDEX': index, 'UV_DEFAULT_INDEX': default_index.as_uri(),
             'UV_CACHE_DIR': str(tmp_path / 'cache')},
    )
    return (target / 'demopkg' / '__init__.py').read_text(encoding='utf-8')


def _inherited() -> dict[str, str]:
    import os

    return {name: value for name, value in os.environ.items() if not name.startswith('UV_')}


def test_the_local_index_gives_uv_the_newest_wheel_ahead_of_its_default_index(tmp_path) -> None:
    wheels = tmp_path / 'wheels'
    older, newer = _wheel(wheels, 'demopkg', '1.0.0'), _wheel(wheels, 'demopkg', '2.0.0')
    elsewhere = tmp_path / 'elsewhere'
    higher = _wheel(tmp_path / 'other', 'demopkg', '9.0.0')
    local_index.write_index(elsewhere, [higher])

    index = local_index.write_index(tmp_path / 'index', [older, newer])

    assert _install(tmp_path, index, default_index=elsewhere) == "VERSION = '2.0.0'\n"


def test_launcher_refreshes_the_same_index_when_a_new_release_appears(tmp_path, monkeypatch):
    import shutil

    import _daecore_entry as launcher

    uv = launcher.seed_uv()
    assert uv
    index = tmp_path / 'index'
    versions = ['1.0.0', '2.0.0']
    wheels = [_wheel(tmp_path / 'wheels', 'daecore', version) for version in versions]
    monkeypatch.setenv('UV_INDEX', local_index.write_index(index, wheels[:1]))
    monkeypatch.setenv('UV_DEFAULT_INDEX', index.as_uri())
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))

    for number, version in enumerate(versions):
        if number:
            updated = tmp_path / 'updated'
            local_index.write_index(updated, wheels)
            shutil.copytree(updated, index, dirs_exist_ok=True)
        staging = tmp_path / f'staging-{number}'
        staging.mkdir()
        assert launcher.stage_release(uv, None, staging) is None
        assert (staging / 'release' / f'daecore-{version}.dist-info' / 'METADATA').is_file()


def test_an_index_folder_that_exists_is_refused_rather_than_merged(tmp_path) -> None:
    (tmp_path / 'index').mkdir()
    with pytest.raises(FileExistsError):
        local_index.write_index(tmp_path / 'index', [_wheel(tmp_path, 'demopkg', '1.0.0')])


class _Drive:
    """Plain update's replies and the runtime they leave behind."""

    def __init__(self, *outcomes, workspace=None):
        self.outcomes = list(outcomes)
        self.steps = {}
        self.retained = []
        self.active = Path('runtime/python')
        self.box = SimpleNamespace(workspace=workspace)
        self.project_settings_during_run = []

    def run(self, *args, **_options):
        if self.box.workspace is not None:
            self.project_settings_during_run.append((self.box.workspace / 'uv.toml').is_file())
        return self.outcomes.pop(0)

    def active_runtime_python(self):
        return self.active

    def step(self, name, outcome, **_options):
        self.steps[name] = outcome.ok

    def record(self, name, *, status, **_options):
        self.steps[name] = status

    def retain_for_diagnosis(self, outcome):
        self.retained.append(outcome)


def _outcome(*, ok=True, stdout='') -> SimpleNamespace:
    return SimpleNamespace(ok=ok, stdout=stdout, stderr='', receipt_evidence=dict)


def test_a_clean_exit_is_not_enough_when_the_runtime_holds_something_else(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(payload_identity, 'manifest_payload_identity', lambda _manifest: 'expected')
    monkeypatch.setattr(payload_identity, 'installed_payload_identity', lambda _python: 'something else')
    monkeypatch.setattr(update_drills, 'real_search_ran', lambda *_args: True)
    drive = _Drive(_outcome(), workspace=tmp_path)

    assert published_update._update_reaches_candidate(drive, Path('manifest.json')) is None
    assert drive.steps['published_runtime_resolved'] == runner.STATUS_FAILED


def test_the_update_meets_the_hostile_project_and_it_is_gone_after(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(payload_identity, 'manifest_payload_identity', lambda _manifest: 'expected')
    monkeypatch.setattr(payload_identity, 'installed_payload_identity', lambda _python: 'expected')
    monkeypatch.setattr(update_drills, 'real_search_ran', lambda *_args: True)
    drive = _Drive(_outcome(), workspace=tmp_path)

    assert published_update._update_reaches_candidate(drive, Path('manifest.json')) == drive.active
    assert drive.project_settings_during_run == [True]
    assert not (tmp_path / 'uv.toml').exists()


def _journal(tmp_path, folder, *, proof) -> None:
    directory = tmp_path / 'recovery' / 'updates' / folder
    directory.mkdir(parents=True)
    (directory / 'state.json').write_text(json.dumps({'proof': proof}), encoding='utf-8')


@pytest.mark.parametrize(('proof', 'passes'), [
    ({'searched': True}, True),
    ({'searched': False, 'reason': 'nothing is indexed yet'}, False),
    (None, False),
], ids=['searched', 'skipped', 'silent'])
def test_only_the_last_update_saying_it_searched_passes(tmp_path, monkeypatch, proof, passes) -> None:
    monkeypatch.setattr(runner, 'check', lambda _drive, _name, ok, **_options: ok)
    _journal(tmp_path, 'a' * 32, proof=proof)
    drive = SimpleNamespace(box=SimpleNamespace(home=tmp_path))

    assert update_drills.real_search_ran(drive, 'real_search') is passes


def test_a_failed_update_never_claims_the_runtime_it_did_not_reach(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(payload_identity, 'manifest_payload_identity', lambda _manifest: 'expected')
    monkeypatch.setattr(payload_identity, 'installed_payload_identity', lambda _python: 'expected')
    drive = _Drive(_outcome(ok=False), workspace=tmp_path)

    assert published_update._update_reaches_candidate(drive, Path('manifest.json')) is None
    assert 'published_runtime_resolved' not in drive.steps


@pytest.mark.parametrize(('stdout', 'payloads', 'expected'), [
    ('Daecore is already up to date', ('same', 'same'), runner.STATUS_PASSED),
    ('Updated', ('same', 'same'), runner.STATUS_FAILED),
    ('Daecore is already up to date', ('same', 'changed'), runner.STATUS_FAILED),
])
def test_a_second_update_must_say_so_and_change_nothing(monkeypatch, stdout, payloads, expected) -> None:
    observed = iter(payloads)
    monkeypatch.setattr(payload_identity, 'installed_payload_identity', lambda _python: next(observed))
    drive = _Drive(_outcome(stdout=stdout))

    published_update._second_update_is_a_noop(drive)

    assert drive.steps['published_update_noop'] == expected


def test_the_pair_builder_can_set_the_version_in_the_real_version_file() -> None:
    spec = importlib.util.spec_from_file_location('build_update_pair', ROOT / 'scripts' / 'build_update_pair.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    text = (ROOT / 'src' / 'daecore' / '_version.py').read_text(encoding='utf-8')

    updated, replaced = module._VERSION.subn('__version__ = "9.9.9"', text)

    assert replaced == 1
    assert '__version__ = "9.9.9"' in updated


@pytest.mark.parametrize('folder', ['tools', 'uv-default', None], ids=['tool-folder', 'uv-default', 'clean'])
def test_a_python_anywhere_on_path_is_a_trace(tmp_path, monkeypatch, folder) -> None:
    """A Python shim counts wherever uv or the tool installer would put one, not only in the tool folder."""
    monkeypatch.setattr(runner, 'check', lambda _drive, _name, ok, **_options: ok)
    monkeypatch.setattr(published_update.subprocess, 'run', lambda *_args, **_kwargs: SimpleNamespace(stdout=''))
    profile = tmp_path / 'profile'
    box = SimpleNamespace(bin_dir=tmp_path / 'bin', profile=profile)
    box.bin_dir.mkdir()
    published_update.sandbox.managed_python_root(box).mkdir(parents=True)
    folders = {'tools': box.bin_dir, 'uv-default': profile / '.local' / 'bin'}
    if folder is not None:
        folders[folder].mkdir(parents=True, exist_ok=True)
        (folders[folder] / 'python3.14.exe').write_bytes(b'')
    drive = SimpleNamespace(box=box, child_environment=lambda: {
        'USERPROFILE': str(profile), 'HOME': str(profile), 'XDG_DATA_HOME': str(profile / '.local' / 'share'),
    })

    assert published_update._managed_python_left_no_trace(drive) is (folder is None)


def test_a_plain_update_that_failed_before_its_boundary_is_not_a_proven_crash(tmp_path) -> None:
    """Exit 1 alone is any failure; only the journal the crash left proves the boundary was reached."""
    rows = []
    commands = []

    def run(*command, **options):
        commands.append((command, options['crash_at']))
        return SimpleNamespace(returncode=1, receipt_evidence=dict)

    drive = SimpleNamespace(box=SimpleNamespace(home=tmp_path), run=run,
                            record=lambda name, **fields: rows.append((name, fields)))

    assert update_drills.record_interruption(drive, 'update-data-verified', pin_dependencies=False) is False
    assert commands == [(('update',), 'update-data-verified')]
    assert rows[0][0] == 'candidate_update_interrupted' and rows[0][1]['status'] == runner.STATUS_FAILED
