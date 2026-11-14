"""Seed-drift detection: the entry stub redirects every invocation to
`runtime/current` and exports its own venv path, so an external
`pipx upgrade`/reinstall changes the seed without changing the pointer —
this probe compares the seed's dist-info version (pure filesystem, nothing
imported from the foreign venv) against the running package and reports the
mismatch that the redirect would otherwise hide forever.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon import runtime  # noqa: E402
from tests._helpers.runtime_targets import make_runtime_target  # noqa: E402


def _seed_venv(tmp_path: Path, version: str, *, layout: str = 'nt') -> Path:
    venv = tmp_path / 'seed'
    site = venv / (
        'Lib/site-packages' if layout == 'nt' else 'lib/python3.12/site-packages'
    )
    (site / f'daecore-{version}.dist-info').mkdir(parents=True)
    (venv / 'pipx_metadata.json').write_bytes(json.dumps({'main_package': {'apps': ['daecore']}}).encode())
    scripts = venv / ('Scripts' if os.name == 'nt' else 'bin')
    scripts.mkdir()
    (scripts / ('daecore.exe' if os.name == 'nt' else 'daecore')).write_bytes(
        f'#!{scripts / "python.exe"}\nfrom _daecore_entry import main\n'.encode()
    )
    return venv


def _detect(seed_venv: Path, *, active: str = '1.0.0'):
    env = {runtime.SEED_ENV_VAR: str(seed_venv)}
    with patch.object(sys, 'executable', str(seed_venv / 'Scripts/python.exe')):
        return runtime.detect_seed_drift(env, active_version=active)


def test_env_unset_is_none():
    # Not launched through the stub (direct venv run, python -m, tests):
    # there is no seed identity to compare against.
    assert runtime.detect_seed_drift({}) is None


def test_newer_seed_detected(tmp_path):
    drift = _detect(_seed_venv(tmp_path, '2.0.0'), active='1.0.0')
    assert drift is not None
    assert drift.seed_version == '2.0.0'
    assert drift.active_version == '1.0.0'


def test_older_seed_is_steady_state_none(tmp_path):
    # The managed updater advances the runtime and never the seed, so the
    # seed trailing the runtime is the PERMANENT state after the first
    # update. That must not read as drift — a both-directions report would
    # WARN forever with a fix that cannot converge it.
    assert _detect(_seed_venv(tmp_path, '0.9.0'), active='1.0.0') is None


def test_equal_versions_is_none(tmp_path):
    assert _detect(_seed_venv(tmp_path, '1.0.0'), active='1.0.0') is None


def test_source_local_label_is_same_release(tmp_path):
    # A `--source` install stamps a `+src<hash>` local label; the seed carries
    # the bare release. Same base version = same release, never drift.
    assert _detect(_seed_venv(tmp_path, '1.0.0'), active='1.0.0+srcdeadbeef') is None


def test_missing_dist_info_is_none(tmp_path):
    venv = tmp_path / 'seed'
    (venv / 'Lib' / 'site-packages').mkdir(parents=True)
    assert _detect(venv, active='1.0.0') is None


def test_missing_venv_is_none(tmp_path):
    assert _detect(tmp_path / 'nope', active='1.0.0') is None


def test_posix_layout_detected(tmp_path):
    drift = _detect(_seed_venv(tmp_path, '2.0.0', layout='posix'), active='1.0.0')
    assert drift is not None
    assert drift.seed_version == '2.0.0'


@pytest.mark.parametrize('fault', ['metadata', 'wrapper-owner', 'runtime', 'relative'])
def test_seed_hint_needs_pipx_wrapper_and_runtime_evidence(tmp_path, monkeypatch, fault):
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    target = make_runtime_target(home)
    seed = _seed_venv(tmp_path, '2.0.0')
    executable = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    raw = str(seed)
    if fault == 'metadata':
        (seed / 'pipx_metadata.json').write_bytes(b'{"main_package":{"apps":["another-app"]}}')
    elif fault == 'wrapper-owner':
        wrapper = seed / ('Scripts/daecore.exe' if os.name == 'nt' else 'bin/daecore')
        wrapper.write_bytes(f'#!{tmp_path / "another/Scripts/python.exe"}\n'.encode())
    elif fault == 'runtime':
        executable = tmp_path / 'unrelated/Scripts/python.exe'
    else:
        # A relative hint is refused even when it names a seed with every other piece of evidence.
        monkeypatch.chdir(seed.parent)
        raw = seed.name
    with patch.object(sys, 'executable', str(executable)):
        assert runtime.recorded_seed_venv({runtime.SEED_ENV_VAR: raw}) is None
        assert runtime.detect_seed_drift({runtime.SEED_ENV_VAR: raw}, active_version='1.0.0') is None


def test_seed_resolution_loop_is_silently_ignored(tmp_path, monkeypatch):
    seed = tmp_path / 'loop'
    resolve = Path.resolve

    def resolve_loop(path, *args, **kwargs):
        if path == seed:
            raise RuntimeError('symlink loop')
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'resolve', resolve_loop)
    assert runtime.recorded_seed_venv({runtime.SEED_ENV_VAR: str(seed)}) is None
