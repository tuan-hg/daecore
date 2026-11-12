"""The locked lists a release builds its runtime from, and the tool that writes them."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('lock_runtime', ROOT / 'scripts' / 'lock_runtime.py')
lock_runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lock_runtime)

RUNTIME = lock_runtime.RUNTIME_LOCK.read_text(encoding='utf-8')
REQUIREMENT = 'daecore-core==1.2.3'


def _wheels(folder: Path, *platforms: str, version: str = '1.2.3') -> list[Path]:
    wheels = [folder / f'daecore_core-{version}-cp314-cp314-{platform}.whl' for platform in platforms]
    for wheel in wheels:
        wheel.write_bytes(wheel.name.encode())
    return wheels


def test_the_committed_lock_satisfies_the_runtime_group() -> None:
    assert lock_runtime.problems_with_lock(RUNTIME, lock_runtime.runtime_group()) == []


@pytest.mark.parametrize(('group', 'problem'), [
    (['rich>=999'], 'no longer satisfies'),
    (['package-nobody-locked>=1'], 'missing from the lock'),
])
def test_a_list_that_outgrew_the_lock_is_refused(group, problem) -> None:
    assert problem in lock_runtime.problems_with_lock(RUNTIME, group)[0]


def test_the_core_is_never_compiled_into_the_third_party_list() -> None:
    assert lock_runtime.CORE not in lock_runtime.locked_versions(RUNTIME)
    assert lock_runtime.problems_with_lock(RUNTIME, [f'{lock_runtime.CORE}==0.2.0']) == []


def test_the_committed_core_lock_pins_what_the_runtime_group_pins() -> None:
    text = lock_runtime.CORE_LOCK.read_text(encoding='utf-8')
    assert lock_runtime.core_lock_problems(text, lock_runtime.core_requirement(), require_hashes=False) == []


def test_a_core_lock_records_one_hash_for_each_wheel_it_was_given(tmp_path) -> None:
    wheels = _wheels(tmp_path, 'win_amd64', 'manylinux_2_28_x86_64', 'macosx_11_0_arm64')

    text = lock_runtime.core_lock_text(wheels, REQUIREMENT, require_all_platforms=True)

    assert lock_runtime.locked_versions(text) == {'daecore-core': '1.2.3'}
    assert lock_runtime.core_lock_problems(text, REQUIREMENT, require_hashes=True) == []


def test_a_release_cannot_write_a_core_lock_missing_a_platform(tmp_path) -> None:
    wheels = _wheels(tmp_path, 'win_amd64', 'manylinux_2_28_x86_64')

    with pytest.raises(lock_runtime.LockError, match='macosx'):
        lock_runtime.core_lock_text(wheels, REQUIREMENT, require_all_platforms=True)
    assert lock_runtime.core_lock_text(wheels, REQUIREMENT, require_all_platforms=False)


def test_a_wheel_of_another_version_is_refused(tmp_path) -> None:
    with pytest.raises(lock_runtime.LockError, match='is not the'):
        lock_runtime.core_lock_text(_wheels(tmp_path, 'win_amd64', version='9.9.9'), REQUIREMENT,
                                    require_all_platforms=False)


@pytest.mark.parametrize(('text', 'problem'), [
    ('daecore-core==1.2.2\n', 'does not pin'),
    (f'{REQUIREMENT}\n', 'names 0 wheels'),
    (f'{REQUIREMENT} \\\n    --hash=sha256:aa\n', 'names 1 wheels'),
])
def test_a_production_build_refuses_a_core_lock_that_cannot_install(text, problem) -> None:
    assert problem in lock_runtime.core_lock_problems(text, REQUIREMENT, require_hashes=True)[0]


def test_every_overlay_exists_and_shares_the_base_list_versions() -> None:
    """CPU and GPU builds of ONNX Runtime share an import name, so one mismatch breaks a runtime."""
    base = lock_runtime.locked_versions(RUNTIME)
    overlays = lock_runtime.overlay_requirements()
    assert set(overlays) == {'cuda', 'vulkan', 'metal'}
    for mode in overlays:
        locked = lock_runtime.locked_versions(
            (lock_runtime.RELEASE / f'overlay-{mode}.lock').read_text(encoding='utf-8'),
        )
        assert locked, mode
        shared = base.keys() & locked.keys()
        assert {name: locked[name] for name in shared} == {name: base[name] for name in shared}


def test_a_new_lock_keeps_what_the_old_one_pinned(tmp_path, monkeypatch) -> None:
    """Adding a package must not quietly move the others: real uv, offline, from local wheels."""
    from tests._helpers.wheels import minimal_wheel

    links = tmp_path / 'links'
    for version in ('1.0', '1.1'):
        minimal_wheel(links, 'kept', version)
    minimal_wheel(links, 'added', '1.0')
    monkeypatch.setenv('UV_NO_INDEX', '1')
    monkeypatch.setenv('UV_FIND_LINKS', str(links))
    previous = tmp_path / 'runtime.lock'
    previous.write_bytes(lock_runtime.compile_list(['kept==1.0'], python_version='3.14', previous=None).encode())

    grown = lock_runtime.compile_list(['kept', 'added'], python_version='3.14', previous=previous)
    assert lock_runtime.locked_versions(grown) == {'kept': '1.0', 'added': '1.0'}
    upgraded = lock_runtime.compile_list(['kept', 'added'], python_version='3.14', previous=None)
    assert lock_runtime.locked_versions(upgraded)['kept'] == '1.1', 'without the old list uv picks the newest'


def test_the_uv_that_builds_a_runtime_is_the_uv_inside_it() -> None:
    tools = lock_runtime.locked_versions(lock_runtime.TOOLS_LOCK.read_text(encoding='utf-8'))
    assert tools == {'uv': lock_runtime.locked_versions(RUNTIME)['uv']}


def test_one_overlay_list_serves_windows_too() -> None:
    """NVIDIA's 12.9.3 is Linux only, so the list must stay on a version Windows has as well."""
    from packaging.version import Version

    overlay = (lock_runtime.RELEASE / 'overlay-cuda.lock').read_text(encoding='utf-8')
    assert Version(lock_runtime.locked_versions(overlay)['nvidia-cublas-cu12']) < Version('12.9.3')
