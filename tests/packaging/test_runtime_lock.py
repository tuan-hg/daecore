"""The locked lists a release builds its runtime from, and the tool that writes them."""
from __future__ import annotations

import hashlib
import os
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import ci_policy
import lock_runtime
import pytest

from tests._helpers.package_index import package_index
from tests._helpers.wheels import minimal_wheel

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
    local = lock_runtime.core_lock_text(wheels, REQUIREMENT, require_all_platforms=False)
    assert lock_runtime.core_lock_problems(local, REQUIREMENT, require_hashes=False) == []
    assert 'names 2 wheels' in lock_runtime.core_lock_problems(local, REQUIREMENT, require_hashes=True)[0]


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


def test_one_named_package_moves_and_the_rest_stay(tmp_path, monkeypatch) -> None:
    """A security fix deep in the list must not bring every other new version with it."""
    links = tmp_path / 'links'
    for name in ('kept', 'moved'):
        for version in ('1.0', '1.1'):
            minimal_wheel(links, name, version)
    monkeypatch.setenv('UV_NO_INDEX', '1')
    monkeypatch.setenv('UV_FIND_LINKS', str(links))
    previous = tmp_path / 'runtime.lock'
    previous.write_bytes(lock_runtime.compile_list(
        ['kept==1.0', 'moved==1.0'], python_version='3.14', previous=None).encode())

    text = lock_runtime.compile_list(['kept', 'moved'], python_version='3.14', previous=previous, move=['moved'])

    assert lock_runtime.locked_versions(text) == {'kept': '1.0', 'moved': '1.1'}


def test_a_package_no_list_pins_cannot_be_moved(monkeypatch, capsys) -> None:
    """uv says nothing about a misspelled name, so the list would come back unchanged."""
    monkeypatch.setattr(lock_runtime, 'compile_list', lambda *args, **kwargs: pytest.fail('compiled a list'))
    assert lock_runtime.main(['--upgrade-package', 'filelok']) == 1
    assert 'no runtime list pins filelok' in capsys.readouterr().err


def test_the_uv_that_builds_a_runtime_is_the_uv_inside_it() -> None:
    tools = lock_runtime.locked_versions(lock_runtime.TOOLS_LOCK.read_text(encoding='utf-8'))
    assert tools == {'uv': lock_runtime.locked_versions(RUNTIME)['uv']}


def test_one_overlay_list_serves_windows_too() -> None:
    """NVIDIA's 12.9.3 is Linux only, so the list must stay on a version Windows has as well."""
    from packaging.version import Version

    overlay = (lock_runtime.RELEASE / 'overlay-cuda.lock').read_text(encoding='utf-8')
    assert Version(lock_runtime.locked_versions(overlay)['nvidia-cublas-cu12']) < Version('12.9.3')


# --- The lists of the files inside packages a runtime takes only in part --------

def test_the_committed_lists_of_files_fit_the_cuda_lock() -> None:
    assert lock_runtime.record_problems(lock_runtime.CUDA_LOCK) == []


@pytest.mark.parametrize('damage', ['another version', 'a missing package'])
def test_lists_of_files_that_do_not_fit_the_lock_are_named(tmp_path, damage) -> None:
    overlay = tmp_path / 'overlay-cuda.lock'
    overlay.write_bytes(lock_runtime.CUDA_LOCK.read_bytes())
    first, *others = lock_runtime.CUDA_LOCK.with_suffix('.records').read_text(encoding='utf-8').splitlines(keepends=True)
    version = first.split()[1].split('-')[1]
    kept = [first.replace(version, f'{version}.1')] if damage == 'another version' else []
    overlay.with_suffix('.records').write_text(''.join([*kept, *others]), encoding='utf-8')

    assert lock_runtime.record_problems(overlay) == ['overlay-cuda.records no longer matches overlay-cuda.lock']


@pytest.fixture
def partly_used_package(tmp_path, monkeypatch):
    """An overlay with one package of which both platforms use a part, on an index of its own."""
    monkeypatch.setattr('daecore.runtime_contracts.unused_package_files', lambda *, platform: {'large': ('large/',)})
    wheel = minimal_wheel(tmp_path / 'wheels', 'large', '1.0',
                          files={'large/data.txt': random.Random(1223).randbytes(100_000).hex()})
    overlay = tmp_path / 'overlay-cuda.lock'

    def records() -> str:
        overlay.write_text(f'large==1.0 \\\n    --hash=sha256:{hashlib.sha256(wheel.read_bytes()).hexdigest()}\n',
                           encoding='utf-8')
        return lock_runtime.overlay_records(overlay, '3.14')

    with package_index(wheel.parent) as index:
        monkeypatch.setenv('UV_DEFAULT_INDEX', index.url)
        yield wheel, index, records


def test_a_package_list_of_files_is_pinned_without_downloading_the_package(partly_used_package) -> None:
    wheel, index, records = partly_used_package
    with zipfile.ZipFile(wheel) as archive:
        digest = hashlib.sha256(archive.read('large-1.0.dist-info/RECORD')).hexdigest()

    assert records().splitlines() == [f'{digest}  {wheel.name}'] * 2, 'one for Windows and one for Linux'
    assert index.sent[wheel.name] < wheel.stat().st_size / 10


def test_a_package_that_lists_no_digest_for_a_file_cannot_be_pinned(partly_used_package) -> None:
    wheel, _index, records = partly_used_package
    with zipfile.ZipFile(wheel, 'a') as archive:
        archive.writestr('large/unlisted.txt', 'nobody could check this file')

    with pytest.raises(lock_runtime.LockError, match='large/unlisted.txt'):
        records()


def test_a_size_counts_the_files_an_install_takes(partly_used_package, monkeypatch) -> None:
    wheel, index, records = partly_used_package
    records()
    overlay = wheel.parent.parent / 'overlay-cuda.lock'
    with zipfile.ZipFile(wheel) as archive:
        taken = sum(member.compress_size for member in archive.infolist() if not member.filename.startswith('large/'))
    assert 0 < taken < wheel.stat().st_size / 10
    assert lock_runtime.overlay_sizes(overlay, '3.14') == f'{taken}  win32\n{taken}  linux\n'
    assert index.sent[wheel.name] < wheel.stat().st_size / 10

    # A package at the version of the base list is there before the overlay, so it downloads nothing.
    monkeypatch.setattr(lock_runtime, 'RUNTIME_LOCK', overlay)
    assert lock_runtime.overlay_sizes(overlay, '3.14') == '0  win32\n0  linux\n'


def test_every_overlay_says_what_it_downloads_on_each_of_its_platforms(monkeypatch) -> None:
    from daecore.package_install import overlay_download_bytes

    for platform, overlays in lock_runtime.OVERLAYS.items():
        monkeypatch.setattr(sys, 'platform', lock_runtime._SYSTEMS[platform])
        for overlay in overlays:
            assert overlay_download_bytes(overlay.removeprefix('overlay-').removesuffix('.lock')) > 1 << 20
        assert overlay_download_bytes('cpu') == 0
    assert overlay_download_bytes('cuda') == 0, 'the last platform is a Mac, which has no NVIDIA packages'


# --- Whether the tree's core is the released core the lock names ----------------

def _git(repo: Path, *arguments: str) -> None:
    environment = {name: value for name, value in os.environ.items() if not name.startswith('GIT_')}
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=test', '-c', 'user.email=test@example.invalid',
                    '-c', 'commit.gpgsign=false', '-c', 'core.autocrlf=false', *arguments],
                   check=True, capture_output=True, env=environment)


@pytest.fixture
def core_tree(tmp_path, monkeypatch):
    """A repository with a released core, and a core lock that names that release's wheels."""
    repo = tmp_path / 'repo'
    core = repo / 'core'
    (core / 'src').mkdir(parents=True)
    (core / 'pyproject.toml').write_text(
        '[tool.daecore-core]\nbuild-inputs = ["Cargo.toml", "Cargo.lock", "pyproject.toml", "src/"]\n', encoding='utf-8')
    (core / 'Cargo.toml').write_text('[package]\nname = "daecore-core"\nversion = "1.2.3-rc.1"\n', encoding='utf-8')
    (core / 'Cargo.lock').write_text('version = 4\n', encoding='utf-8')
    (core / 'src' / 'lib.rs').write_text('// the core\n', encoding='utf-8')
    (core / 'README.md').write_text('For contributors.\n', encoding='utf-8')
    (repo / 'pyproject.toml').write_text(
        '[dependency-groups]\nruntime = ["daecore-core==1.2.3rc1"]\n', encoding='utf-8')
    _git(repo, 'init', '--quiet')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '--quiet', '-m', 'core 1.2.3-rc.1')
    _git(repo, 'tag', 'core-v1.2.3-rc.1')
    lock = tmp_path / 'core.lock'
    wheels = _wheels(tmp_path, 'win_amd64', 'manylinux_2_28_x86_64', 'macosx_11_0_arm64', version='1.2.3rc1')
    lock.write_text(lock_runtime.core_lock_text(wheels, 'daecore-core==1.2.3rc1', require_all_platforms=True),
                    encoding='utf-8')
    monkeypatch.setattr(lock_runtime, 'CORE_LOCK', lock)
    return repo, lock


def test_a_core_unchanged_since_its_release_is_the_locked_core(core_tree) -> None:
    repo, _lock = core_tree
    assert lock_runtime.core_state(repo) == ('locked', [])
    # Only build inputs count: the contributor guide never reaches a wheel.
    (repo / 'core' / 'README.md').write_text('Rewritten.\n', encoding='utf-8')
    (repo / 'README.md').write_text('The product.\n', encoding='utf-8')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '--quiet', '-m', 'docs')
    assert lock_runtime.core_state(repo) == ('locked', [])


@pytest.mark.parametrize(('path', 'committed'), [
    ('core/Cargo.lock', True), ('core/src/lib.rs', False), ('core/src/new.rs', False), ('core/src/new.rs', True),
], ids=['dependency-update', 'uncommitted-edit', 'untracked-source', 'new-source'])
def test_a_core_build_input_changed_since_its_release_is_named(core_tree, path, committed) -> None:
    """A change to the compiled Core needs separate coverage."""
    repo, _lock = core_tree
    (repo / path).write_text('changed after the core release\n', encoding='utf-8')
    if committed:
        _git(repo, 'add', '.')
        _git(repo, 'commit', '--quiet', '-m', 'change the core')
    assert lock_runtime.core_state(repo) == ('changed', [path])


@pytest.mark.parametrize('version', ['1.2.3-rc.1', '1.2.4'])
def test_app_uses_its_pin_while_ci_tests_new_core_separately(core_tree, version, monkeypatch, capsys):
    repo, _lock = core_tree
    (repo / 'core/Cargo.toml').write_text(f'[package]\nname = "daecore-core"\nversion = "{version}"\n'
                                         '[dependencies]\nserde = "1"\n', encoding='utf-8')
    _git(repo, 'add', '.')
    _git(repo, 'commit', '--quiet', '-m', 'advance Core without adopting it')
    output = repo.parent / 'output'
    monkeypatch.setattr(ci_policy, 'ROOT', repo)
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    monkeypatch.setattr(sys, 'argv', ['ci_policy.py', 'core'])
    assert ci_policy.main() == 0
    assert output.read_text(encoding='utf-8').splitlines() == ['core=locked', 'core_state=changed']
    assert 'cannot be released' not in capsys.readouterr().out


def test_a_removed_core_source_file_counts_as_a_change(core_tree) -> None:
    repo, _lock = core_tree
    (repo / 'core' / 'src' / 'lib.rs').unlink()
    assert lock_runtime.core_state(repo) == ('changed', ['core/src/lib.rs'])


def test_a_lock_without_hashes_means_a_core_release_is_being_prepared(core_tree) -> None:
    """No tag exists yet in this state, and none is asked for."""
    repo, lock = core_tree
    lock.write_text('daecore-core==1.2.4\n', encoding='utf-8')
    with pytest.raises(lock_runtime.LockError, match='does not pin'):
        lock_runtime.core_state(repo)
    (repo / 'pyproject.toml').write_text('[dependency-groups]\nruntime = ["daecore-core==1.2.4"]\n', encoding='utf-8')
    with pytest.raises(lock_runtime.LockError, match='must match'):
        lock_runtime.core_state(repo)
    (repo / 'core' / 'Cargo.toml').write_text('[package]\nname = "daecore-core"\nversion = "1.2.4"\n', encoding='utf-8')
    assert lock_runtime.core_state(repo) == ('pin-only', [])


@pytest.mark.parametrize('damage', ['partial', 'duplicate', 'malformed'])
def test_bad_hashes_cannot_select_either_core(core_tree, damage):
    repo, lock = core_tree
    lines = lock.read_text(encoding='utf-8').splitlines()
    if damage == 'partial':
        lines.pop()
    elif damage == 'duplicate':
        lines[2] = lines[1]
    else:
        lines[-1] += 'xyz'
    lock.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with pytest.raises(lock_runtime.LockError, match='core.lock'):
        ci_policy.select_core(repo)


def test_source_group_changes_only_the_app_core_pin(core_tree):
    repo, _ = core_tree
    (repo / 'pyproject.toml').write_text(
        '[dependency-groups]\nruntime = ["uv==1", "daecore-core==1.2.2", "numpy>=2"]\n', encoding='utf-8')
    assert lock_runtime.source_runtime_group(repo) == ['uv==1', 'daecore-core==1.2.3rc1', 'numpy>=2']


def test_a_hashed_lock_whose_core_tag_is_absent_is_an_error_not_a_state(core_tree) -> None:
    repo, _lock = core_tree
    _git(repo, 'tag', '--delete', 'core-v1.2.3-rc.1')
    with pytest.raises(lock_runtime.LockError, match='the tag core-v1.2.3-rc.1 is not in this clone'):
        lock_runtime.core_state(repo)


def test_the_core_state_ignores_a_git_directory_named_by_the_caller(core_tree, monkeypatch) -> None:
    """A rebase step exports GIT_DIR; the comparison must still read the given repository."""
    repo, _lock = core_tree
    monkeypatch.setenv('GIT_DIR', str(repo.parent / 'elsewhere' / '.git'))
    assert lock_runtime.core_state(repo) == ('locked', [])


def test_the_declared_core_build_inputs_exist() -> None:
    inputs = lock_runtime.core_build_inputs()
    assert inputs and all(entry.startswith('core/') for entry in inputs)
    missing = [entry for entry in inputs if not (lock_runtime.ROOT / entry).exists()]
    assert missing == []
