"""What a staged release does once its handover has control."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import (
    managed_pythons,
    package_build,
    package_install,
    relay_payload,
    release_install,
    runtime_use,
    source_build,
)
from daecore.relay_support.runtime_selection import installed_distribution_evidence
from tests._helpers.relay_install import bundled_runtime

HANDOVER = Path(release_install.__file__).with_name('_handover.py')
GOLDEN = Path(__file__).parents[1] / 'fixtures' / 'update_contract'


@pytest.fixture
def handover():
    spec = importlib.util.spec_from_file_location('daecore_handover_under_test', HANDOVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _handover_request(tmp_path: Path) -> Path:
    staging = tmp_path / 'staging'
    staging.mkdir()
    path = staging / 'request.json'
    path.write_text(json.dumps({
        'schema': 1, 'mode': 'update', 'home': str(tmp_path / 'home'), 'launcher_python': 'launcher-python',
        'python_root': str(tmp_path / 'python'), 'uv': 'seed-uv', 'staging': str(staging), 'argv': ['update'],
        'artifact': {'kind': 'index', 'version': None},
    }), encoding='utf-8')
    return path


def _fake_tools(calls: list, *, fail_at: str | None = None, continuation: int = 0):
    def run(command, **kwargs):
        calls.append((command, kwargs))
        step = ' '.join(command[1:3])
        if step == fail_at:
            return SimpleNamespace(returncode=2, stdout='', stderr='no route to the index\n')
        if step == 'python find':
            return SimpleNamespace(returncode=0, stdout='C:/managed/python.exe\n', stderr='')
        return SimpleNamespace(returncode=continuation if command[1] == '-I' else 0, stdout='', stderr='')
    return run


def _stub_tools(monkeypatch, handover, calls: list, **options) -> None:
    """Record every command a handover runs: its captured uv steps and the stage it waits for."""
    run = _fake_tools(calls, **options)
    monkeypatch.setattr(handover.subprocess, 'run', run)
    monkeypatch.setattr(handover, '_wait_for_child', lambda command, **kwargs: run(command, **kwargs).returncode)


def test_the_handover_prepares_the_tools_and_continues_on_the_managed_python(tmp_path, monkeypatch, handover):
    calls: list = []
    _stub_tools(monkeypatch, handover, calls, continuation=7)
    request = _handover_request(tmp_path)
    assert handover.main([str(request)]) == 7

    commands = [command for command, _kwargs in calls]
    assert commands[0][0] == 'seed-uv' and 'tools.lock' in commands[0][-1], 'only the locked uv uses the seed uv'
    locked_uv = str(request.parent / 'tools' / 'bin' / ('uv.exe' if sys.platform == 'win32' else 'uv'))
    assert [command[:3] for command in commands[1:5]] == [
        [locked_uv, 'python', 'install'], [locked_uv, 'python', 'find'],
        [locked_uv, 'venv', '--no-python-downloads'], [locked_uv, 'pip', 'install'],
    ]
    assert commands[3][commands[3].index('--python') + 1] == 'C:/managed/python.exe'
    assert commands[4][-1].endswith('handover.lock') and '--require-hashes' in commands[4]
    assert all(calls[index][1]['env']['UV_PYTHON_INSTALL_DIR'] == str(tmp_path / 'python') for index in (1, 2))
    assert calls[3][1]['env'] is None, 'only the Python steps name the private folder'

    interpreter, flag, _option, _code, package_parent, continued = commands[5]
    assert Path(interpreter).parent.parent == request.parent / 'environment' and flag == '-I'
    assert package_parent == str(HANDOVER.parent.parent)
    payload = json.loads(Path(continued).read_text(encoding='utf-8'))
    assert (payload['uv'], payload['python']) == (locked_uv, 'C:/managed/python.exe')
    assert payload['staging'] == str(request.parent) and payload['mode'] == 'update'


@pytest.mark.parametrize('name', ['handover-request.json', 'handover-request-source.json'])
def test_a_handover_runs_the_first_launchers_request_and_ignores_what_a_later_one_adds(
    tmp_path, monkeypatch, handover, name,
):
    staging = tmp_path / 'staging'
    staging.mkdir()
    request = json.loads((GOLDEN / name).read_text(encoding='utf-8'))
    request.update(staging=str(staging), home=str(tmp_path / 'home'), python_root=str(tmp_path / 'python'),
                   added_by_a_later_launcher={'any': 'shape'})
    path = staging / 'request.json'
    path.write_text(json.dumps(request), encoding='utf-8')
    calls = []
    _stub_tools(monkeypatch, handover, calls)

    assert handover.main([str(path)]) == 0
    assert calls[-1][0][1] == '-I'


@pytest.mark.parametrize('step', ['pip install', 'python install', 'python find', 'venv --no-python-downloads'])
def test_a_failed_tool_step_prints_why_and_stops(tmp_path, monkeypatch, capsys, handover, step):
    calls: list = []
    _stub_tools(monkeypatch, handover, calls, fail_at=step)
    assert handover.main([str(_handover_request(tmp_path))]) == 1
    assert 'no route to the index' in capsys.readouterr().err
    assert not any(command[1] == '-I' for command, _kwargs in calls)


@pytest.mark.parametrize(('installed', 'staged', 'older'), [
    ('0.3.0', '0.3.1', True),
    ('0.3.1rc1', '0.3.1', False),
    ('0.3.1', '0.3.0', False),
    ('0.3.1rc1', '0.3.0', False),
    ('0.10.0', '0.9.0', False),
])
def test_release_order_reads_the_numbers(installed, staged, older):
    assert (release_install.release_numbers(installed) < release_install.release_numbers(staged)) is older


class Handed:
    """The seams around the decisions under test, each recording what reached it."""

    def __init__(self, monkeypatch, tmp_path):
        self.calls: list = []
        self.home = tmp_path / 'home'
        self.built = self.home / 'runtime' / f'daecore-{release_install.__version__}'
        self.request = {
            'home': str(self.home), 'staging': str(tmp_path), 'argv': ['update'],
            'artifact': {'kind': 'index', 'version': None}, 'uv': 'locked-uv', 'python': 'managed-python',
        }
        monkeypatch.setattr(release_install, 'published_runtime', self._build)
        monkeypatch.setattr(release_install, 'first_activation', self._activate)
        monkeypatch.setattr(release_install, 'enter_runtime', self._enter)

    def _build(self, _request):
        self.calls.append('build')
        return self.built

    def _activate(self, target, *source):
        self.calls.append(('activate', target.name, *source))

    def _enter(self, target, argv):
        self.calls.append(('enter', target.name, argv[0]))
        self.arguments = argv
        return 0


@pytest.fixture
def handed(monkeypatch, tmp_path):
    return Handed(monkeypatch, tmp_path)


def test_first_run_builds_selects_and_continues_with_the_command(handed):
    handed.request['argv'] = ['setup', '--yes']
    assert release_install.provision(handed.request) == 0
    name = handed.built.name
    assert handed.calls == ['build', ('activate', name), ('enter', name, 'setup')]
    assert handed.arguments == ['setup', '--yes']


def test_the_runtime_receives_what_was_typed_and_refuses_what_it_does_not_know(handed, monkeypatch):
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (handed.home / 'daecore-old', '0.0.1'))
    handed.request['argv'] = ['--no-color', 'update', '--sorce', 'tree']
    assert release_install.update(handed.request) == 0
    assert handed.arguments[:4] == ['--no-color', 'update', '--sorce', 'tree']
    assert handed.arguments[4] == '--handover' and Path(handed.arguments[5]).name == 'update-plan.json'


def test_a_lost_runtime_is_built_selected_and_converged(handed, monkeypatch):
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (None, None))
    assert release_install.update(handed.request) == 0
    name = handed.built.name
    assert handed.calls == ['build', ('activate', name), ('enter', name, 'update')]


@pytest.mark.parametrize('installed', [release_install.__version__, '999.0.0'])
def test_nothing_newer_lets_the_current_runtime_answer(handed, monkeypatch, installed):
    from tests._helpers.runtime_targets import site_packages

    current = bundled_runtime(handed.home / 'daecore-now', program=b'binary', notices=b'notices', helper=b'helper')
    package = site_packages(current) / 'daecore'
    info = package.parent / 'daecore-1.0.0.dist-info'
    (info / 'METADATA').write_text(f'Version: {release_install.__version__}\n', encoding='utf-8')
    info.rename(info.with_name(f'daecore-{release_install.__version__}.dist-info'))
    monkeypatch.setattr(release_install, '__file__', str(package / 'release_install.py'))
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (current, installed))
    assert release_install.update(handed.request) == 0
    assert handed.calls == [('enter', 'daecore-now', 'update')], 'an update never moves to an older release'


def test_an_incomplete_release_never_replaces_a_verified_connection(tmp_path, monkeypatch):
    package = tmp_path / 'staged' / 'daecore'
    package.mkdir(parents=True)
    info = package.parent / f'daecore-{release_install.__version__}.dist-info'
    info.mkdir()
    (info / 'RECORD').write_text('daecore/a.py,sha256=one,1\n', encoding='utf-8')
    monkeypatch.setattr(release_install, '__file__', str(package / 'release_install.py'))
    with pytest.raises(release_install.InstallFailed, match='the program that connects agents is missing'):
        release_install.published_runtime({})


def test_a_newer_release_builds_and_updates_from_its_own_runtime(handed, monkeypatch):
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (handed.home / 'daecore-old', '0.0.1'))
    assert release_install.update(handed.request) == 0
    assert handed.calls == ['build', ('enter', handed.built.name, 'update')], 'an activated runtime has a predecessor'


def test_the_plan_names_what_the_runtime_needs(tmp_path):
    request = {'staging': str(tmp_path), 'artifact': {'kind': 'source', 'tree': 'C:/tree'}}
    path = release_install.plan_file(request, runtime_name='1.0.0+src2', extra={'wheels': ['a.whl']})
    assert json.loads(Path(path).read_text(encoding='utf-8')) == {
        'schema': 1, 'version': release_install.__version__, 'runtime_name': '1.0.0+src2', 'source': 'C:/tree',
        'wheels': ['a.whl'],
    }


def _record(*lines: str) -> str:
    return ''.join(f'{line}\n' for line in lines)


@pytest.mark.parametrize('same', [True, False])
def test_the_installed_files_must_match_what_was_staged(tmp_path, monkeypatch, same):
    version = release_install.__version__
    target = tmp_path / 'runtime'
    monkeypatch.setattr(release_install, 'build_runtime', lambda *_a, **_k: target)
    from tests._helpers.runtime_targets import site_packages

    staged_app = bundled_runtime(tmp_path / 'release', program=b'binary', notices=b'notices', helper=b'helper')
    module = site_packages(staged_app) / 'daecore' / 'release_install.py'
    staged = module.parent.parent / f'daecore-{version}.dist-info' / 'RECORD'
    (module.parent.parent / 'daecore-1.0.0.dist-info').rename(staged.parent)
    relay = staged.read_text(encoding='utf-8')
    staged.write_text(relay + _record('daecore/a.py,sha256=one,1', '../../bin/daecore,sha256=x,1'), encoding='utf-8')
    monkeypatch.setattr(release_install, '__file__', str(module))
    installed = relay + _record('../Scripts/daecore.exe,sha256=y,1', f'daecore/a.py,sha256={"one" if same else "two"},1')
    monkeypatch.setattr(release_install, 'installed_distribution_evidence', lambda _t: (None, version, installed))
    if same:
        assert release_install.published_runtime({}) == target
    else:
        with pytest.raises(release_install.InstallFailed, match='served different files'):
            release_install.published_runtime({})


def test_a_failed_package_install_names_its_candidate_folder(tmp_path, monkeypatch):
    request = {'home': str(tmp_path), 'python': 'managed-python', 'uv': 'locked-uv'}
    monkeypatch.setattr(package_install, 'create_runtime', lambda target, **options: target.mkdir())

    def fail(_python):
        raise RuntimeError('package install interrupted')

    with pytest.raises(RuntimeError, match='package install interrupted') as failure:
        release_install.build_runtime(request, '1.0', install=fail)
    target = tmp_path / 'runtime' / 'daecore-1.0'
    assert target.is_dir() and str(target) in str(failure.value)


def test_a_complete_runtime_is_reused_and_a_partial_one_is_left_alone(tmp_path, monkeypatch):
    version = release_install.__version__
    request = {'home': str(tmp_path), 'python': 'managed-python', 'uv': 'locked-uv'}
    root = tmp_path / 'runtime'
    (root / f'daecore-{version}').mkdir(parents=True)
    created: list = []
    monkeypatch.setattr(package_install, 'create_runtime', lambda target, **_kwargs: created.append(target))
    monkeypatch.setattr(package_install, 'runtime_executable', lambda target, _name: target / 'python')

    target = release_install.build_runtime(request, version, install=lambda _python: None)
    assert target.name == f'daecore-{version}.r1' and created == [target], 'a partial runtime keeps its evidence'

    monkeypatch.setattr(release_install, 'reusable', lambda *_a: True)
    assert release_install.build_runtime(request, version, install=lambda _python: None).name == (
        f'daecore-{version}'
    )
    assert created == [target]


def test_a_complete_runtime_of_another_version_is_not_reused(tmp_path, monkeypatch):
    target = tmp_path / 'runtime' / 'daecore-1.0.0'
    monkeypatch.setattr(release_install, 'runtime_target_problem', lambda *_a: None)
    monkeypatch.setattr(runtime_use, 'runtime_use_record', lambda _target: {'id': 'x'})
    monkeypatch.setattr(release_install, 'installed_distribution_evidence', lambda _t: (None, '1.0.0', ''))
    assert release_install.reusable(target, target.parent, '1.0.0') is True
    assert release_install.reusable(target, target.parent, '2.0.0') is False


class SourceUpdate:
    def __init__(self, monkeypatch, handed, tmp_path):
        self.handed = handed
        self.tree = tmp_path / 'tree'
        handed.request['artifact'] = {'kind': 'source', 'tree': str(self.tree)}
        self.hashes = iter(['abc', 'abc'])
        monkeypatch.setattr(package_build, 'source_tree_hash', lambda _tree: next(self.hashes))
        self.target = bundled_runtime(handed.home / 'runtime' / f'daecore-{release_install.__version__}+srcabc',
                                      program=b'program', helper=b'helper', notices=b'notices', checker=b'worker')
        self.relay = relay_payload.installed(*installed_distribution_evidence(self.target))
        self.built = source_build.SourceWheels(('a.whl',), '1', None, None, (), self.relay, 'a' * 64)
        monkeypatch.setattr(package_build, 'native_relay_identity', lambda _: self.built.relay_key)
        monkeypatch.setattr(source_build, 'build_wheels', self._wheels)
        monkeypatch.setattr(release_install, 'build_runtime', self._runtime)

    def _runtime(self, _request, name, *, install, expected_relay):
        assert self.target.name == f'daecore-{name}'
        assert expected_relay == self.relay
        return self.target

    def _wheels(self, *_args, **_kwargs):
        self.handed.calls.append('wheels')
        return self.built


@pytest.fixture
def from_source(monkeypatch, handed, tmp_path):
    return SourceUpdate(monkeypatch, handed, tmp_path)


def test_the_same_tree_lets_the_current_runtime_answer(handed, from_source, monkeypatch):
    name = f'daecore-{release_install.__version__}+srcabc'
    from_source.built.record_relay(from_source.target)
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (from_source.target, '1'))
    assert release_install.update_from_source(handed.request) == 0
    assert handed.calls == [('enter', name, 'update')], 'nothing builds for a tree already installed'


def test_same_source_without_proof_rebuilds_and_records_a_verified_relay(handed, from_source, monkeypatch):
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (from_source.target, '1'))
    assert release_install.update_from_source(handed.request) == 0
    assert handed.calls == ['wheels', ('enter', from_source.target.name, 'update')]
    assert source_build.reusable_relay(from_source.target, from_source.built.relay_key).payload == from_source.relay


def test_a_new_tree_builds_beside_the_current_runtime(handed, from_source, monkeypatch):
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (handed.home / 'daecore-old', '1'))
    assert release_install.update_from_source(handed.request) == 0
    assert handed.calls == ['wheels', ('enter', f'daecore-{release_install.__version__}+srcabc', 'update')]


def test_a_tree_on_a_home_with_no_runtime_is_selected_first(handed, from_source, monkeypatch):
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (None, None))
    assert release_install.update_from_source(handed.request) == 0
    name = f'daecore-{release_install.__version__}+srcabc'
    assert handed.calls == ['wheels', ('activate', name, str(from_source.tree), 'abc'), ('enter', name, 'update')]


def test_a_tree_that_changes_during_its_build_is_refused(handed, from_source, monkeypatch):
    from_source.hashes = iter(['abc', 'def'])
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (None, None))
    with pytest.raises(release_install.InstallFailed, match='changed during the build'):
        release_install.update_from_source(handed.request)
    assert handed.calls == ['wheels']


def test_an_update_of_an_installed_home_runs_without_a_first_activation(handed, monkeypatch):
    monkeypatch.setattr(release_install, 'managed_python_root', lambda: Path(handed.request['staging']))
    monkeypatch.setattr(release_install, 'acquire_held_lock', lambda _path: SimpleNamespace(release=lambda: None))
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (handed.home / 'daecore-old', '0.0.1'))

    assert release_install.run({**handed.request, 'mode': 'update'}) == 0

    assert [call for call in handed.calls if call[0] == 'activate'] == []


def test_one_install_runs_at_a_time(handed, monkeypatch, capsys):
    monkeypatch.setattr(release_install, 'managed_python_root', lambda: Path(handed.request['staging']))
    monkeypatch.setattr(release_install, 'acquire_held_lock', lambda _path: None)
    assert release_install.run({**handed.request, 'mode': 'update'}) == 1
    assert 'Another install or update is already running' in capsys.readouterr().err


def test_a_failed_step_prints_why_and_releases_the_lock(handed, monkeypatch, capsys):
    released = []
    monkeypatch.setattr(release_install, 'managed_python_root', lambda: Path(handed.request['staging']))
    monkeypatch.setattr(
        release_install, 'acquire_held_lock', lambda _path: SimpleNamespace(release=lambda: released.append(True)),
    )

    def fail(_request):
        raise release_install.InstallFailed('the new version could not be selected')

    monkeypatch.setitem(release_install.MODES, 'update', fail)
    assert release_install.run({**handed.request, 'mode': 'update'}) == 1
    assert 'the new version could not be selected' in capsys.readouterr().err
    assert released == [True]


def test_an_uninstall_that_lost_its_runtime_finishes_in_a_new_one_that_nothing_selects(handed, monkeypatch):
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (None, None))
    handed.request['argv'] = ['--no-color', 'uninstall', '--purge', '--yes']

    assert release_install.update(handed.request) == 0

    assert handed.calls == ['build', ('enter', handed.built.name, '--no-color')]
    assert handed.arguments == ['--no-color', 'uninstall', '--purge', '--yes']
    named = Path(handed.request['staging']) / release_install.UNINSTALL_RUNTIME_NAME
    assert named.read_text(encoding='utf-8') == str(handed.built)


@pytest.fixture
def pythons(tmp_path, monkeypatch):
    """A managed Python folder of the test's own, holding four exact versions."""
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'local'))
    if sys.platform == 'darwin':
        monkeypatch.setenv('HOME', str(tmp_path / 'local'))
    root = release_install.managed_python_root()
    folders = {}
    for version in ('3.14.8', '3.14.9', '3.14.10', '3.14.11'):
        folder = folders[version] = root / f'cpython-{version}-windows-x86_64-none'
        folder.mkdir(parents=True)
        (folder / 'python.exe').write_bytes(b'interpreter')
    return root, folders


def _link(target: Path, link: Path) -> None:
    if sys.platform == 'win32':
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_an_install_removes_only_the_pythons_nothing_uses(tmp_path, pythons):
    """A runtime, a host configuration and this install each keep their Python."""
    root, folders = pythons
    home = tmp_path / 'home'
    runtime = home / 'runtime' / 'daecore-1'
    runtime.mkdir(parents=True)
    (runtime / 'pyvenv.cfg').write_text(f'home = {folders["3.14.10"]}\nversion_info = 3.14.10\n', encoding='utf-8')
    host = tmp_path / 'host.json'
    host.write_text(json.dumps({'command': str(folders['3.14.9'] / 'pythonw.exe')}), encoding='utf-8')
    (home / 'setup-targets.json').write_text(json.dumps({'targets': [{'path': str(host)}]}), encoding='utf-8')
    _link(folders['3.14.8'], root / 'cpython-3.14-windows-x86_64-none')

    removed = managed_pythons.retire_unused_pythons(home, (str(folders['3.14.11'] / 'python.exe'),))

    assert removed == ['cpython-3.14.8-windows-x86_64-none']
    assert sorted(path.name for path in root.iterdir()) == [
        f'cpython-{version}-windows-x86_64-none' for version in ('3.14.10', '3.14.11', '3.14.9')
    ], 'the minor-version link to the removed Python goes with it'
    assert [path.name for path in root.parent.iterdir()] == ['python'], 'nothing is left set aside'


@pytest.mark.parametrize('unsettled', ['runtime-update.json', f'work/runtime-prune-{"a" * 32}', 'runtime/a/pyvenv.cfg'])
def test_no_python_is_removed_while_what_needs_it_is_unsettled(tmp_path, pythons, unsettled):
    """A pending update or runtime retirement can bring an old runtime back; an unreadable runtime names nothing."""
    _root, folders = pythons
    home = tmp_path / 'home'
    marker = home / unsettled
    marker.parent.mkdir(parents=True)
    if unsettled.startswith('work'):
        marker.mkdir()
    else:
        marker.write_text('version = 3.14.8\n', encoding='utf-8')

    assert managed_pythons.retire_unused_pythons(home, ()) == []
    assert all(folder.is_dir() for folder in folders.values())


@pytest.mark.skipif(sys.platform != 'win32', reason='runs a copied Windows interpreter from a managed folder')
def test_a_python_a_program_still_runs_from_stays(tmp_path, pythons):
    """A relay started before its host was reconfigured keeps running on the Python it started from."""
    import os
    import shutil
    import subprocess

    _root, folders = pythons
    folder = folders['3.14.8']
    base = Path(sys.base_prefix)
    version = f'{sys.version_info.major}{sys.version_info.minor}'
    for name in ('python.exe', f'python{version}.dll', 'python3.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
        if (base / name).is_file():
            shutil.copy2(base / name, folder / name)
    with subprocess.Popen(
        [str(folder / 'python.exe'), '-c', 'print("running", flush=True); import time; time.sleep(60)'],
        env={**os.environ, 'PYTHONHOME': str(base)}, stdout=subprocess.PIPE, text=True,
    ) as holder:
        try:
            assert holder.stdout.readline().strip() == 'running'
            removed = managed_pythons.retire_unused_pythons(tmp_path / 'home', ())
        finally:
            holder.kill()

    assert folder.is_dir() and folder.name not in removed
    assert not folders['3.14.9'].exists(), 'Pythons nothing runs from are still removed'


@pytest.mark.parametrize(('argv', 'installed', 'entered', 'retires'), [
    (['update'], 'daecore-old', 0, True),
    (['update'], 'daecore-old', 1, False),
    (['uninstall', '--purge'], None, 0, False),
], ids=['update-worked', 'update-failed', 'uninstall-finished'])
def test_only_an_install_that_worked_retires_unused_pythons(handed, monkeypatch, argv, installed, entered, retires):
    checked = []
    monkeypatch.setattr(release_install, 'managed_python_root', lambda: Path(handed.request['staging']))
    monkeypatch.setattr(release_install, 'acquire_held_lock', lambda _path: SimpleNamespace(release=lambda: None))
    monkeypatch.setattr(release_install, 'installed_runtime',
                        lambda _home: (handed.home / installed, '0.0.1') if installed else (None, None))
    monkeypatch.setattr(release_install, 'enter_runtime', lambda _target, _argv: entered)
    monkeypatch.setattr(release_install, 'retire_unused_pythons', lambda home, running_on: checked.append(home) or [])

    assert release_install.run({**handed.request, 'mode': 'update', 'argv': argv}) == entered

    assert checked == ([handed.home] if retires else [])


def test_ctrl_c_during_the_cleanup_after_a_finished_install_says_nothing(handed, monkeypatch, capsys):
    """The install already worked, so a cancel line would wrongly say that nothing changed."""
    monkeypatch.setattr(release_install, 'managed_python_root', lambda: Path(handed.request['staging']))
    monkeypatch.setattr(release_install, 'acquire_held_lock', lambda _path: SimpleNamespace(release=lambda: None))
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (handed.home / 'daecore-old', '0.0.1'))
    monkeypatch.setattr(release_install, 'enter_runtime', lambda _target, _argv: 0)

    def interrupted(_home, _running_on):
        raise KeyboardInterrupt

    monkeypatch.setattr(release_install, 'retire_unused_pythons', interrupted)
    assert release_install.run({**handed.request, 'mode': 'update', 'argv': ['update']}) == 0
    assert 'Cancelled' not in capsys.readouterr().err


# --- The install screen and the platform refusal ------------------------------------------------

@pytest.mark.parametrize(('machine', 'described'), [
    (('aarch64-pc-windows-msvc', 'Windows on Arm'), 'Windows on Arm'),
    (('x86_64-unknown-linux-musl', 'Linux on x64 with musl or another C library'), 'Linux on x64 with musl'),
    (('x86_64-apple-darwin', 'macOS on Intel'), 'macOS on Intel'),
])
def test_a_machine_the_release_has_no_build_for_is_refused_before_anything_is_fetched(
    tmp_path, monkeypatch, capsys, handover, machine, described,
):
    calls: list = []
    _stub_tools(monkeypatch, handover, calls)
    monkeypatch.setattr(handover, 'this_platform', lambda: machine)
    assert handover.main([str(_handover_request(tmp_path))]) == 1
    assert calls == [], 'nothing is downloaded for a machine the release cannot run on'
    err = capsys.readouterr().err
    assert f'Daecore has no build for {described}' in err
    assert 'It installs on Windows on x64, Linux on x64 with glibc, macOS 15 or later on Apple silicon.' in err


def test_a_mac_older_than_the_floor_is_refused(monkeypatch, handover):
    monkeypatch.setattr(handover, 'this_platform', lambda: ('aarch64-apple-darwin', 'macOS on Apple silicon'))
    monkeypatch.setattr(handover.sys, 'platform', 'darwin')
    monkeypatch.setattr(handover.platform, 'mac_ver', lambda: ('14.6.1', ('', '', ''), 'arm64'))
    assert handover.platform_refusal() == ('Daecore needs macOS 15 or later', 'This Mac runs macOS 14.6.1.')
    monkeypatch.setattr(handover.platform, 'mac_ver', lambda: ('15.1', ('', '', ''), 'arm64'))
    assert handover.platform_refusal() is None


def test_this_machine_runs_the_release(handover):
    assert handover.platform_refusal() is None


@pytest.mark.parametrize(('request_', 'title'), [
    ({'mode': 'provision', 'home': 'C:/Users/person/.daecore'}, 'Setting up C:/Users/person/.daecore'),
    ({'mode': 'update', 'artifact': {'kind': 'index', 'version': None}}, 'Updating to v0.3.1'),
    ({'mode': 'update', 'artifact': {'kind': 'source', 'tree': 'C:/src/daecore'}}, 'Updating from C:/src/daecore'),
    ({'mode': 'repair', 'artifact': {'kind': 'index', 'version': None}}, 'Updating to v0.3.1'),
])
def test_an_install_opens_with_the_title_its_command_continues(handover, request_, title):
    assert handover.install_title(request_, '0.3.1') == title


def test_first_run_opens_with_its_title_while_the_install_is_prepared(tmp_path, monkeypatch, capsys, handover):
    calls: list = []
    _stub_tools(monkeypatch, handover, calls)
    request = _handover_request(tmp_path)
    payload = json.loads(request.read_text(encoding='utf-8'))
    request.write_text(json.dumps({**payload, 'mode': 'provision', 'argv': ['setup']}), encoding='utf-8')
    assert handover.main([str(request)]) == 0
    assert capsys.readouterr().out == f'Setting up {tmp_path / "home"}\n'
    continued = json.loads((tmp_path / 'staging' / 'install-request.json').read_text(encoding='utf-8'))
    assert continued['screen']['titled'] is True, 'the install stage knows the title is showing'
    assert continued['screen']['label'] == 'Installing the runtime', 'and continues the row already showing'


def test_an_update_opens_with_no_title_until_there_is_something_to_install(tmp_path, monkeypatch, capsys, handover):
    _stub_tools(monkeypatch, handover, [])
    assert handover.main([str(_handover_request(tmp_path))]) == 0
    assert capsys.readouterr().out == ''


def test_ctrl_c_while_the_install_is_prepared_ends_with_the_cancelled_line(tmp_path, monkeypatch, capsys, handover):
    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(handover, '_locked_uv', interrupted)
    assert handover.main([str(_handover_request(tmp_path))]) == 130
    assert re.search(r'\n(‒|-) Cancelled (·|-) \d+\.\ds (—|--) nothing changed\n$', capsys.readouterr().err)


def _hold_the_install_lock(monkeypatch, staging) -> None:
    monkeypatch.setattr(release_install, 'managed_python_root', lambda: Path(staging))
    monkeypatch.setattr(release_install, 'acquire_held_lock', lambda _path: SimpleNamespace(release=lambda: None))


def test_an_install_settles_as_one_row_under_its_title(handed, from_source, monkeypatch, capsys):
    _hold_the_install_lock(monkeypatch, handed.request['staging'])
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (handed.home / 'daecore-old', '1'))
    assert release_install.run({**handed.request, 'mode': 'update'}) == 0
    assert re.fullmatch(rf'Updating from {re.escape(str(from_source.tree))}\n    Installed (·|-) \d+\.\ds\n',
                        capsys.readouterr().out), 'one title, and one row for the build and the install'


@pytest.mark.parametrize('titled', [True, False])
def test_the_new_version_continues_the_screen_only_when_a_title_is_showing(tmp_path, monkeypatch, titled):
    seen = {}

    def child(command, *, env):
        seen.update(env)
        return 0

    _hold_the_install_lock(monkeypatch, tmp_path)
    monkeypatch.setattr(release_install, 'wait_for_child', child)
    monkeypatch.setitem(release_install.MODES, 'update',
                        lambda request: release_install.enter_runtime(tmp_path / 'runtime', request['argv']))
    request = {'mode': 'update', 'home': str(tmp_path / 'home'), 'staging': str(tmp_path), 'argv': ['update'],
               'artifact': {'kind': 'index', 'version': None}, 'screen': {'started': 1234.5, 'titled': titled}}
    assert release_install.run(request) == 0
    if titled:
        assert json.loads(seen[release_install.SCREEN_HANDOFF]) == {'started': 1234.5}
    else:
        assert release_install.SCREEN_HANDOFF not in seen


def test_a_failed_install_under_its_title_ends_with_a_verdict(handed, from_source, monkeypatch, capsys):
    _hold_the_install_lock(monkeypatch, handed.request['staging'])
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (handed.home / 'daecore-old', '1'))

    def fail(*_args, **_kwargs):
        raise RuntimeError('package installation failed (exit 2)\nerror: no route to the index')

    monkeypatch.setattr(source_build, 'build_wheels', fail)
    assert release_install.run({**handed.request, 'mode': 'update'}) == 1
    err = capsys.readouterr().err
    row, *_reason, verdict, now = [line for line in err.splitlines() if line.strip()]
    assert re.fullmatch(r'  (✗|x) New version not installed (·|-) [\d.]+s', row)
    assert '      package installation failed (exit 2)\n      error: no route to the index\n    fix: daecore update' in err
    assert re.fullmatch(r'(✗|x) Update failed (·|-) [\d.]+s', verdict) and now == '  Nothing changed'


@pytest.mark.parametrize(('mode', 'argv', 'rows'), [
    ('update', ['update'], ['New version not downloaded', '`daecore update`', 'Update failed', 'Nothing changed']),
    ('provision', ['setup', '--yes'], ['Daecore not downloaded', '`daecore setup --yes`', 'Setup did not finish',
                                       'Nothing was installed']),
])
def test_a_lost_connection_names_the_server_and_what_to_do(handed, monkeypatch, capsys, mode, argv, rows):
    """The cause can be any number of steps away from the failure that the installer reports."""
    from daecore import package_install

    _hold_the_install_lock(monkeypatch, handed.request['staging'])

    def lost(request):
        try:
            raise package_install.PackageDownloadError('pypi.org could not be reached', 'pypi.org')
        except RuntimeError as exc:
            raise release_install.InstallFailed(f'{exc}\nInstallation folder: C:/somewhere') from exc

    monkeypatch.setitem(release_install.MODES, mode, lost)
    request = {**handed.request, 'mode': mode, 'argv': argv, 'screen': {'titled': True}}
    assert release_install.run(request) == 1
    problem, fix, title, now = [line for line in capsys.readouterr().err.splitlines() if line.strip()]
    assert re.match(rf'  (✗|x) {rows[0]} (—|--) pypi\.org could not be reached$', problem)
    assert fix == f'    fix: check the internet connection, then run {rows[1]}'
    assert rows[2] in title and now == f'  {rows[3]}'


def test_a_failure_with_its_own_fix_shows_that_one(handed, monkeypatch, capsys):
    _hold_the_install_lock(monkeypatch, handed.request['staging'])

    def damaged(_request):
        raise release_install.InstallFailed('the files are damaged', 'daecore doctor')

    monkeypatch.setitem(release_install.MODES, 'update', damaged)
    assert release_install.run({**handed.request, 'mode': 'update'}) == 1
    assert capsys.readouterr().err.splitlines()[1] == '    fix: daecore doctor'
