"""Restore a missing update candidate and verify the restored files."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import package_install, release_install
from tests.packaging.test_release_install import _handover_request, _stub_tools
from tests.packaging.test_release_install import handed as handed
from tests.packaging.test_release_install import handover as handover


def _interrupted(home: Path, candidate: Path) -> Path:
    """An update's journal, as any release back to the floor writes it."""
    folder = home / 'recovery' / 'updates' / 'abc'
    folder.mkdir(parents=True)
    (home / 'runtime-update.json').write_text(json.dumps({'id': 'abc'}), encoding='utf-8')
    (folder / 'request.json').write_text(
        json.dumps({'candidate': str(candidate), 'candidate_version': '1.0.0'}), encoding='utf-8',
    )
    return folder


def _write_kit(folder: Path, marker: Path, exit_code: int = 0) -> None:
    kit = folder / 'kit' / 'daecore' / '_handover.py'
    kit.parent.mkdir(parents=True)
    kit.write_text(
        'import json, pathlib, sys\n'
        "request = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        f'pathlib.Path({str(marker)!r}).write_text(request["mode"], encoding="utf-8")\n'
        f'raise SystemExit({exit_code})\n',
        encoding='utf-8',
    )


@pytest.fixture
def lost_candidate(handed, tmp_path):
    handed.request.update(launcher_python=sys.executable, python_root=str(tmp_path / 'python'))
    return _interrupted(handed.home, handed.home / 'runtime' / 'daecore-1.0.0')


def test_a_lost_candidate_is_rebuilt_by_the_release_that_started_the_update(handed, lost_candidate, tmp_path):
    marker = tmp_path / 'kit-ran'
    _write_kit(lost_candidate, marker)
    release_install.restore_candidate(handed.request)
    assert marker.read_text(encoding='utf-8') == 'recover'


def test_a_kit_that_cannot_finish_stops_the_update(handed, lost_candidate, tmp_path):
    _write_kit(lost_candidate, tmp_path / 'kit-ran', exit_code=1)
    with pytest.raises(release_install.InstallFailed, match='could not be finished'):
        release_install.restore_candidate(handed.request)


def test_a_lost_candidate_with_no_kit_says_so(handed, lost_candidate):
    with pytest.raises(release_install.InstallFailed, match='nothing is left to recover them from'):
        release_install.restore_candidate(handed.request)


def test_a_surviving_candidate_needs_nothing_restored(handed, lost_candidate):
    python = package_install.runtime_executable(handed.home / 'runtime' / 'daecore-1.0.0', 'python')
    python.parent.mkdir(parents=True)
    python.touch()
    release_install.restore_candidate(handed.request)


@pytest.mark.parametrize('journal', [None, 'not json', '{}', '{"id": "missing"}'])
def test_no_readable_journal_means_nothing_to_restore(handed, journal):
    handed.home.mkdir(parents=True)
    if journal is not None:
        (handed.home / 'runtime-update.json').write_text(journal, encoding='utf-8')
    release_install.restore_candidate(handed.request)


class Rebuilt:
    def __init__(self, monkeypatch, handed, folder):
        self.created: list = []
        self.installed: list = []
        self.restored: list = []
        self.ran: list = []
        self.target = handed.home / 'runtime' / 'daecore-1.0.0'
        self.folder = folder
        monkeypatch.setattr(package_install, 'create_runtime', lambda target, **_kwargs: self.created.append(target))
        monkeypatch.setattr(package_install, 'install_runtime', lambda _python, **kwargs: self.installed.append(kwargs))
        monkeypatch.setattr(release_install, 'restore_install_record', lambda *where: self.restored.append(where))
        monkeypatch.setattr(release_install, 'wait_for_child', self._run)

    def _run(self, command, **_kwargs):
        self.ran.append(command[2:])
        return 0


@pytest.fixture
def rebuilt(monkeypatch, handed, lost_candidate):
    return Rebuilt(monkeypatch, handed, lost_candidate)


def test_recovery_rebuilds_the_candidate_where_its_journal_names_it(handed, rebuilt):
    assert release_install.recover(handed.request) == 0
    assert rebuilt.created == [rebuilt.target]
    assert rebuilt.installed == [{'wheels': (), 'requirement': 'daecore==1.0.0', 'uv': 'locked-uv'}]
    assert rebuilt.restored == [(rebuilt.target, rebuilt.folder / 'kit')]
    assert rebuilt.ran == [['-m', 'daecore.entry', 'finish-update']]


@pytest.mark.parametrize(('wheels', 'takes_the_lock'), [
    (('daecore-0.3.0-py3-none-any.whl',), True),
    (('daecore-0.3.0-py3-none-any.whl', 'daecore_core-0.2.0-cp314-cp314-win_amd64.whl'), False),
], ids=['tree-without-a-core', 'tree-that-built-its-core'])
def test_only_a_core_a_tree_built_replaces_the_locked_core(monkeypatch, wheels, takes_the_lock):
    calls = []
    monkeypatch.setattr(package_install, 'install_packages', lambda _python, arguments, **_kw: calls.append(arguments))
    monkeypatch.setattr(package_install, 'install_wheels', lambda *_args, **_kw: None)
    package_install.install_runtime('python', wheels=wheels)
    assert any(argument.endswith('core.lock') for argument in calls[0]) is takes_the_lock


def test_recovery_uses_the_wheels_a_source_update_kept(handed, rebuilt):
    wheels = rebuilt.folder / 'kit' / 'wheels'
    wheels.mkdir(parents=True)
    (wheels / 'daecore-1.0.0-py3-none-any.whl').touch()
    assert release_install.recover(handed.request) == 0
    assert rebuilt.installed[0]['wheels'] == (str(wheels / 'daecore-1.0.0-py3-none-any.whl'),)


def test_a_surviving_candidate_finishes_with_nothing_rebuilt(handed, rebuilt):
    python = package_install.runtime_executable(rebuilt.target, 'python')
    python.parent.mkdir(parents=True)
    python.touch()
    assert release_install.recover(handed.request) == 0
    assert rebuilt.created == [] and rebuilt.installed == []
    assert len(rebuilt.ran) == 1


def test_a_recovery_without_uv_finishes_on_the_surviving_candidate(handed, rebuilt, monkeypatch):
    """A surviving candidate can recover even after the launcher loses uv."""
    python = package_install.runtime_executable(rebuilt.target, 'python')
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(release_install, 'managed_python_root', lambda: Path(handed.request['staging']))
    monkeypatch.setattr(release_install, 'acquire_held_lock', lambda _path: SimpleNamespace(release=lambda: None))
    assert release_install.run({**handed.request, 'mode': 'recover', 'uv': None}) == 0
    assert rebuilt.created == [] and rebuilt.installed == []
    assert rebuilt.ran == [['-m', 'daecore.entry', 'finish-update']]


def test_a_partial_candidate_is_left_for_a_person_to_look_at(handed, rebuilt):
    rebuilt.target.mkdir(parents=True)
    with pytest.raises(release_install.InstallFailed, match='is incomplete'):
        release_install.recover(handed.request)
    assert rebuilt.created == []


def test_recovery_with_no_journal_says_so(handed):
    with pytest.raises(release_install.InstallFailed, match='no interrupted update'):
        release_install.recover(handed.request)


def _kit_request(tmp_path: Path, monkeypatch, handover, folder: Path) -> tuple[Path, Path]:
    kit = folder / 'kit' / 'daecore' / '_handover.py'
    kit.parent.mkdir(parents=True)
    monkeypatch.setattr(handover, '__file__', str(kit))
    request = json.loads(_handover_request(tmp_path).read_text(encoding='utf-8'))
    path = Path(request['staging']) / 'request.json'
    path.write_text(json.dumps({**request, 'mode': 'recover'}), encoding='utf-8')
    return path, kit


# Recovery must still work when the launcher can no longer find uv.
@pytest.mark.parametrize('uv', ['seed-uv', None], ids=['launcher-uv', 'no-launcher-uv'])
def test_a_kit_with_a_surviving_candidate_continues_on_it_with_nothing_fetched(
        tmp_path, monkeypatch, handover, uv):
    candidate = tmp_path / 'home' / 'runtime' / 'daecore-1.0.0'
    interpreter = candidate / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    folder = _interrupted(tmp_path / 'home', candidate)
    path, kit = _kit_request(tmp_path, monkeypatch, handover, folder)
    path.write_text(json.dumps({**json.loads(path.read_text(encoding='utf-8')), 'uv': uv}), encoding='utf-8')
    calls: list = []
    _stub_tools(monkeypatch, handover, calls)
    assert handover.main([str(path)]) == 0
    assert [command[0] for command, _kwargs in calls] == [str(interpreter)], 'no uv step ran'
    assert calls[0][0][4] == str(kit.parent.parent)


def test_a_kit_whose_candidate_is_gone_prepares_the_tools_again(tmp_path, monkeypatch, handover):
    folder = _interrupted(tmp_path / 'home', tmp_path / 'home' / 'runtime' / 'daecore-1.0.0')
    path, _kit = _kit_request(tmp_path, monkeypatch, handover, folder)
    calls: list = []
    _stub_tools(monkeypatch, handover, calls)
    assert handover.main([str(path)]) == 0
    assert calls[0][0][0] == 'seed-uv'


def test_a_kit_whose_candidate_is_gone_says_when_the_launcher_has_no_uv(tmp_path, monkeypatch, capsys, handover):
    folder = _interrupted(tmp_path / 'home', tmp_path / 'home' / 'runtime' / 'daecore-1.0.0')
    path, _kit = _kit_request(tmp_path, monkeypatch, handover, folder)
    path.write_text(json.dumps({**json.loads(path.read_text(encoding='utf-8')), 'uv': None}), encoding='utf-8')
    calls: list = []
    _stub_tools(monkeypatch, handover, calls)
    assert handover.main([str(path)]) == 1
    assert 'reinstall the Daecore command' in capsys.readouterr().err
    assert not calls


def test_a_candidate_rebuilt_from_kept_wheels_gets_its_journaled_identity_back(tmp_path):
    """The install record binds the rebuilt candidate to the original journal."""
    import shutil
    import subprocess

    from daecore import relay_payload
    from daecore.daemon.identity import installed_payload_sha256, runtime_fingerprint_for_install
    from tests._helpers.wheels import minimal_wheel

    uv = package_install.require_uv(sys.executable)
    bundled = {relay_payload.HELPER, f'daecore/_relay/{relay_payload.NOTICES}', *relay_payload.EXECUTABLES}
    wheel = minimal_wheel(tmp_path / 'built', 'daecore', '1.0.0', files={name: f'{name}\n' for name in sorted(bundled)},
                          programs=frozenset(relay_payload.EXECUTABLES))
    candidate = tmp_path / 'home' / 'runtime' / 'daecore-1.0.0'
    kit = tmp_path / 'journal' / 'kit'

    def install(wheels) -> None:
        subprocess.run([uv, 'venv', '--python', sys.executable, str(candidate)], check=True, capture_output=True)
        package_install.install_wheels(str(package_install.runtime_executable(candidate, 'python')), wheels, uv=uv)

    install((str(wheel),))
    journaled = runtime_fingerprint_for_install(candidate), installed_payload_sha256(candidate)
    installed = next(candidate.rglob('daecore-1.0.0.dist-info'))
    (kit / installed.name).mkdir(parents=True)
    for name in ('RECORD', 'direct_url.json'):
        shutil.copy2(installed / name, kit / installed.name)
    shutil.rmtree(candidate)

    install((str(wheel),))
    assert runtime_fingerprint_for_install(candidate) != journaled[0], 'the rebuild alone records another folder'
    release_install.restore_install_record(candidate, kit)

    assert (runtime_fingerprint_for_install(candidate), installed_payload_sha256(candidate)) == journaled


def test_a_rebuilt_candidate_with_other_files_keeps_its_own_record(tmp_path):
    def placed(root: Path, body: str) -> Path:
        site = root / ('Lib/site-packages' if sys.platform == 'win32' else 'lib/python3/site-packages')
        info = site / 'daecore-1.0.0.dist-info'
        info.mkdir(parents=True)
        (site / 'daecore').mkdir()
        (site / 'daecore' / '__init__.py').write_text(body, encoding='utf-8')
        (info / 'METADATA').write_text('Version: 1.0.0\n', encoding='utf-8')
        (info / 'RECORD').write_text(f'daecore/__init__.py,sha256={body},1\n', encoding='utf-8')
        return info

    kit = tmp_path / 'kit'
    kept = kit / 'daecore-1.0.0.dist-info'
    kept.mkdir(parents=True)
    (kept / 'RECORD').write_text('daecore/__init__.py,sha256=original,1\n', encoding='utf-8')
    info = placed(tmp_path / 'runtime' / 'daecore-1.0.0', 'changed')

    with pytest.raises(release_install.InstallFailed, match='differ from the ones the update prepared'):
        release_install.restore_install_record(tmp_path / 'runtime' / 'daecore-1.0.0', kit)
    assert 'changed' in (info / 'RECORD').read_text(encoding='utf-8')


def _write_locking_kit(folder: Path, marker: Path, lock: Path) -> None:
    """A kit that does what a real one's request runner does first: take the machine's install lock."""
    kit = folder / 'kit' / 'daecore' / '_handover.py'
    kit.parent.mkdir(parents=True)
    source = Path(release_install.__file__).resolve().parents[1]
    kit.write_text(
        'import pathlib, sys\n'
        f'sys.path.insert(0, {str(source)!r})\n'
        'from daecore.held_lock import acquire_held_lock\n'
        f'held = acquire_held_lock(pathlib.Path({str(lock)!r}))\n'
        f'pathlib.Path({str(marker)!r}).write_text("took the lock" if held else "refused", encoding="utf-8")\n'
        'raise SystemExit(0 if held else 1)\n',
        encoding='utf-8',
    )


def test_a_lost_candidate_is_rebuilt_before_the_update_takes_the_install_lock(handed, lost_candidate, tmp_path,
                                                                              monkeypatch):
    """The kit's own request takes the install lock, so the update must not be holding it then."""
    root = tmp_path / 'python'
    root.mkdir()
    marker = tmp_path / 'kit-ran'
    _write_locking_kit(lost_candidate, marker, root / 'install.lock')
    monkeypatch.setattr(release_install, 'managed_python_root', lambda: root)
    monkeypatch.setattr(release_install, 'installed_runtime', lambda _home: (handed.home / 'daecore-old', '0.0.1'))

    assert release_install.run({**handed.request, 'mode': 'update'}) == 0

    assert marker.read_text(encoding='utf-8') == 'took the lock'
    assert handed.calls == ['build', ('enter', handed.built.name, 'update')]
