"""Which commands a launcher stages a release for, and how that release gets control."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import _daecore_entry as entry
from tests._helpers.package_index import package_index
from tests._helpers.wheels import minimal_wheel

RUNNING = entry.RuntimeSelection(Path('C:/home/runtime/daecore-1'), True)
FRESH = entry.RuntimeSelection(None, False)
DAMAGED = entry.RuntimeSelection(None, True, ('runtime/current: target directory is missing',))
NEWEST = {'kind': 'index', 'version': None}


@pytest.mark.parametrize(('args', 'selection', 'route'), [
    (['update'], RUNNING, ('update', NEWEST)),
    (['update'], FRESH, ('repair', NEWEST)),
    (['update'], DAMAGED, ('repair', NEWEST)),
    (['--no-color', 'update'], RUNNING, ('update', NEWEST)),
    (['update', '--models'], RUNNING, None),
    (['update', '--help'], RUNNING, None),
    (['status'], RUNNING, None),
    (['status'], FRESH, None),
    (['setup'], RUNNING, None),
    (['setup'], DAMAGED, None),
    (['setup', '--check'], FRESH, None),
    (['setup', '--help'], FRESH, None),
])
def test_routes(args, selection, route):
    assert entry.handover_route('daecore', args, selection) == route


def test_first_run_setup_stages_the_launchers_own_version(monkeypatch):
    monkeypatch.setattr(entry, 'own_version', lambda: '0.3.0')
    assert entry.handover_route('daecore', ['setup', '--yes'], FRESH) == (
        'provision', {'kind': 'index', 'version': '0.3.0'},
    )


@pytest.mark.parametrize(('spelling', 'folder'), [
    (['update', '--source', 'tree'], 'tree'),
    (['update', '--source=tree'], 'tree'),
    (['update', '--source'], '.'),
    (['update', '--source', '--handover', 'plan.json'], '.'),
])
def test_a_local_tree_is_handed_over_as_an_absolute_path(tmp_path, monkeypatch, spelling, folder):
    from daecore.cli.parser.builder import build_parser

    monkeypatch.chdir(tmp_path)
    assert entry.handover_route('daecore', spelling, RUNNING) == (
        'update', {'kind': 'source', 'tree': str((tmp_path / folder).resolve())},
    )
    # The release that this tree installs reads the same words again, after the build.
    assert Path(build_parser().parse_args(spelling).source) == Path(folder)


def test_the_mcp_command_never_stages():
    assert entry.handover_route('daecore-mcp', ['update'], FRESH) is None


@pytest.mark.parametrize(('version', 'refresh', 'tail'), [
    (None, ['--refresh-package', 'daecore'], ['--prerelease', 'disallow', 'daecore']),
    ('0.3.0', [], ['daecore==0.3.0']),
])
def test_staging_runs_from_a_private_folder(tmp_path, monkeypatch, version, refresh, tail):
    seen = {}

    def run(command, **kwargs):
        seen.update(command=command, cwd=Path(kwargs['cwd']))
        return SimpleNamespace(returncode=0, stderr='')

    monkeypatch.setattr(entry.subprocess, 'run', run)
    assert entry.stage_release('seed-uv', version, tmp_path) is None
    assert seen['command'] == [
        'seed-uv', 'pip', 'install', '--python', sys.executable, '--no-deps', '--only-binary', 'daecore',
        '--resolution', 'highest', *refresh, '--target', str(tmp_path / 'release'), *tail,
    ]
    assert (seen['cwd'] / 'uv.toml').read_text(encoding='utf-8') == ''
    assert seen['cwd'].is_relative_to(tmp_path)


def test_staging_reports_why_it_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(entry.subprocess, 'run', lambda *_a, **_k: SimpleNamespace(returncode=2, stderr='no route\n'))
    assert entry.stage_release('seed-uv', None, tmp_path) == 'no route'


def test_setup_finds_its_own_version_whichever_index_page_names_it(tmp_path, monkeypatch):
    """PyPI's servers can disagree for minutes after a release, so one page names it and the next does not."""
    uv, served, hidden = entry.seed_uv(), tmp_path / 'served', tmp_path / 'hidden'
    hidden.mkdir()
    minimal_wheel(served, 'daecore', '1.0.0')
    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'cache'))

    def stage(name, version):
        staging = tmp_path / name
        staging.mkdir()
        problem = entry.stage_release(uv, version, staging)
        assert problem is None, problem
        assert (staging / 'release' / f'daecore-{version}.dist-info').is_dir()

    with package_index(served) as index:
        monkeypatch.setenv('UV_DEFAULT_INDEX', index.url)
        stage('installer', '1.0.0')
        released = minimal_wheel(served, 'daecore', '2.0.0')
        stage('only-the-new-page-names-it', '2.0.0')
        released.rename(hidden / released.name)
        stage('only-the-page-already-read-names-it', '2.0.0')


def test_a_lost_connection_is_not_tried_twice(tmp_path, monkeypatch):
    calls = []
    lost = 'error: error sending request for url (https://pypi.org/simple/daecore/)\n'
    monkeypatch.setattr(entry.subprocess, 'run',
                        lambda command, **_k: calls.append(command) or SimpleNamespace(returncode=2, stderr=lost))
    assert entry.stage_release('seed-uv', '0.3.0', tmp_path) == lost.strip()
    assert len(calls) == 1


def _handover_file(path: Path, exit_code: int) -> None:
    path.parent.mkdir(parents=True)
    path.write_text(
        'import json, pathlib, sys\n'
        "request = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
        "print(json.dumps({'request': request, 'staged': pathlib.Path(request['staging']).is_dir()}), flush=True)\n"
        f'raise SystemExit({exit_code})\n',
        encoding='utf-8',
    )


@pytest.fixture
def launcher(monkeypatch):
    monkeypatch.setattr(entry, 'seed_uv', lambda: 'seed-uv')


@pytest.mark.parametrize('exit_code', [0, 1, 7])
def test_a_tree_gets_the_request_and_decides_the_exit_code(tmp_path, capfd, launcher, exit_code):
    tree = tmp_path / 'tree'
    _handover_file(tree / 'src/daecore/_handover.py', exit_code)
    assert entry.hand_over(tmp_path / 'home', ['update'], 'update', {'kind': 'source', 'tree': str(tree)}) == exit_code
    reported = json.loads(capfd.readouterr().out)
    request = reported['request']
    assert reported['staged'], 'the staging folder lasts as long as the handover'
    assert not Path(request['staging']).exists()
    assert set(request) == {
        'schema', 'mode', 'home', 'launcher_python', 'python_root', 'uv', 'staging', 'argv', 'artifact', 'screen',
    }
    assert (request['schema'], request['mode'], request['uv']) == (1, 'update', 'seed-uv')
    assert request['python_root'] == str(entry.managed_python_root())


def test_a_folder_that_is_not_a_source_tree_is_refused(tmp_path, capsys, launcher):
    assert entry.hand_over(tmp_path, ['update'], 'update', {'kind': 'source', 'tree': str(tmp_path)}) == 1
    assert 'is not a Daecore source tree' in capsys.readouterr().err


def test_a_launcher_without_uv_says_so(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(entry, 'seed_uv', lambda: None)
    assert entry.hand_over(tmp_path, ['update'], 'update', NEWEST) == 1
    assert 'reinstall the Daecore command' in capsys.readouterr().err


def _golden(name: str) -> dict:
    return json.loads((Path(__file__).parents[1] / 'fixtures' / 'update_contract' / name).read_text(encoding='utf-8'))


@pytest.mark.parametrize(('name', 'artifact'), [
    ('handover-request.json', {'kind': 'index', 'version': None}),
    ('handover-request-source.json', {'kind': 'source', 'tree': 'TREE'}),
], ids=['newest', 'source'])
def test_the_launcher_writes_the_request_every_release_must_read(tmp_path, capfd, monkeypatch, launcher, name, artifact):
    tree = tmp_path / 'tree'
    _handover_file(tree / 'src/daecore/_handover.py', 0)
    if artifact['kind'] == 'source':
        artifact = {**artifact, 'tree': str(tree)}
    monkeypatch.setattr(entry, 'stage_release', lambda _uv, _version, staging: _handover_file(
        staging / 'release' / 'daecore' / '_handover.py', 0))

    assert entry.hand_over(tmp_path / 'home', ['update'], 'update', artifact) == 0

    request = json.loads(capfd.readouterr().out)['request']
    golden = _golden(name)
    assert set(request) == set(golden)
    assert request['schema'] == golden['schema']
    assert set(request['artifact']) == set(golden['artifact'])


@pytest.mark.parametrize('extra', [{}, {'added_by_a_later_release': 1}], ids=['as-written', 'with-an-added-field'])
def test_a_kit_is_found_from_the_id_alone(tmp_path, capfd, monkeypatch, launcher, extra):
    home = tmp_path / 'home'
    _handover_file(home / 'recovery/updates/abc/kit/daecore/_handover.py', 0)
    (home / 'runtime-update.json').write_text(
        json.dumps({**_golden('runtime-update.json'), 'id': 'abc', **extra}), encoding='utf-8',
    )
    monkeypatch.setattr(entry, 'stage_release', lambda *_args: 'the index is down')

    assert entry.hand_over(home, ['update'], 'update', NEWEST) == 0
    assert json.loads(capfd.readouterr().out)['request']['mode'] == 'recover'


def test_a_staged_release_gets_control(tmp_path, capfd, monkeypatch, launcher):
    def stage(_uv, version, staging):
        assert version is None
        _handover_file(staging / 'release/daecore/_handover.py', 0)

    monkeypatch.setattr(entry, 'stage_release', stage)
    assert entry.hand_over(tmp_path, ['update'], 'update', NEWEST) == 0
    assert json.loads(capfd.readouterr().out)['request']['artifact'] == NEWEST


def test_staging_that_fails_prints_why_when_no_update_is_interrupted(tmp_path, capsys, monkeypatch, launcher):
    monkeypatch.setattr(entry, 'stage_release', lambda *_a: 'no route to the index')
    assert entry.hand_over(tmp_path, ['update'], 'update', NEWEST) == 1
    row, fix = capsys.readouterr().err.splitlines()
    assert row.startswith('  ✗ New version not installed · ') and row.endswith(' — no route to the index')
    assert fix == '    fix: daecore update'


def _uv_cannot_start(*_arguments):
    raise OSError(5, 'Access is denied')


@pytest.mark.parametrize(('uv', 'stage'), [
    ('seed-uv', lambda *_a: 'no route to the index'),
    ('seed-uv', _uv_cannot_start),
    (None, None),
], ids=['the-index-is-down', 'uv-cannot-start', 'uv-is-missing'])
def test_an_interrupted_update_finishes_from_its_kit_when_nothing_can_be_staged(
    tmp_path, capfd, monkeypatch, uv, stage,
):
    monkeypatch.setattr(entry, 'seed_uv', lambda: uv)
    monkeypatch.setattr(entry, 'stage_release', stage)
    (tmp_path / 'runtime-update.json').write_text(json.dumps({'id': 'abc'}), encoding='utf-8')
    _handover_file(tmp_path / 'recovery/updates/abc/kit/daecore/_handover.py', 0)
    assert entry.hand_over(tmp_path, ['update'], 'update', NEWEST) == 0
    request = json.loads(capfd.readouterr().out)['request']
    assert (request['mode'], request['uv']) == ('recover', uv)


def test_a_uv_that_cannot_start_is_reported_when_no_update_is_interrupted(tmp_path, capsys, monkeypatch, launcher):
    monkeypatch.setattr(entry, 'stage_release', _uv_cannot_start)
    assert entry.hand_over(tmp_path, ['update'], 'update', NEWEST) == 1
    assert 'New version not installed' in (err := capsys.readouterr().err) and 'uv could not start (Access is denied)' in err


@pytest.mark.parametrize('journal', ['not json', '{}', '[]', '{"id": "missing"}'])
def test_an_unreadable_journal_is_no_kit_to_run(tmp_path, capsys, monkeypatch, launcher, journal):
    monkeypatch.setattr(entry, 'stage_release', lambda *_a: 'no route to the index')
    (tmp_path / 'runtime-update.json').write_text(journal, encoding='utf-8')
    assert entry.hand_over(tmp_path, ['update'], 'update', NEWEST) == 1
    assert 'New version not installed' in capsys.readouterr().err


@pytest.mark.parametrize('verb', ['status', 'doctor'])
@pytest.mark.parametrize(('selection', 'reason', 'action'), [
    (FRESH, 'not_set_up', 'daecore setup'),
    (DAMAGED, 'runtime_unavailable', 'daecore update'),
])
def test_diagnosis_without_a_runtime_still_answers_in_json(capsys, verb, selection, reason, action):
    assert entry.answer_without_runtime('daecore', [verb, '--json'], selection) == 1
    streams = capsys.readouterr()
    assert json.loads(streams.out)['blocker'] == {
        'reason_code': reason, 'owner': action.split()[1], 'action': action,
    }
    assert streams.err == ''


def test_a_fresh_launcher_answers_version_and_help_itself(capsys, monkeypatch):
    monkeypatch.setattr(entry, 'own_version', lambda: '0.3.0')
    assert entry.answer_without_runtime('daecore', ['--version'], FRESH) == 0
    assert capsys.readouterr().out == 'daecore 0.3.0\n'
    assert entry.answer_without_runtime('daecore', ['--help'], FRESH) == 0
    assert capsys.readouterr().out == entry.not_set_up_answer(sys.stdout)


@pytest.mark.parametrize(('args', 'answer'), [
    (['status'], 'Daecore is not set up yet\n    fix: daecore setup\n'),
    (['setup', '--check'], 'Daecore is not set up yet\n    fix: daecore setup\n'),
    (['setup', '--guide'], 'Daecore is not set up yet — the guide shows the connection setup creates\n'
                           '    fix: run daecore setup, then daecore setup --guide\n'),
])
def test_before_setup_every_command_says_so_in_one_sentence(capsys, args, answer):
    assert entry.answer_without_runtime('daecore', args, FRESH) == 1
    assert capsys.readouterr().err == f'  ▲ {answer}'


def test_a_terminal_that_cannot_draw_the_mark_gets_plain_characters():
    from tests.term.streams import Plain

    assert entry.not_set_up_answer(Plain()) == '  ! Daecore is not set up yet\n    fix: daecore setup\n'
    assert entry.not_set_up_answer(Plain(), guide=True).startswith('  ! Daecore is not set up yet -- the guide')


def test_an_agent_host_logs_one_line_before_setup(capsys):
    assert entry.answer_without_runtime('daecore-mcp', [], FRESH) == 1
    assert capsys.readouterr().err == 'daecore-mcp: Daecore is not set up yet; run daecore setup\n'


def test_a_damaged_install_is_sent_to_update(capsys):
    assert entry.answer_without_runtime('daecore', ['status'], DAMAGED) == 1
    error = capsys.readouterr().err
    assert 'runtime/current' in error and '`daecore update`' in error


def _managed_python() -> Path:
    """The interpreter of a managed Python, in the folder a purge would remove."""
    folder = entry.managed_python_root() / 'cpython-3.14.10'
    folder.mkdir(parents=True, exist_ok=True)
    return folder / ('python.exe' if sys.platform == 'win32' else 'bin/python3.14')


def _set_aside(root: Path) -> list[Path]:
    return [path for path in root.parent.iterdir() if path.name.startswith(f'{root.name}-removing-')]


@pytest.fixture
def python_root(tmp_path, monkeypatch):
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local'))
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'local'))
    if sys.platform == 'darwin':
        monkeypatch.setattr(entry.Path, 'home', lambda: tmp_path / 'local')


def _relay_script() -> Path:
    """Earlier installs can still have a script alongside the newer connection folders."""
    script = entry.managed_python_root().with_name('relay') / 'mcp_relay.py'
    script.parent.mkdir(parents=True)
    script.write_bytes(b'# relay')
    return script


def test_a_purge_removes_the_managed_python_its_runtime_ran_on(python_root):
    root = entry.managed_python_root()
    relay = _relay_script()
    neighbor = root.with_name('relay-removing-notes')
    neighbor.mkdir()
    assert entry.remove_managed_python(_managed_python()) is None
    assert neighbor.is_dir()
    assert not root.exists() and not _set_aside(root)
    assert not relay.parent.exists(), 'the relay script belongs to the same installation'


@pytest.mark.parametrize('ran_on', [None, Path(sys.base_prefix)], ids=['no-runtime', 'another-python'])
def test_a_runtime_that_ran_elsewhere_leaves_the_managed_python_alone(python_root, ran_on):
    """A scratch home from a source checkout, for one, never ran on it."""
    _managed_python()
    relay = _relay_script()
    assert entry.remove_managed_python(ran_on) is None
    assert (entry.managed_python_root() / 'cpython-3.14.10').is_dir()
    assert relay.is_file(), 'the installation that owns the relay was not the one removed'


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows alone refuses to delete a running program')
def test_a_managed_python_still_running_is_moved_aside_whole(python_root):
    """Deleted in place it would keep only the files in use, which no install can start or repair."""
    import os
    import shutil
    import subprocess

    root = entry.managed_python_root()
    python = _managed_python()
    base = Path(sys.base_prefix)
    version = f'{sys.version_info.major}{sys.version_info.minor}'
    for name in ('python.exe', f'python{version}.dll', 'python3.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
        if (base / name).is_file():
            shutil.copy2(base / name, python.parent / name)
    with subprocess.Popen(
        [str(python), '-c', 'print("running", flush=True); import time; time.sleep(60)'],
        env={**os.environ, 'PYTHONHOME': str(base)}, stdout=subprocess.PIPE, text=True,
    ) as holder:
        try:
            assert holder.stdout.readline().strip() == 'running'
            left = entry.remove_managed_python(python)
            assert not root.exists(), 'the next install must find the place empty'
            assert left and str(_set_aside(root)[0]) in left, 'the purge reports what the program still holds'
        finally:
            holder.kill()
    assert entry.remove_managed_python(python) is None
    assert not _set_aside(root), 'a later call clears what the program held'


@pytest.mark.parametrize(('journal', 'selection', 'route'), [
    (None, FRESH, None),
    ('{"phase": "applying"}', FRESH, ('repair', NEWEST)),
    ('{"phase": "applying"}', DAMAGED, ('repair', NEWEST)),
    ('not json', FRESH, ('repair', NEWEST)),
    ('{"phase": "complete"}', FRESH, None),
    ('{"phase": "applying"}', RUNNING, None),
], ids=['no-journal', 'unfinished', 'unfinished-damaged', 'unreadable', 'finished', 'runtime-finishes-it'])
def test_an_uninstall_that_lost_its_runtime_stages_the_newest_release(tmp_path, journal, selection, route):
    """Only a runtime can finish an uninstall, so one that lost its runtime gets the newest release's."""
    from daecore.daemon.uninstall_transaction import uninstall_journal_path

    # Where the product writes its journal, so this also proves the launcher reads that same file.
    path = uninstall_journal_path()
    if journal is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(journal, encoding='utf-8')
    assert entry.handover_route('daecore', ['uninstall', '--purge'], selection, tmp_path / 'home') == route


@pytest.mark.skipif(sys.platform != 'win32', reason='only Windows keeps a running runtime from being deleted')
@pytest.mark.parametrize(('exit_code', 'purge', 'ends'), [
    (entry.REMOVE_HOME_EXIT, True, False), (entry.REMOVE_RUNTIME_EXIT, False, False),
    (entry.END_PURGE_EXIT, True, True), (entry.END_UNINSTALL_EXIT, False, True)])
def test_the_launcher_removes_the_runtime_a_staged_release_finished_an_uninstall_from(
    tmp_path, monkeypatch, capsys, launcher, exit_code, purge, ends,
):
    target = tmp_path / 'home' / 'runtime' / 'daecore-9'

    def stage(_uv, _version, staging):
        path = staging / 'release/daecore/_handover.py'
        path.parent.mkdir(parents=True)
        path.write_text(
            'import json, os, pathlib, sys\n'
            "request = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf-8'))\n"
            "assert os.environ.get('DAECORE_LAUNCHER_WAITING') == '1'\n"
            "assert os.environ.get('DAECORE_LAUNCHER_ENDS_SCREEN') == '1'\n"
            f"(pathlib.Path(request['staging']) / {entry.UNINSTALL_RUNTIME_NAME!r}).write_text({str(target)!r})\n"
            f'raise SystemExit({exit_code})\n',
            encoding='utf-8',
        )

    removed = []
    monkeypatch.setattr(entry, 'stage_release', stage)
    monkeypatch.setattr(entry, 'remove_uninstalled_runtime',
                        lambda home, runtime, *, purge: removed.append((home, runtime, purge)) or 0)

    assert entry.hand_over(tmp_path / 'home', ['uninstall', '--purge'], 'repair', NEWEST) == 0
    assert removed == [(tmp_path / 'home', target, purge)]
    assert ('Removed from this device' in capsys.readouterr().out) is ends


def test_ctrl_c_while_a_release_downloads_ends_with_the_cancelled_line(tmp_path, capsys, monkeypatch, launcher):
    def interrupted(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(entry, 'stage_release', interrupted)
    assert entry.hand_over(tmp_path / 'home', ['update'], 'update', NEWEST) == 130
    err = capsys.readouterr().err
    assert 'Cancelled' in err and err.rstrip().endswith('nothing changed')


def test_the_request_carries_the_loaders_clock_to_the_install_code(tmp_path, capfd, monkeypatch, launcher):
    monkeypatch.setattr(entry, 'stage_release', lambda _uv, _version, staging: _handover_file(
        staging / 'release' / 'daecore' / '_handover.py', 0))
    assert entry.hand_over(tmp_path / 'home', ['update'], 'update', NEWEST) == 0
    screen = json.loads(capfd.readouterr().out)['request']['screen']
    assert set(screen) == {'started', 'label', 'written'}
    assert screen['label'] == 'Checking for updates' and screen['written'] is False, 'a pipe shows no loader'
