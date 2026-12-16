from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]


def _load_runner():
    spec = importlib.util.spec_from_file_location('run_full_suite', ROOT / 'scripts/run_full_suite.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_phases_run_each_test_once() -> None:
    """Perf tests run alone without workers, and the main phase runs the rest."""
    (main, main_args), (perf, perf_args) = _load_runner().phases(8)
    assert (main, perf) == ('main', 'perf')
    assert main_args[:2] == ['-n', '8'] and main_args[-1] == 'tests'
    assert main_args[main_args.index('-m') + 1] == 'not perf'
    assert perf_args[perf_args.index('-m') + 1] == 'perf' and 'no:xdist' in perf_args and perf_args[-1] == 'tests'


def test_every_phase_runs_and_any_failure_fails_the_run(monkeypatch, tmp_path, capsys) -> None:
    runner = _load_runner()
    codes, commands = iter((1, 0)), []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=next(codes))

    monkeypatch.setattr(runner.subprocess, 'run', run)
    base = tmp_path / 'new' / 'run'
    assert runner.main(['--basetemp', str(base)]) == 1
    # pytest creates each phase's directory, but only inside an existing parent.
    assert base.is_dir()
    assert [command[command.index('--basetemp') + 1] for command in commands] == [
        str(base / name) for name in ('main', 'perf')]
    assert 'main: failed (exit 1)' in capsys.readouterr().out


def test_relative_basetemp_is_resolved_before_changing_the_child_directory(monkeypatch, tmp_path) -> None:
    runner = _load_runner()
    monkeypatch.chdir(tmp_path)
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, 'run', run)
    assert runner.main(['--basetemp', 'audit-run']) == 0
    assert (tmp_path / 'audit-run').is_dir()
    for (command, options), phase in zip(calls, ('main', 'perf'), strict=True):
        supplied = Path(command[command.index('--basetemp') + 1])
        actual = supplied if supplied.is_absolute() else options['cwd'] / supplied
        assert actual == tmp_path / 'audit-run' / phase


def test_main_phase_shards_run_each_file_once() -> None:
    """CI splits the main phase across machines; no file may run twice or never."""
    runner = _load_runner()
    whole = runner.main_phase_files(1, 1)
    assert whole
    for count in (3, 4):
        shards = [runner.main_phase_files(index, count) for index in range(1, count + 1)]
        assert all(shards)
        assert sorted(name for shard in shards for name in shard) == whole


def test_shards_share_the_slow_files_evenly(monkeypatch, tmp_path) -> None:
    """One shard holding several slow files would keep the whole run waiting."""
    runner = _load_runner()
    (tmp_path / 'tests/.hidden').mkdir(parents=True)
    for name in ('a', 'b', 'c', 'd', 'new', '.hidden/test_x'):
        (tmp_path / f'tests/test_{name}.py' if '/' not in name else tmp_path / f'tests/{name}.py').touch()
    timings = tmp_path / 'timings.json'
    # A file that is gone changes nothing, and a new one counts as a quick one.
    timings.write_text('{"tests/test_a.py": 90, "tests/test_b.py": 80, "tests/test_c.py": 70, "tests/gone.py": 500}',
                       encoding='utf-8')
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'TIMINGS', timings)
    assert [runner.main_phase_files(index, 2) for index in (1, 2)] == [
        ['tests/test_a.py', 'tests/test_d.py', 'tests/test_new.py'], ['tests/test_b.py', 'tests/test_c.py'],
    ]


def test_a_machine_runs_only_its_phases_and_shard(monkeypatch, tmp_path) -> None:
    runner = _load_runner()
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, 'run', run)
    assert runner.main(['--basetemp', str(tmp_path), '--phases', 'main', '--shard', '2/4']) == 0
    (command,) = commands
    assert command[-1].startswith('@') and 'tests' not in command
    assert Path(command[-1][1:]).read_text(encoding='utf-8').split() == runner.main_phase_files(2, 4)
    assert runner.main(['--basetemp', str(tmp_path), '--phases', 'perf']) == 0
    assert [command[command.index('--basetemp') + 1] for command in commands[1:]] == [str(tmp_path / 'perf')]


def test_hosted_phases_keep_separate_reports_and_do_not_restart_a_crashed_worker(monkeypatch, tmp_path, capsys):
    runner = _load_runner()
    commands, environments = [], []
    reports = tmp_path / 'reports'

    def run(command, **kwargs):
        if not commands:
            reports.mkdir()
            (reports / 'main.flaky.json').write_text('[{"nodeid": "a"}, {"nodeid": "b"}]', encoding='utf-8')
        commands.append(command)
        environments.append(kwargs['env'])
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(runner.subprocess, 'run', run)
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('FORCE_COLOR', '0')
    monkeypatch.setenv('PY_COLORS', '1')
    assert runner.main(['--basetemp', str(tmp_path), '--report-dir', str(reports)]) == 0
    main, perf = commands
    assert main[1:3] == [str(ROOT / 'scripts/ci_pytest.py'), str(reports / 'main')]
    assert perf[1:3] == [str(ROOT / 'scripts/ci_pytest.py'), str(reports / 'perf')]
    assert '--max-worker-restart=0' in main and '--max-worker-restart=0' not in perf
    # The entry point reads pytest's record of failed tests to run each once more alone.
    assert 'no:cacheprovider' not in main + perf
    # Shell color overrides must not change test output away from a hosted runner's defaults.
    assert all(not ({'NO_COLOR', 'FORCE_COLOR', 'PY_COLORS'} & environment.keys()) for environment in environments)
    shown = capsys.readouterr().out
    assert ' main: passed, 2 flaky in' in shown and ' perf: passed in' in shown
