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
    """Evaluation tests stay out of the main phase, whose workers would otherwise
    all import PyTorch, and perf tests run alone without workers."""
    (main, main_args), (evaluation, eval_args), (perf, perf_args) = _load_runner().phases(8, 2)
    assert (main, evaluation, perf) == ('main', 'eval', 'perf')
    assert main_args[:2] == ['-n', '8'] and '--ignore=tests/eval' in main_args and main_args[-1] == 'tests'
    assert eval_args[:2] == ['-n', '2'] and eval_args[-1] == 'tests/eval'
    for args in (main_args, eval_args):
        assert args[args.index('-m') + 1] == 'not perf'
    assert perf_args[perf_args.index('-m') + 1] == 'perf' and 'no:xdist' in perf_args and perf_args[-1] == 'tests'


def test_every_phase_runs_and_any_failure_fails_the_run(monkeypatch, tmp_path, capsys) -> None:
    runner = _load_runner()
    codes, commands = iter((1, 0, 0)), []

    def run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=next(codes))

    monkeypatch.setattr(runner.subprocess, 'run', run)
    base = tmp_path / 'new' / 'run'
    assert runner.main(['--basetemp', str(base)]) == 1
    # pytest creates each phase's directory, but only inside an existing parent.
    assert base.is_dir()
    assert [command[command.index('--basetemp') + 1] for command in commands] == [
        str(base / name) for name in ('main', 'eval', 'perf')]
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
    for (command, options), phase in zip(calls, ('main', 'eval', 'perf'), strict=True):
        supplied = Path(command[command.index('--basetemp') + 1])
        actual = supplied if supplied.is_absolute() else options['cwd'] / supplied
        assert actual == tmp_path / 'audit-run' / phase


def test_main_phase_shards_run_each_file_once() -> None:
    """CI splits the main phase across machines; no file may run twice or never."""
    runner = _load_runner()
    whole = runner.main_phase_files(1, 1)
    shards = [runner.main_phase_files(index, 4) for index in range(1, 5)]
    assert all(shards)
    assert sorted(name for shard in shards for name in shard) == whole
    assert whole and not any(name.startswith('tests/eval/') for name in whole)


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
    assert runner.main(['--basetemp', str(tmp_path), '--phases', 'eval,perf']) == 0
    assert [command[command.index('--basetemp') + 1] for command in commands[1:]] == [
        str(tmp_path / 'eval'), str(tmp_path / 'perf')]
