"""Output-boundary evidence for daemon, setup, update, and runtime leaves."""
from __future__ import annotations


def test_update_quiet_failure_tail_remains_plain_pipe_safe_data(monkeypatch, capsys, tmp_path):
    import sys

    from daecore.cli.commands.update import installed_runtime

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    command = [sys.executable, '-u', '-c',
               "import sys; print('tool stdout'); print('tool stderr', file=sys.stderr); sys.exit(1)"]

    rc = installed_runtime.run_quietly(command)

    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    [log] = (tmp_path / 'update-errors').glob('*.log')
    assert captured.err == f"tool stdout\ntool stderr\nFull output: {log}\n"
    assert "\x1b[" not in captured.err
