"""The one-time reranker qualification command is retired, not hidden."""

from tests.cli.test_cli_help_surface import _run_cli, _screen_commands


def test_reranker_diagnostics_is_absent_from_help_and_parsing() -> None:
    normal = _run_cli("runtime", "--help")
    dev = _run_cli("runtime", "--help", env={"DAECORE_SHOW_DEV": "1"})

    assert normal.returncode == 0
    assert dev.returncode == 0
    assert "reranker-diagnostics" not in _screen_commands(normal.stdout)
    assert "reranker-diagnostics" not in _screen_commands(dev.stdout)
    assert _run_cli("runtime", "reranker-diagnostics").returncode != 0
