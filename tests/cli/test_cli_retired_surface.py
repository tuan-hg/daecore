"""Retired CLI leaves are absent from both help and parsing."""
from tests.cli.test_cli_help_surface import _run_cli, _screen_commands


def test_public_rename_has_no_aliases_even_in_developer_mode():
    for argv in [('absorb',), ('unregister',), ('version',), ('help',), ('reports', '--help'),
                 ('reports', 'audit'), ('reports', 'telemetry'), ('memory', 'revert-correction'),
                 ('store', 'backup'), ('store', 'restore'), ('store', 'export'), ('store', 'import'),
                 ('--traceback', 'search', 'needle')]:
        result = _run_cli(*argv, env={'DAECORE_SHOW_DEV': '1'})
        assert result.returncode == 2, (argv, result.stdout, result.stderr)


def test_retired_memory_leaves_are_not_parseable() -> None:
    # Retired verbs must be gone from parsing, not merely hidden.
    for verb in (
        'synthesize', 'budget', 'graph', 'compact',
        'bootstrap-golden', 'eval-context', 'capture-context', 'baseline',
        'eval', 'export-training',
    ):
        result = _run_cli('memory', verb, env={'DAECORE_SHOW_DEV': '1'})
        assert result.returncode == 2, verb
        assert f"'{verb}' is not a" in result.stderr, verb


def test_discover_is_not_parseable() -> None:
    result = _run_cli('discover', env={'DAECORE_SHOW_DEV': '1'})

    assert result.returncode == 2
    assert "'discover' is not a" in result.stderr




def test_singular_report_is_not_parseable() -> None:
    result = _run_cli('report', 'stats')

    assert result.returncode == 2
    assert "'report' is not a" in result.stderr




def test_runtime_group_is_not_parseable() -> None:
    # The whole group retired without aliases: rollback moved behind the
    # activation transaction, hosts behind `daecore setup`, and the
    # installed-target/history inventory left the product surface. The
    # historical `warm` and `reranker-diagnostics` spellings stay gone too.
    result = _run_cli('runtime', env={'DAECORE_SHOW_DEV': '1'})
    assert result.returncode == 2
    assert "'runtime' is not a" in result.stderr
    for tail in (
        ('runtime', 'rollback'),
        ('runtime', 'versions'),
        ('runtime', 'hosts'),
        ('runtime', 'warm'),
        ('runtime', 'reranker-diagnostics'),
    ):
        result = _run_cli(*tail, env={'DAECORE_SHOW_DEV': '1'})
        assert result.returncode == 2, tail
        assert "'runtime' is not a" in result.stderr, tail


def test_models_group_is_not_parseable() -> None:
    # Status owns the serving posture, Doctor the model evidence, and
    # `daecore update --models` repairs a missing or damaged model, so the
    # group retired without aliases.
    for tail in (('models',), ('models', 'prepare'), ('models', 'status')):
        result = _run_cli(*tail, env={'DAECORE_SHOW_DEV': '1'})
        assert result.returncode == 2, tail
        assert "'models' is not a" in result.stderr, tail
    for env in (None, {'DAECORE_SHOW_DEV': '1'}):
        assert 'models' not in _screen_commands(_run_cli('--help', env=env).stdout)
