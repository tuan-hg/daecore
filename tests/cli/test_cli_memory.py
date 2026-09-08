"""CLI wiring tests for delegated setup/install and memory subcommands."""
from __future__ import annotations

import importlib
import sys
import types

import pytest

from tests._helpers.evidence_ids import corr_ref, mem_ref


def _stub_deps() -> None:
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_deps()
from daecore import cli  # noqa: E402
from daecore.cli.parser import _build_command_handlers, build_parser  # noqa: E402
from daecore.cli.parser.handlers import LazyHandler  # noqa: E402

# Direct handler invocations reach guarded store writers without the parser's
# admission step; run the module under the registered internal coordinator.
pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _selected_handler(args) -> LazyHandler:
    for name, value in vars(args).items():
        if name.endswith('_func') and isinstance(value, LazyHandler):
            return value
    return _build_command_handlers()[args.cmd]


@pytest.mark.parametrize('argv', [
    ['remember', 'a note', '--tier', 'working'],
    ['remember', 'a note', '--tier', 'short'],
    ['remember', 'a note', '--tier', 'long'],
    ['memory', 'search', 'needle'],
    ['memory', 'map'],
    ['search', 'needle', '--limit', '3'],
    ['search', 'needle', '-n', '3'],
])
def test_removed_creation_and_memory_surfaces_are_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_visible_revert_correction_command_restores_the_exact_target(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore.cli import exit_codes
    from daecore.cli.memory_commands import verbs
    from daecore.memory.correction import supersede_record
    from daecore.memory.store import MemoryStore

    store = MemoryStore(tmp_path)
    try:
        target = store.remember('the retained correction target').record
        correction = supersede_record(
            store,
            target.id,
            reason='retire an incorrect statement',
        )
        monkeypatch.setattr(verbs, '_memory_store', lambda _args: store)

        code = verbs.cmd_correction_revert(types.SimpleNamespace(
            correction_id=correction['correction_id'],
            reason='restore the correct statement',
        ))

        assert code == exit_codes.OK
        assert store.get(target.id).is_current
        assert target.id in capsys.readouterr().out
    finally:
        store.close()


@pytest.mark.parametrize('argv', [
    ['store', 'forget', 'mem_' + '1' * 64],
    ['store', 'forget', '--workspace', 'repo'],
    ['store', 'forget', '--before', '2025-01-01'],
    ['store', 'forget', '--status'],
    ['store', 'forget', '--cancel', 'fg_1'],
    ['store', 'forget', '--execute-due'],
    ['store', 'recover', '--from', 'snapshot-dir'],
    ['forget', '--before', '2025-01-01'],
    ['forget', '--now', 'mem_' + '1' * 64],
    ['forget', '--force', 'mem_' + '1' * 64],
    ['forget', '--privacy-erase'],
])
def test_retired_forget_spellings_are_unparseable(argv: list[str]) -> None:
    # The recoverable forget/recover surface is fully retired: no store-group
    # spelling, no time-scoped --before, no status/cancel flag forms, no
    # hidden executor flag, and none of the old force/now/privacy switches
    # parse anywhere. `daecore forget` with its positional action words is
    # the only erasure surface.
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


@pytest.mark.parametrize(
    ('argv', 'handler_name', 'expected'),
    [
        (
            ['daecore', 'search', 'needle'],
            'cmd_search',
            {'cmd': 'search', 'query': 'needle'},
        ),
        (
            ['daecore', 'memory', 'tier', mem_ref('1'), 'long'],
            'cmd_memory_tier',
            {'memory_cmd': 'tier', 'id': mem_ref('1'), 'mode': 'long'},
        ),
        (
            ['daecore', 'memory', 'revert-correction', corr_ref('123'), '--reason', 'oops'],
            'cmd_correction_revert',
            {'cmd': 'memory', 'memory_cmd': 'revert-correction', 'correction_id': corr_ref('123'), 'reason': 'oops'},
        ),
        (
            ['daecore', 'store', 'export', 'receive.json'],
            'cmd_export',
            {'cmd': 'store', 'store_cmd': 'export', 'receive_file': 'receive.json', 'json': False},
        ),
        (
            ['daecore', 'store', 'import', 'receive.json', '--listen', '192.0.2.10:7700'],
            'cmd_import',
            {
                'cmd': 'store', 'store_cmd': 'import', 'receive_file': 'receive.json',
                'listen': '192.0.2.10:7700', 'json': False,
            },
        ),
        (
            ['daecore', 'store', 'backup', '--json', 'full-backup'],
            'cmd_backup',
            {'cmd': 'store', 'store_cmd': 'backup', 'path': 'full-backup', 'json': True},
        ),
        (
            [
                'daecore',
                'store',
                'restore',
                'checkpoint',
                '--yes',
            ],
            'cmd_restore',
            {
                'cmd': 'store',
                'store_cmd': 'restore',
                'path': 'checkpoint',
                'yes': True,
            },
        ),
        (
            ['daecore', 'search', '--inspect', mem_ref('123'), '--json'],
            'cmd_search',
            {
                'cmd': 'search',
                'inspect': mem_ref('123'),
                'json': True,
            },
        ),
        (
            ['daecore', 'forget', 'mem_' + '1' * 64],
            'cmd_forget',
            {
                'cmd': 'forget',
                'target': 'mem_' + '1' * 64,
                'request': None,
                'workspace': None,
                'all': False,
                'yes': False,
                'json': False,
            },
        ),
        (
            ['daecore', 'forget', '--workspace', 'repo', '--yes'],
            'cmd_forget',
            {
                'cmd': 'forget',
                'target': None,
                'workspace': 'repo',
                'all': False,
                'yes': True,
            },
        ),
        (
            ['daecore', 'forget', '--all'],
            'cmd_forget',
            {
                'cmd': 'forget',
                'target': None,
                'all': True,
            },
        ),
        (
            ['daecore', 'forget', 'status'],
            'cmd_forget',
            {
                'cmd': 'forget',
                'target': 'status',
                'request': None,
            },
        ),
        (
            ['daecore', 'forget', 'undo', 'fg_123'],
            'cmd_forget',
            {
                'cmd': 'forget',
                'target': 'undo',
                'request': 'fg_123',
            },
        ),
        (
            # A flag between the two positionals must not eat the request id:
            # dispatch reorders forget tokens before parsing, so the one
            # command that cancels a permanent erasure parses in every
            # documented order.
            ['daecore', 'forget', 'undo', '--json', 'fg_123'],
            'cmd_forget',
            {
                'cmd': 'forget',
                'target': 'undo',
                'request': 'fg_123',
                'json': True,
            },
        ),
        (
            # The --incremental command-mode is retired (refresh = always a full
            # deliberate rebuild; the live per-chunk delta is the watcher's job).
            # A bare `refresh` dispatches to cmd_refresh.
            ['daecore', 'refresh'],
            'cmd_refresh',
            {
                'cmd': 'refresh',
            },
        ),
    ],
)
def test_cli_commands_dispatch_to_expected_handler(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    handler_name: str,
    expected: dict[str, object],
) -> None:
    seen: list[object] = []

    def _handler(args) -> int:
        seen.append(args)
        return 0

    from daecore.cli.parser.dispatch import _ordered_leaf_argv

    # Handler selection mirrors dispatch, including the forget token
    # normalization dispatch applies before parsing.
    tokens = argv[1:]
    parsed = build_parser().parse_args(_ordered_leaf_argv(tokens) or tokens)
    selected = _selected_handler(parsed)
    assert selected.name == handler_name
    owner = importlib.import_module(f'daecore.cli.{selected.module}')
    monkeypatch.setattr(owner, handler_name, _handler)
    monkeypatch.setattr(sys, 'argv', argv)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 0
    assert len(seen) == 1
    args = seen[0]
    for attr, value in expected.items():
        assert getattr(args, attr) == value
