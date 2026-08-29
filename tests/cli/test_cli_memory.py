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
from tests._helpers.memory_state import set_exact_record_state  # noqa: E402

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
    ['memory', 'search', 'needle', '--tier', 'working'],
])
def test_creation_tier_and_removed_search_tier_are_rejected(argv: list[str]) -> None:
    # Creation no longer accepts a retention decision. Memory search keeps a
    # short/long result filter, but must still reject obsolete tier values.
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


@pytest.mark.parametrize(('argv', 'expected_tier'), [
    (['memory', 'search', 'needle', '--tier', 'short'], 'short'),
    (['memory', 'search', 'needle', '--tier', 'long'], 'long'),
])
def test_tier_flag_accepts_surviving_tiers(argv: list[str], expected_tier: str | None) -> None:
    ns = build_parser().parse_args(argv)
    assert ns.tier == expected_tier
    assert ns.tier in {'short', 'long'}


@pytest.mark.parametrize(
    ('argv', 'handler_name', 'expected'),
    [
        (
            ['daecore', 'memory', 'search', 'needle', '--limit', '3'],
            'cmd_memory_search',
            {'memory_cmd': 'search', 'query': 'needle', 'limit': 3},
        ),
        (
            ['daecore', 'memory', 'tier', mem_ref('1'), 'long'],
            'cmd_memory_tier',
            {'memory_cmd': 'tier', 'id': mem_ref('1'), 'mode': 'long'},
        ),
        (
            ['daecore', 'memory', 'sync-native', '--confirm-detected', '--format', 'json'],
            'cmd_memory_sync_native',
            {'memory_cmd': 'sync-native', 'confirm_detected': True, 'format': 'json'},
        ),
        (
            ['daecore', 'memory', 'revert-correction', corr_ref('123'), '--reason', 'oops'],
            'cmd_correction_revert',
            {'cmd': 'memory', 'memory_cmd': 'revert-correction', 'correction_id': corr_ref('123'), 'reason': 'oops'},
        ),
        (
            ['daecore', 'store', 'export', '--format', 'portable', 'backup.jsonl'],
            'cmd_export',
            {'cmd': 'store', 'store_cmd': 'export', 'format': 'portable', 'archive': 'backup.jsonl'},
        ),
        (
            ['daecore', 'store', 'import', 'archive', 'backup.jsonl', '--force'],
            'cmd_import',
            {
                'cmd': 'store', 'store_cmd': 'import', 'import_cmd': 'archive',
                'archive': 'backup.jsonl', 'force': True,
            },
        ),
        (
            ['daecore', 'store', 'backup', '--force', 'full-backup'],
            'cmd_backup',
            {'cmd': 'store', 'store_cmd': 'backup', 'path': 'full-backup', 'force': True},
        ),
        (
            [
                'daecore',
                'store',
                'restore',
                'checkpoint',
                '--force',
            ],
            'cmd_restore',
            {
                'cmd': 'store',
                'store_cmd': 'restore',
                'path': 'checkpoint',
                'force': True,
            },
        ),
        (
            ['daecore', 'reports', 'inspect', 'record', mem_ref('123'), '--format', 'json'],
            'cmd_inspect',
            {
                'cmd': 'reports',
                'reports_cmd': 'inspect',
                'inspect_target': 'record',
                'memory_id': mem_ref('123'),
                'format': 'json',
            },
        ),
        (
            ['daecore', 'reports', 'inspect', mem_ref('123')],
            'cmd_inspect',
            {
                'cmd': 'reports',
                'reports_cmd': 'inspect',
                'inspect_target': mem_ref('123'),
                'memory_id': None,
                'format': 'markdown',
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

    from daecore.cli.parser.dispatch import _forget_ordered_argv

    # Handler selection mirrors dispatch, including the forget token
    # normalization dispatch applies before parsing.
    tokens = argv[1:]
    parsed = build_parser().parse_args(_forget_ordered_argv(tokens) or tokens)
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


# --- memory map ---------------------------------------------------------
#
# These tests check the deferred target without importing its command owner.


def test_memory_map_wires_handler_and_parses_flags() -> None:
    ns = build_parser().parse_args([
        'memory', 'map', '--type', 'trap', '--tier', 'long',
        '--tier-mode', 'pinned_long', '--attention', 'active',
        '--workspace', 'daecore',
        '--limit', '5', '--all', '--json',
    ])

    assert ns.memory_func.module == 'memory_commands.inventory'
    assert ns.memory_func.name == 'cmd_memory_map'
    assert ns.memory_cmd == 'map'
    assert ns.type == 'trap'
    # `--tier` filters the tier a record is currently IN; `--tier-mode` filters
    # how it got there. They are separate questions and separate flags.
    assert ns.tier == 'long'
    assert ns.tier_mode == 'pinned_long'
    assert ns.attention == 'active'
    assert ns.workspace == 'daecore'
    assert ns.limit == 5
    assert ns.all is True
    assert ns.json is True


def test_memory_map_defaults_have_no_filters_and_json_off() -> None:
    ns = build_parser().parse_args(['memory', 'map'])

    assert ns.memory_func.module == 'memory_commands.inventory'
    assert ns.memory_func.name == 'cmd_memory_map'
    assert ns.memory_cmd == 'map'
    for attr in ('type', 'tier', 'tier_mode', 'attention', 'workspace'):
        assert getattr(ns, attr) is None
    assert ns.limit == 50
    assert ns.all is False
    assert ns.json is False


def test_memory_map_tier_and_attention_reject_unknown_values() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['memory', 'map', '--tier', 'bogus'])
    with pytest.raises(SystemExit):
        build_parser().parse_args(['memory', 'map', '--tier-mode', 'bogus'])
    with pytest.raises(SystemExit):
        build_parser().parse_args(['memory', 'map', '--attention', 'bogus'])
    # The two-state attention axis: the retired third state must not be
    # quietly accepted as an unrecognised-but-harmless filter.
    with pytest.raises(SystemExit):
        build_parser().parse_args(['memory', 'map', '--attention', 'established'])


def test_cmd_memory_map_runs_default_and_json_against_a_real_store(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from daecore.cli.common import _load_config
    from daecore.cli.memory_commands.inventory import MEMORY_MAP_SCHEMA_VERSION, cmd_memory_map
    from daecore.memory.store import MemoryStore
    from tests._helpers.records import make_record

    assert MEMORY_MAP_SCHEMA_VERSION == 3

    # Seed through the same single-authority resolver cmd_memory_map uses.
    store = MemoryStore(_load_config(types.SimpleNamespace()))
    record = make_record(
        'Mirror Daecore changes to the sibling OSS repo.',
        content_types=['trap'],
    )
    set_exact_record_state(store, [record])
    def _args(**overrides):
        base = dict(
            type=None, tier=None, tier_mode=None, attention=None, workspace=None,
            limit=50, all=False, json=False,
        )
        base.update(overrides)
        return types.SimpleNamespace(**base)

    assert cmd_memory_map(_args()) == 0
    capsys.readouterr()  # discard human-rendered dashboard chrome

    assert cmd_memory_map(_args(json=True)) == 0
    dashboard = json.loads(capsys.readouterr().out)
    assert dashboard['ok'] is True
    assert dashboard['schema_version'] == MEMORY_MAP_SCHEMA_VERSION
    assert dashboard['totals']['total_records'] == 1
    assert 'by_class' not in dashboard['annotations']

    assert cmd_memory_map(_args(type='trap', json=True)) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing['ok'] is True
    assert listing['count'] == 1
    assert listing['records'][0]['id'] == record.id
