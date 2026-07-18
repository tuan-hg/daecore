"""CLI wiring tests for delegated setup/install and memory subcommands."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest


def _stub_deps() -> None:
    if 'sqlite_vec' not in sys.modules:
        m = types.ModuleType('sqlite_vec')
        m.load = lambda _c: None
        m.serialize_float32 = lambda v: v
        sys.modules['sqlite_vec'] = m


_stub_deps()
from daecore import cli  # noqa: E402
from daecore.cli.parser import build_parser  # noqa: E402
from daecore.memory.schema import MemoryTier  # noqa: E402

# Direct handler invocations reach guarded store writers without the parser's
# admission step; run the module under the registered internal coordinator.
pytestmark = pytest.mark.usefixtures('canonical_store_authority')


@pytest.mark.parametrize('argv', [
    ['remember', 'a note', '--tier', 'working'],
    ['memory', 'search', 'needle', '--tier', 'working'],
])
def test_tier_flag_rejects_removed_working_tier(argv: list[str]) -> None:
    # WORKING was removed from MemoryTier; the CLI --tier vocabulary must not
    # advertise it. argparse must reject 'working' at parse time, before
    # cmd_remember / cmd_memory_search reach MemoryTier(args.tier) (which would
    # otherwise raise ValueError on a stale literal).
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


@pytest.mark.parametrize('by_value', ['created_at', 'valid_at', 'observed_at'])
def test_forget_by_flag_is_rejected(by_value: str) -> None:
    # The `forget --by` selector was removed: --before now compares created_at
    # only, so argparse must reject every --by form at parse time.
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ['store', 'forget', '--before', '2025-01-01', '--by', by_value]
        )


@pytest.mark.parametrize(('argv', 'expected_tier'), [
    (['remember', 'a note', '--tier', 'short'], 'short'),
    (['remember', 'a note', '--tier', 'long'], 'long'),
    (['remember', 'a note'], 'short'),
    (['memory', 'search', 'needle', '--tier', 'long'], 'long'),
])
def test_tier_flag_accepts_surviving_tiers(argv: list[str], expected_tier: str) -> None:
    ns = build_parser().parse_args(argv)
    assert ns.tier == expected_tier
    assert ns.tier in {t.value for t in MemoryTier}


@pytest.mark.parametrize('subcommand', ['setup', 'install'])
def test_delegated_subcommands_receive_global_config_before_subcommand(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    subcommand: str,
) -> None:
    config = tmp_path / 'custom.toml'
    seen: list[list[str]] = []

    if subcommand == 'setup':
        from daecore.setup import cli as setup_cli
        monkeypatch.setattr(setup_cli, 'main', lambda argv: seen.append(list(argv)) or 0)
    else:
        from daecore.setup import install
        monkeypatch.setattr(install, 'main', lambda argv: seen.append(list(argv)) or 0)

    monkeypatch.setattr(
        sys,
        'argv',
        ['daecore', '--config', str(config), subcommand, '--yes'],
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0  # main always exits with the handler's rc
    assert seen == [['--config', str(config), '--yes']]


@pytest.mark.parametrize('subcommand', ['setup', 'install'])
def test_delegated_subcommand_config_overrides_global_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    subcommand: str,
) -> None:
    global_config = tmp_path / 'global.toml'
    local_config = tmp_path / 'local.toml'
    seen: list[list[str]] = []

    if subcommand == 'setup':
        from daecore.setup import cli as setup_cli
        monkeypatch.setattr(setup_cli, 'main', lambda argv: seen.append(list(argv)) or 0)
    else:
        from daecore.setup import install
        monkeypatch.setattr(install, 'main', lambda argv: seen.append(list(argv)) or 0)

    monkeypatch.setattr(
        sys,
        'argv',
        [
            'daecore',
            '--config',
            str(global_config),
            subcommand,
            '--config',
            str(local_config),
            '--yes',
        ],
    )

    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0  # main always exits with the handler's rc
    assert seen == [['--config', str(local_config), '--yes']]


@pytest.mark.parametrize(
    ('argv', 'handler_name', 'expected'),
    [
        (
            ['daecore', 'memory', 'search', 'needle', '--limit', '3'],
            'cmd_memory_search',
            {'memory_cmd': 'search', 'query': 'needle', 'limit': 3},
        ),
        (
            ['daecore', 'memory', 'decay', '--apply'],
            'cmd_memory_decay',
            {'memory_cmd': 'decay', 'apply': True},
        ),
        (
            ['daecore', 'memory', 'compact'],
            'cmd_memory_compact',
            {'memory_cmd': 'compact', 'apply': False},
        ),
        (
            ['daecore', 'memory', 'sync-native', '--confirm-detected', '--format', 'json'],
            'cmd_memory_sync_native',
            {'memory_cmd': 'sync-native', 'confirm_detected': True, 'format': 'json'},
        ),
        (
            ['daecore', 'memory', 'revert-correction', 'corr_123', '--reason', 'oops'],
            'cmd_correction_revert',
            {'cmd': 'memory', 'memory_cmd': 'revert-correction', 'correction_id': 'corr_123', 'reason': 'oops'},
        ),
        (
            ['daecore', 'store', 'export', '--format', 'portable', 'backup.jsonl'],
            'cmd_export',
            {'cmd': 'store', 'store_cmd': 'export', 'format': 'portable', 'archive': 'backup.jsonl'},
        ),
        (
            ['daecore', 'store', 'import', 'backup.jsonl', '--force'],
            'cmd_import',
            {'cmd': 'store', 'store_cmd': 'import', 'archive': 'backup.jsonl', 'force': True},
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
                'full-backup',
                '--force',
                '--confirm-key-migration',
            ],
            'cmd_restore',
            {
                'cmd': 'store',
                'store_cmd': 'restore',
                'path': 'full-backup',
                'force': True,
                'confirm_key_migration': True,
            },
        ),
        (
            ['daecore', 'report', 'inspect', 'record', 'mem_123', '--format', 'json'],
            'cmd_inspect',
            {
                'cmd': 'report',
                'report_cmd': 'inspect',
                'inspect_target': 'record',
                'memory_id': 'mem_123',
                'format': 'json',
            },
        ),
        (
            ['daecore', 'report', 'inspect', 'mem_123'],
            'cmd_inspect',
            {
                'cmd': 'report',
                'report_cmd': 'inspect',
                'inspect_target': 'mem_123',
                'memory_id': None,
                'format': 'markdown',
            },
        ),
        (
            ['daecore', 'store', 'forget', '--workspace', 'repo'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'workspace': 'repo',
                'before': None,
                'all': False,
                'status': None,
                'cancel': None,
                'execute_due': False,
            },
        ),
        (
            ['daecore', 'store', 'forget', '--before', '2025-01-01'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'workspace': None,
                'before': '2025-01-01',
                'all': False,
                'status': None,
                'cancel': None,
                'execute_due': False,
            },
        ),
        (
            ['daecore', 'store', 'forget', '--status'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'status': '',
            },
        ),
        (
            ['daecore', 'store', 'forget', '--cancel', 'fg_123'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'cancel': 'fg_123',
            },
        ),
        (
            ['daecore', 'store', 'forget', '--all'],
            'cmd_forget',
            {
                'cmd': 'store',
                'store_cmd': 'forget',
                'all': True,
            },
        ),
        (
            ['daecore', 'store', 'recover', '--from', 'snapshot-dir'],
            'cmd_recover',
            {
                'cmd': 'store',
                'store_cmd': 'recover',
                'snapshot': 'snapshot-dir',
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

    monkeypatch.setattr(cli, handler_name, _handler)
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
# `cmd_memory_map` is bound in parser.py via a direct import from
# daecore.cli.memory_commands, NOT via `_cli.cmd_memory_map` like every
# sibling memory verb (daecore/cli/__init__.py's explicit cmd_memory_*
# import list is out of scope for this change), so it cannot join the
# `test_cli_commands_dispatch_to_expected_handler` table above: that table
# dispatches through `cli.main()` and monkeypatches the handler as an
# attribute of the `daecore.cli` package, which `cmd_memory_map` is not.
# These tests check the same wiring directly against the parsed Namespace.


def test_memory_map_wires_handler_and_parses_flags() -> None:
    from daecore.cli.memory_commands import cmd_memory_map

    ns = build_parser().parse_args([
        'memory', 'map', '--type', 'trap', '--tier', 'long',
        '--lifecycle', 'active', '--workspace', 'daecore',
        '--flagged', '--limit', '5', '--all', '--json',
    ])

    assert ns.memory_func is cmd_memory_map
    assert ns.memory_cmd == 'map'
    assert ns.type == 'trap'
    assert ns.tier == 'long'
    assert ns.lifecycle == 'active'
    assert ns.workspace == 'daecore'
    assert ns.flagged is True
    assert ns.limit == 5
    assert ns.all is True
    assert ns.json is True


def test_memory_map_defaults_have_no_filters_and_json_off() -> None:
    from daecore.cli.memory_commands import cmd_memory_map

    ns = build_parser().parse_args(['memory', 'map'])

    assert ns.memory_func is cmd_memory_map
    assert ns.memory_cmd == 'map'
    for attr in ('type', 'tier', 'lifecycle', 'workspace'):
        assert getattr(ns, attr) is None
    assert ns.flagged is False
    assert ns.limit == 50
    assert ns.all is False
    assert ns.json is False


def test_memory_map_tier_and_lifecycle_reject_unknown_values() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['memory', 'map', '--tier', 'bogus'])
    with pytest.raises(SystemExit):
        build_parser().parse_args(['memory', 'map', '--lifecycle', 'bogus'])


def test_cmd_memory_map_runs_default_and_json_against_a_real_store(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from daecore.cli.common import _load_config
    from daecore.cli.memory_commands import cmd_memory_map
    from daecore.memory import MemoryStore, MemoryTier
    from daecore.memory.schema import MemoryRecord

    cfg = tmp_path / 'daecore.toml'
    cfg.write_text(
        '[daecore]\n'
        'repo_root = "."\n'
        '[[sources]]\n'
        'name = "docs"\n'
        'path_glob = "docs/**/*.md"\n',
        encoding='utf-8',
    )
    # Seed through `_load_config` (the same resolver `_memory_store(args)`
    # uses inside cmd_memory_map), not a bare `SimpleNamespace(repo_root=...)`
    # -- a bare namespace lacks the attributes that drive MemoryStore's
    # auto-routing, so it resolves a DIFFERENT memory_dir than a real
    # load_config()-produced config does for the same repo_root, and the
    # seeded record would silently land somewhere cmd_memory_map never reads.
    store = MemoryStore(_load_config(types.SimpleNamespace(config=str(cfg))))
    store.save_record(MemoryRecord(
        id='cli_map_test_1',
        content='Mirror Daecore changes to the sibling OSS repo.',
        tier=MemoryTier.SHORT,
        content_type='trap',
    ))

    def _args(**overrides):
        base = dict(
            config=str(cfg), type=None, tier=None, lifecycle=None, workspace=None,
            flagged=False, limit=50, all=False, json=False,
        )
        base.update(overrides)
        return types.SimpleNamespace(**base)

    assert cmd_memory_map(_args()) == 0
    capsys.readouterr()  # discard human-rendered dashboard chrome

    assert cmd_memory_map(_args(json=True)) == 0
    dashboard = json.loads(capsys.readouterr().out)
    assert dashboard['ok'] is True
    assert dashboard['schema_version'] == 1
    assert dashboard['totals']['total_records'] == 1

    assert cmd_memory_map(_args(type='trap', json=True)) == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing['ok'] is True
    assert listing['count'] == 1
    assert listing['records'][0]['id'] == 'cli_map_test_1'


# --- memory clear-flag --------------------------------------------------
#
# `cmd_memory_clear_flag` is bound in parser.py the same way as `cmd_memory_map`
# (a direct import from daecore.cli.memory_commands, not `_cli.cmd_memory_*`),
# so it cannot join the dispatch table above either. These tests check the
# wiring directly against the parsed Namespace and exercise the real handler
# against a real store, mirroring the `memory map` section above.


def test_memory_clear_flag_wires_handler_and_parses_flags() -> None:
    from daecore.cli.memory_commands import cmd_memory_clear_flag

    ns = build_parser().parse_args(['memory', 'clear-flag', 'mem_123', '--json'])

    assert ns.memory_func is cmd_memory_clear_flag
    assert ns.memory_cmd == 'clear-flag'
    assert ns.memory_id == 'mem_123'
    assert ns.json is True


def test_memory_clear_flag_defaults_json_off() -> None:
    from daecore.cli.memory_commands import cmd_memory_clear_flag

    ns = build_parser().parse_args(['memory', 'clear-flag', 'mem_123'])

    assert ns.memory_func is cmd_memory_clear_flag
    assert ns.memory_cmd == 'clear-flag'
    assert ns.memory_id == 'mem_123'
    assert ns.json is False


def test_memory_clear_flag_requires_memory_id() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(['memory', 'clear-flag'])


def _clear_flag_store(tmp_path: Path):
    from daecore.memory import MemoryStore

    return MemoryStore(
        types.SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / 'memory')
    )


def _seed_clear_flag_record(
    store,
    *,
    memory_id: str,
    flagged: bool = True,
    matched_patterns: list[str] | None = None,
):
    """Seed an ACTIVE record directly through the backend (mirrors the pattern
    in tests/server/test_scanner_flagged_recall_gate.py) -- `remember()` would
    land a CANDIDATE, which the recency browse and this handler's real-world
    targets never are. ``epistemic_class`` is stamped explicitly: an
    unstamped record round-trips through the backend as ``derived_synthesis``
    (governance class DERIVED), which the recency browse excludes for a
    reason unrelated to the scanner flag and would make a visibility
    assertion vacuous."""
    from daecore.memory import MemoryState, MemoryTier
    from daecore.memory.schema import MemoryRecord

    metadata: dict[str, object] = {}
    if flagged:
        metadata['scanner_flagged'] = True
        if matched_patterns is not None:
            metadata['scanner_matched_patterns'] = matched_patterns
    record = MemoryRecord(
        id=memory_id,
        content=f'Content for {memory_id}.',
        tier=MemoryTier.SHORT,
        state=MemoryState.ACTIVE,
        source='test',
        epistemic_class='agent_authored',
        metadata=metadata,
    )
    with store._locked():
        existing = store._backend._read_records()
        existing[record.id] = record
        store._backend._write_records(existing)
    return record


def test_cmd_memory_clear_flag_clears_flag_and_appends_restamped_event(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.cli import exit_codes
    from daecore.cli import memory_commands as memory
    from daecore.memory.policy import is_scanner_flagged
    from daecore.memory.schema import MemoryEventType

    store = _clear_flag_store(tmp_path)
    _seed_clear_flag_record(
        store, memory_id='mem_clear_1', matched_patterns=['injection marker'],
    )
    monkeypatch.setattr(memory, '_memory_store', lambda _args: store)

    code = memory.cmd_memory_clear_flag(
        types.SimpleNamespace(memory_id='mem_clear_1', json=False)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert 'cleared scanner flag on mem_clear_1' in captured.out
    assert 'daecore refresh' in captured.out
    assert captured.err == ''

    record = store.get('mem_clear_1')
    assert is_scanner_flagged(record) is False
    assert 'scanner_matched_patterns' not in record.metadata

    restamped = [
        event for event in store.list_events()
        if event.record_id == 'mem_clear_1'
        and event.event_type == MemoryEventType.RESTAMPED
    ]
    assert len(restamped) == 1
    assert restamped[0].reason == 'operator cleared scanner flag'


def test_cmd_memory_clear_flag_json_success_envelope(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    from daecore.cli import exit_codes
    from daecore.cli import memory_commands as memory

    store = _clear_flag_store(tmp_path)
    _seed_clear_flag_record(store, memory_id='mem_clear_json')
    monkeypatch.setattr(memory, '_memory_store', lambda _args: store)

    code = memory.cmd_memory_clear_flag(
        types.SimpleNamespace(memory_id='mem_clear_json', json=True)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert captured.err == ''
    payload = json.loads(captured.out)
    assert payload == {
        'memory_id': 'mem_clear_json',
        'cleared': True,
        'ok': True,
        'schema_version': 1,
    }


@pytest.mark.parametrize('as_json', [False, True])
@pytest.mark.parametrize('scenario', ['missing', 'unflagged'])
def test_cmd_memory_clear_flag_missing_or_unflagged_id_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    as_json: bool,
) -> None:
    import json

    from daecore.cli import exit_codes
    from daecore.cli import memory_commands as memory
    from daecore.memory.schema import MemoryEventType

    store = _clear_flag_store(tmp_path)
    target_id = 'mem_missing_target' if scenario == 'missing' else 'mem_unflagged_target'
    if scenario == 'unflagged':
        _seed_clear_flag_record(store, memory_id=target_id, flagged=False)
    monkeypatch.setattr(memory, '_memory_store', lambda _args: store)

    code = memory.cmd_memory_clear_flag(
        types.SimpleNamespace(memory_id=target_id, json=as_json)
    )

    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    if as_json:
        assert captured.err == ''
        payload = json.loads(captured.out)
        assert payload['ok'] is False
        assert 'not found or not flagged' in payload['error']
        assert payload['memory_id'] == target_id
    else:
        assert captured.out == ''
        assert 'memory record not found or not flagged' in captured.err
        assert target_id in captured.err
        assert 'fix: daecore memory map --flagged' in captured.err

    # Neither scenario mutates the store.
    assert not [
        event for event in store.list_events()
        if event.event_type == MemoryEventType.RESTAMPED
    ]


def test_cmd_memory_clear_flag_restores_direct_read_visibility(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    import daecore.server as server
    from daecore.cli import exit_codes
    from daecore.cli import memory_commands as memory
    from daecore.memory import MemoryStore
    from daecore.server.search import _recent_memory_items

    # The memory store is installation-global, not config/project-routed. Pin
    # both CLI and read surfaces to the same isolated authority explicitly so
    # this test exercises clear-flag visibility rather than server singleton
    # lifecycle.
    config = types.SimpleNamespace(repo_root=tmp_path, memory_root=tmp_path / 'memory')
    store = MemoryStore(config)
    _seed_clear_flag_record(store, memory_id='mem_visibility')
    monkeypatch.setattr(memory, '_memory_store', lambda _args: store)
    monkeypatch.setattr(server, '_get_memory_store', lambda: store)

    before_ids = {item['memory_id'] for item in _recent_memory_items(20)}
    assert 'mem_visibility' not in before_ids

    code = memory.cmd_memory_clear_flag(
        types.SimpleNamespace(memory_id='mem_visibility', json=True)
    )
    assert code == exit_codes.OK

    after_ids = {item['memory_id'] for item in _recent_memory_items(20)}
    assert 'mem_visibility' in after_ids
