"""CLI wiring tests for delegated setup and memory subcommands."""
from __future__ import annotations

import importlib
import sys
import types

import pytest

from daecore import cli  # noqa: E402
from daecore.cli.handlers import (
    LazyHandler,  # noqa: E402
    _build_command_handlers,
)
from daecore.cli.parser.builder import build_parser  # noqa: E402
from daecore.memory.correction_request import CorrectionRequest
from tests._helpers.evidence_ids import corr_ref, mem_ref
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_store import store_config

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
    ['memory', 'revert', corr_ref('123'), '--reason', 'oops'],
    ['search', 'needle', '--limit', '3'],
    ['search', 'needle', '-n', '3'],
])
def test_removed_creation_and_memory_surfaces_are_rejected(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_visible_revert_correction_command_restores_the_exact_target(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore import exit_codes
    from daecore.cli.commands.memory import verbs
    from daecore.memory.correction import supersede_record
    from daecore.memory.store import MemoryStore

    store = MemoryStore(store_config(tmp_path))
    try:
        target = store.remember('the retained correction target').record
        correction = supersede_record(
            store,
            target.id,
            CorrectionRequest(
                reason='retire an incorrect statement',
                expected_revisions=reviewed_revisions(store, target.id),
            ),
        )
        monkeypatch.setattr(verbs, '_memory_store', lambda: store)

        code = verbs.cmd_correction_revert(types.SimpleNamespace(
            correction_id=correction['correction_id'],
        ))

        assert code == exit_codes.OK
        assert store.get(target.id).is_current
        out = capsys.readouterr().out
        from daecore.evidence_identity import abbreviate
        from tests.term.shape import closing_verdicts

        # The verdict names the restored memory by the id screens show.
        assert closing_verdicts(out) == [f'Correction reverted — {abbreviate(target.id)} restored']
    finally:
        store.close()


def test_revert_accepts_the_short_correction_id_replies_show(tmp_path, monkeypatch) -> None:
    from daecore import exit_codes
    from daecore.cli.commands.memory import verbs
    from daecore.memory.correction import supersede_record
    from daecore.memory.store import MemoryStore

    store = MemoryStore(store_config(tmp_path))
    try:
        target = store.remember('the retained correction target').record
        correction = supersede_record(store, target.id, CorrectionRequest(
            reason='retire an incorrect statement',
            expected_revisions=reviewed_revisions(store, target.id),
        ))
        monkeypatch.setattr(verbs, '_memory_store', lambda: store)

        code = verbs.cmd_correction_revert(types.SimpleNamespace(correction_id=correction['correction_id'][:21]))

        assert code == exit_codes.OK
        assert store.get(target.id).is_current
    finally:
        store.close()


def test_revert_names_an_unknown_correction_plainly(tmp_path, monkeypatch, capsys) -> None:
    import json

    from daecore import exit_codes
    from daecore.cli.commands.memory import verbs
    from daecore.memory.store import MemoryStore

    store = MemoryStore(store_config(tmp_path))
    try:
        store.remember('an unrelated memory')
        monkeypatch.setattr(verbs, '_memory_store', lambda: store)

        code = verbs.cmd_correction_revert(types.SimpleNamespace(correction_id='corr_' + '0' * 16, json=True))

        payload = json.loads(capsys.readouterr().out)
        assert code == exit_codes.FAILED and payload['code'] == 'revert.refused'
        assert payload['error'] == f'No match for corr_{"0" * 16} among corrections. Check the ID.'
    finally:
        store.close()


@pytest.mark.parametrize('json_mode', [False, True])
@pytest.mark.parametrize('history', ['saved', 'retired', 'readopted'])
def test_revert_explains_which_correction_to_use(tmp_path, monkeypatch, capsys, json_mode, history):
    import json

    from daecore import exit_codes
    from daecore.cli.commands.memory import verbs
    from daecore.memory.correction import supersede_record
    from daecore.memory.correction_state import review_retirement
    from daecore.memory.records.remember import ReadoptionIntent
    from daecore.memory.store import MemoryStore

    store = MemoryStore(store_config(tmp_path))
    try:
        memory = store.remember('The deploy runs on Friday.').record
        if history != 'saved':
            correction = supersede_record(store, memory.id, CorrectionRequest(
                reason='the schedule changed', expected_revisions=reviewed_revisions(store, memory.id)))
        if history == 'readopted':
            review = review_retirement(store.database, memory.id)
            store.remember(memory.content, readopt=ReadoptionIntent(review.token, 'the Friday schedule resumed'))
        monkeypatch.setattr(verbs, '_memory_store', lambda: store)
        code = verbs.cmd_correction_revert(types.SimpleNamespace(correction_id=memory.id[:16], json=json_mode))
        assert code == exit_codes.FAILED
        out = capsys.readouterr().out
        detail = json.loads(out)['error'] if json_mode else ' '.join(out.split())
        assert f'{memory.id} is a saved memory ID.' in detail
        if history == 'readopted':
            assert (f'The latest change made {memory.id} current again. '
                    'Use `daecore memory correct` to change or retire it.') in detail
        elif history == 'retired':
            ref = correction['correction_id']
            assert f'Correction {ref} retired it. To undo it, run `daecore memory revert {ref}`.' in detail
        else:
            assert 'No correction in force was found for it.' in detail
            assert f'To see its history, run `daecore search --inspect {memory.id}`.' in detail
    finally:
        store.close()


@pytest.mark.parametrize('close_fails', [False, True])
def test_revert_json_prints_only_the_record_on_stdout(tmp_path, monkeypatch, capsys, close_fails) -> None:
    import json

    from daecore import exit_codes
    from daecore.cli.commands.memory import verbs
    from daecore.memory.correction import supersede_record
    from daecore.memory.store import MemoryStore

    store = MemoryStore(store_config(tmp_path))
    close = store.close
    try:
        target = store.remember('the retained correction target').record
        correction = supersede_record(store, target.id, CorrectionRequest(
            reason='retire an incorrect statement',
            expected_revisions=reviewed_revisions(store, target.id),
        ),
        )
        monkeypatch.setattr(verbs, '_memory_store', lambda: store)
        if close_fails:
            def fail_close():
                close()
                raise OSError('post-commit cleanup failure')
            monkeypatch.setattr(store, 'close', fail_close)

        code = verbs.cmd_correction_revert(types.SimpleNamespace(
            correction_id=correction['correction_id'], json=True,
        ))

        captured = capsys.readouterr()
        assert code == exit_codes.OK
        payload = json.loads(captured.out)
        assert 'schema_version' not in payload and (payload['ok'], payload['target_id']) == (True, target.id)
        assert payload.get('warnings', []) == (['store_close_failed_after_commit'] if close_fails else [])
        assert 'Search by meaning needs a refresh' in captured.err and 'fix: daecore refresh' in captured.err
    finally:
        close()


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
            ['daecore', 'memory', 'revert', corr_ref('123')],
            'cmd_correction_revert',
            {'cmd': 'memory', 'memory_cmd': 'revert', 'correction_id': corr_ref('123'), 'json': False},
        ),
        (
            ['daecore', 'memory', 'export', 'folder'],
            'cmd_export',
            {'cmd': 'memory', 'memory_cmd': 'export', 'folder': 'folder', 'json': False},
        ),
        (
            ['daecore', 'memory', 'import', 'file.dae'],
            'cmd_import',
            {'cmd': 'memory', 'memory_cmd': 'import', 'file': 'file.dae', 'json': False},
        ),
        (
            ['daecore', 'memory', 'backup', '--json', 'full-backup'],
            'cmd_backup',
            {'cmd': 'memory', 'memory_cmd': 'backup', 'path': 'full-backup', 'json': True},
        ),
        (
            [
                'daecore',
                'memory',
                'restore',
                'checkpoint',
                '--yes',
            ],
            'cmd_restore',
            {
                'cmd': 'memory',
                'memory_cmd': 'restore',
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
            ['daecore', 'forget', '-w', 'repo', '--yes'],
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

    from daecore.cli.dispatch import _ordered_leaf_argv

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


@pytest.mark.parametrize(('failure', 'title'), [
    ('busy', 'Memory store busy'), ('lease', 'Memory store busy'), ('lock', 'Memory store lock failed'),
    ('io', 'Memory store I/O failed'),
])
def test_revert_store_failures_name_the_exact_retry(monkeypatch, capsys, failure, title) -> None:
    """A busy or failing store is a plain failure that names the command to retry, or the repair."""
    import errno

    from daecore import exit_codes
    from daecore.cli.commands.memory.verbs import cmd_correction_revert
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.store import MemoryStoreLockError, MemoryStoreLockTimeout

    error = {
        'busy': MemoryStoreLockTimeout('another writer holds the store'),
        'lease': StoreAccessBusyError('a restore holds the store lease'),
        'lock': MemoryStoreLockError(errno.EIO, 'the memory store lock failed'),
        'io': OSError('disk failed'),
    }[failure]

    def _fail(*_args, **_kwargs):
        raise error

    monkeypatch.setattr('daecore.config.load_config', lambda: types.SimpleNamespace(resources=types.SimpleNamespace(gpu_reserve_mb=0)))
    monkeypatch.setattr('daecore.memory.store.MemoryStore', _fail)

    code = cmd_correction_revert(types.SimpleNamespace(correction_id=corr_ref('123'), reason=None))
    out = capsys.readouterr().out
    assert code == exit_codes.FAILED
    assert title in out
    assert ('daecore doctor' if failure == 'lock' else f'daecore memory revert {corr_ref("123")}') in out
    assert ('Revert may be incomplete' if failure == 'io' else 'Nothing reverted') in out
    assert 'Traceback' not in out


def test_a_failed_json_revert_prints_one_error_envelope(monkeypatch, capsys, tmp_path) -> None:
    import json

    from daecore import exit_codes
    from daecore.cli.commands.memory.verbs import cmd_correction_revert
    from daecore.memory.action_preflight import MemoryActionIntent, PreparedMemoryAction
    from daecore.memory.correction import CorrectionError
    from daecore.memory.store import MemoryStore

    def _refuse(*_args, **_kwargs):
        raise CorrectionError('correction has already been reverted')

    monkeypatch.setattr('daecore.cli.commands.memory.verbs._memory_store', lambda: MemoryStore(store_config(tmp_path)))
    monkeypatch.setattr('daecore.memory.action_preflight.prepare_memory_action', lambda *_args, **_kwargs:
                        PreparedMemoryAction(MemoryActionIntent.REVERT, correction_id=corr_ref('123')))
    monkeypatch.setattr('daecore.memory.correction.revert_correction', _refuse)

    code = cmd_correction_revert(types.SimpleNamespace(correction_id=corr_ref('123'), reason=None, json=True))
    captured = capsys.readouterr()
    assert code == exit_codes.FAILED
    assert json.loads(captured.out) == {'ok': False, 'code': 'revert.refused',
                                        'error': 'correction has already been reverted'}
    assert captured.err == ''
