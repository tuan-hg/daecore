"""Behavioral contract for the public remember command."""

from __future__ import annotations

import io
import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore import exit_codes, term
from daecore.cli.commands.memory import remember as command
from daecore.config import ResourcesConfig
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.contracts import MAX_MEMORY_CONTENT_BYTES
from daecore.memory.records.remember import (
    RememberDisposition,
    RememberWriteResult,
)
from daecore.memory.store import MemoryStore
from tests._helpers.memory_revisions import ABSENT_REVISION
from tests._helpers.memory_store import store_config
from tests._helpers.records import make_record


@pytest.fixture
def cli_config(tmp_path, monkeypatch, canonical_store_authority):
    config = store_config(tmp_path)
    config.resources = ResourcesConfig()
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    monkeypatch.setattr('daecore.workspace.registry.current_process_scope',
                        lambda: SimpleNamespace(resolved=False, workspace_id=None))
    return config


def _render_human(result):
    import sys

    with term.lifecycle('Saving a memory', stream=sys.stdout) as flow:
        command._render_success(result, json_mode=False, flow=flow)


class _TtyWithoutInput:
    def isatty(self):
        return True

    def read(self, _size):
        raise AssertionError('interactive stdin must not be read')


def test_no_text_on_an_interactive_terminal_fails_without_reading() -> None:
    with pytest.raises(ValueError, match='interactive input is not read'):
        command._remember_content(None, stream=_TtyWithoutInput())


def test_argument_and_redirected_stdin_share_exact_validation() -> None:
    content = '  Keep the exact accepted body.\r\n'
    assert command._remember_content(content) == content
    assert command._remember_content(None, stream=io.StringIO(content)) == content

    for stream_value in ('', ' \t\r\n'):
        with pytest.raises(ValueError, match='non-whitespace'):
            command._remember_content(None, stream=io.StringIO(stream_value))
    with pytest.raises(ValueError, match='non-whitespace'):
        command._remember_content('   ')


def test_redirected_input_is_bounded_before_validation() -> None:
    class BoundedStream:
        def __init__(self):
            self.requested = None

        def isatty(self):
            return False

        def read(self, size):
            self.requested = size
            return 'x' * size

    stream = BoundedStream()
    with pytest.raises(ValueError, match='memory content limit'):
        command._remember_content(None, stream=stream)
    assert stream.requested == MAX_MEMORY_CONTENT_BYTES + 1


def test_oversized_content_is_rejected_without_tokenizing_the_body() -> None:
    from daecore.memory.records.schema import validate_memory_content

    class SplitTrap(str):
        def split(self, *_args, **_kwargs):
            raise AssertionError('oversized validation tokenized the body')

    with pytest.raises(ValueError, match='memory content limit'):
        validate_memory_content(SplitTrap('a ' * (MAX_MEMORY_CONTENT_BYTES + 1)))


def test_redirected_input_decodes_utf8_independently_of_platform_locale() -> None:
    content = 'Keep the Unicode ellipsis … exactly.'

    class RedirectedBytes:
        encoding = 'cp1252'
        buffer = io.BytesIO(content.encode('utf-8'))

        def isatty(self):
            return False

        def read(self, _size):
            raise AssertionError('the locale text decoder must not be used')

    assert command._remember_content(None, stream=RedirectedBytes()) == content
    assert command._remember_content(content) == content


def test_redirected_input_refuses_invalid_utf8_before_store_construction() -> None:
    class RedirectedBytes:
        buffer = io.BytesIO(b'valid prefix\xffinvalid')

        def isatty(self):
            return False

    with pytest.raises(ValueError, match='valid UTF-8'):
        command._remember_content(None, stream=RedirectedBytes())


def test_oversized_utf8_stream_reports_size_before_a_cut_codepoint() -> None:
    class RedirectedBytes:
        buffer = io.BytesIO(
            b'a' * (MAX_MEMORY_CONTENT_BYTES - 1) + b'\xe2\x82\xac'
        )

        def isatty(self):
            return False

    with pytest.raises(ValueError, match='memory content limit'):
        command._remember_content(None, stream=RedirectedBytes())


@pytest.mark.parametrize(
    ('disposition', 'human_label'),
    [
        (RememberDisposition.CREATED, 'New memory saved'),
        (RememberDisposition.REAFFIRMED, 'Existing memory reaffirmed'),
    ],
)
def test_human_and_json_render_the_same_typed_disposition_and_full_reference(
    disposition, human_label, capsys,
) -> None:
    record = make_record('typed remember rendering', origin_subtype='cli')
    result = RememberWriteResult(record, disposition, memory_revision=ABSENT_REVISION)

    _render_human(result)
    human = capsys.readouterr().out
    command._render_success(result, json_mode=True)
    payload = json.loads(capsys.readouterr().out)

    assert human_label in human
    assert record.id in human
    # People read the workspace's name; its id and the save's origin stay in --json.
    assert 'Workspace — none' in human or 'Workspace -- none' in human
    assert 'source' not in human
    assert payload['memory_id'] == record.id
    assert payload['disposition'] == disposition.value
    assert payload['workspace_id'] is None
    assert payload['origin_subtype'] == 'cli'
    assert 'classification' not in payload and 'Classification' not in human
    assert 'schema_version' not in payload
    assert payload['ok'] is True
    assert 'adoption_event_id' not in payload


def test_command_attributes_a_linked_worktree_to_the_registered_checkout(
    tmp_path, monkeypatch, capsys, canonical_store_authority,
):
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.git import linked_checkout
    from tests._helpers.workspace_registry import register_workspace

    config = store_config(tmp_path)
    config.resources = ResourcesConfig()
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    main = tmp_path / 'main'
    side = linked_checkout(main, tmp_path / 'side')
    register_workspace(WorkspaceEntry('ws-test', 'test', str(main.resolve())))
    monkeypatch.chdir(side / 'docs')
    code = command.cmd_remember(SimpleNamespace(content='CLI worktree save.', json=True))
    payload = json.loads(capsys.readouterr().out)
    assert code == exit_codes.OK, payload
    with closing(MemoryStore(config)) as store:
        assert store.get(payload['memory_id']).workspace_id == 'ws-test'


def test_command_stamps_cli_provenance_and_returns_the_typed_result(
    cli_config, capsys,
) -> None:
    code = command.cmd_remember(SimpleNamespace(content='trusted body', json=True))
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.OK
    assert payload['disposition'] == 'created'
    with closing(MemoryStore(cli_config)) as store:
        record = store.get(payload['memory_id'])
        assert record.content == 'trusted body'
        assert record.origin_subtype == 'cli'
        assert record.workspace_id is None


@pytest.mark.parametrize(
    'content',
    [
        pytest.param('', id='empty'),
        pytest.param(' ', id='whitespace'),
        pytest.param('word ' * 1100, id='over-window'),
    ],
)
def test_invalid_content_refuses_before_store_construction(
    content, monkeypatch, capsys,
) -> None:
    class Store:
        def __init__(self, _config):
            raise AssertionError('invalid input reached mutation setup')

    monkeypatch.setattr('daecore.memory.store.MemoryStore', Store)

    code = command.cmd_remember(SimpleNamespace(content=content, json=True))
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.FAILED
    assert payload['ok'] is False
    assert payload['code'] == 'remember.invalid_content'


@pytest.mark.real_memory_text_window
def test_new_text_waits_for_prepared_models_and_names_the_fix(monkeypatch, capsys) -> None:
    class Store:
        def __init__(self, _config):
            raise AssertionError('unmeasured text reached mutation setup')

    monkeypatch.setattr('daecore.memory.store.MemoryStore', Store)

    code = command.cmd_remember(SimpleNamespace(content='The proxy listens on port 8080.', json=True))
    payload = json.loads(capsys.readouterr().out)

    assert (code, payload['ok'], payload['code']) == (exit_codes.FAILED, False, 'remember.invalid_content')
    assert 'not prepared' in payload['error']
    assert '`daecore setup`' in payload['error'] and '`daecore update --models`' in payload['error']


def test_store_open_failure_is_one_contracted_json_error(monkeypatch, capsys) -> None:
    class Store:
        def __init__(self, _config):
            raise RuntimeError('encrypted store is unavailable')

    monkeypatch.setattr('daecore.memory.store.MemoryStore', Store)
    monkeypatch.setattr('daecore.config.load_config', lambda: SimpleNamespace(resources=ResourcesConfig()))
    monkeypatch.setattr(
        'daecore.workspace.registry.current_process_scope',
        lambda: SimpleNamespace(resolved=False, workspace_id=None),
    )

    code = command.cmd_remember(SimpleNamespace(content='valid body', json=True))
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert code == exit_codes.FAILED
    assert payload['ok'] is False
    assert payload['code'] == 'remember.failed'
    assert 'encrypted store is unavailable' in payload['error']
    assert 'Traceback' not in captured.out + captured.err


@pytest.mark.parametrize('json_mode', [False, True])
@pytest.mark.parametrize('failure', ['busy', 'fault'])
def test_an_unacquired_store_is_a_typed_failure(
    json_mode, failure, monkeypatch, capsys, cli_config,
) -> None:
    import errno

    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.canonical.errors import MemoryStoreLockError

    class Store(MemoryStore):
        def remember(self, _content, **_kwargs):
            if failure == 'fault':
                raise MemoryStoreLockError(errno.EIO, 'the store lease failed')
            raise StoreAccessBusyError('replacement owns the store lease')

    monkeypatch.setattr('daecore.memory.store.MemoryStore', Store)
    monkeypatch.setattr(
        'daecore.workspace.registry.current_process_scope',
        lambda: SimpleNamespace(resolved=False, workspace_id=None),
    )

    code = command.cmd_remember(
        SimpleNamespace(content='valid body', json=json_mode)
    )
    captured = capsys.readouterr()

    assert code == exit_codes.FAILED
    assert 'Traceback' not in captured.out + captured.err
    if json_mode:
        assert json.loads(captured.out)['code'] == f'remember.store_{"lock_failed" if failure == "fault" else "busy"}'
    else:
        assert ('Memory store lock failed' if failure == 'fault' else 'Memory store busy') in captured.out
    # A lock fault never reads as an unknown write outcome.
    assert ('nothing was saved' in captured.out) is (failure == 'fault')


def test_a_failure_quoting_a_busy_store_shows_the_quote_in_local_time(monkeypatch) -> None:
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore._exclusive_lock import LockHolder
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.cli.common import shown_error
    from daecore.local_zone import tzinfo_zone
    from daecore.memory.canonical.access_lock import StoreAccessBusyError

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    monkeypatch.setattr(time_utils, 'utc_now', lambda: datetime(2026, 11, 1, tzinfo=UTC))
    busy = StoreAccessBusyError.held(
        'waited 1 s for the store lease', LockHolder(4242, datetime(2026, 10, 22, 2, 52, tzinfo=UTC), 'memory import'))
    with pytest.raises(CheckpointError) as raised:
        try:
            raise busy
        except StoreAccessBusyError as exc:
            raise CheckpointError(f'checkpoint source capture failed: {exc}') from exc
    assert str(raised.value).endswith('since 2026-10-22T02:52:00Z')
    assert shown_error(raised.value) == (
        'checkpoint source capture failed: waited 1 s for the store lease; its last recorded holder is '
        'memory import in process 4242 since 21 Oct 21:52')


@pytest.mark.parametrize('failure', ['busy', 'clock'])
def test_a_refusal_names_its_times_in_local_time(failure, monkeypatch, capsys, cli_config) -> None:
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore._exclusive_lock import LockHolder
    from daecore.local_zone import tzinfo_zone
    from daecore.memory.canonical.access_lock import StoreAccessBusyError
    from daecore.memory.canonical.errors import MemoryWriteTimeError

    at = datetime(2026, 10, 22, 2, 52, tzinfo=UTC)

    class Store(MemoryStore):
        def remember(self, _content, **_kwargs):
            if failure == 'busy':
                raise StoreAccessBusyError.held('waited 1 s for the store lease', LockHolder(4242, at, 'memory import'))
            raise MemoryWriteTimeError.precedes('mem_x', at, at + timedelta(minutes=8))

    monkeypatch.setattr('daecore.memory.store.MemoryStore', Store)
    monkeypatch.setattr(
        'daecore.workspace.registry.current_process_scope',
        lambda: SimpleNamespace(resolved=False, workspace_id=None),
    )
    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)

    assert command.cmd_remember(SimpleNamespace(content='valid body', json=True)) == exit_codes.FAILED
    error = json.loads(capsys.readouterr().out)['error']
    assert error.startswith(
        'waited 1 s for the store lease; its last recorded holder is memory import in process 4242 since '
        '2026-10-21T21:52:00-05:00' if failure == 'busy' else
        'the clock time 2026-10-21T21:52:00-05:00 precedes retained state at 2026-10-21T22:00:00-05:00')


def test_post_commit_close_failure_remains_a_typed_success(monkeypatch, capsys, cli_config) -> None:
    class Store(MemoryStore):
        def close(self):
            super().close()
            raise ValueError('synthetic close failure')

    monkeypatch.setattr('daecore.memory.store.MemoryStore', Store)
    monkeypatch.setattr(
        'daecore.workspace.registry.current_process_scope',
        lambda: SimpleNamespace(resolved=False, workspace_id=None),
    )

    code = command.cmd_remember(
        SimpleNamespace(content='committed before close failure', json=True)
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == exit_codes.OK
    assert payload['ok'] is True
    assert payload['disposition'] == 'created'
    assert payload['warnings'] == ['store_close_failed_after_commit']


@pytest.mark.usefixtures('canonical_store_authority')
def test_cli_refuses_retired_wording_and_keeps_reviewed_state_in_json(tmp_path, monkeypatch, capsys):
    from contextlib import closing

    from daecore.cli.parser.builder import build_parser
    from daecore.memory.correction import supersede_record
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_revisions import reviewed_revisions
    from tests._helpers.memory_store import store_config

    config = store_config(tmp_path)
    config.resources = ResourcesConfig()
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    monkeypatch.setattr('daecore.workspace.registry.current_process_scope',
                        lambda: SimpleNamespace(resolved=False, workspace_id=None))
    with closing(MemoryStore(config)) as store:
        original = store.remember('Retain logs for seven days.').record
        supersede_record(store, original.id, CorrectionRequest(
            reason='This rule no longer applies.',
            expected_revisions=reviewed_revisions(store, original.id),
        ))
    parser = build_parser()
    assert command.cmd_remember(parser.parse_args(['remember', original.content, '--json'])) == exit_codes.FAILED
    refused = json.loads(capsys.readouterr().out)
    assert refused['code'] == 'memory_retired'
    token = refused['retirement']['retirement_revision']
    assert token.startswith('rrv1_')
    assert 'Ask your agent to inspect' in refused['error']
    from daecore.cli.commands.retrieval.inspection import render_inspection_markdown
    from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence

    with closing(MemoryStore(config)) as store:
        inspection = inspect_evidence(original.id, store=store, options=InspectionOptions(classifier_installed=False))
        assert inspection['retirement']['retirement_revision'] == token
        text = render_inspection_markdown(inspection)
        assert token not in text and 'This rule no longer applies.' in text
    assert command.cmd_remember(parser.parse_args(['remember', original.content])) == exit_codes.FAILED
    output = capsys.readouterr()
    assert 'Ask your agent to inspect' in output.out + output.err
    assert token not in output.out + output.err
    with closing(MemoryStore(config)) as store:
        record = store.get(original.id)
        assert not record.is_current and record.incarnation_id == original.incarnation_id
        assert record.created_at == original.created_at


@pytest.mark.parametrize('flags', [
    ['--readopt', 'rrv1_' + '0' * 64], ['--correction-reason', 'The rule applies again.'],
])
def test_cli_does_not_offer_readoption_flags(capsys, flags):
    from daecore.cli.parser.builder import build_parser

    with pytest.raises(SystemExit) as refused:
        build_parser().parse_args(['remember', 'Retained wording.', '--json', *flags])
    assert refused.value.code == 2
    assert f'unrecognized argument: {flags[0]}' in capsys.readouterr().err


def test_a_saved_memory_names_its_workspace_as_people_know_it(monkeypatch, capsys) -> None:
    from daecore.workspace import registry as workspace_registry
    from daecore.workspace.identity import mint_workspace_id

    workspace_id = mint_workspace_id()
    atlas = SimpleNamespace(workspace_id=workspace_id, display_name='atlas')
    monkeypatch.setattr(workspace_registry, 'load_registry_cached',
                        lambda: SimpleNamespace(workspaces=(atlas,), get={workspace_id: atlas}.get))
    record = make_record('named workspace', workspace_id=workspace_id, origin_subtype='cli')

    _render_human(RememberWriteResult(record, RememberDisposition.CREATED, memory_revision=ABSENT_REVISION))
    human = capsys.readouterr().out

    # People read the workspace's name; its id stays in --json.
    assert 'Workspace — atlas' in human and workspace_id not in human
