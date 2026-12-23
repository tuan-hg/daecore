"""An update that cannot pause Daecore names a repair, and following it lets the next update through."""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from daecore.config import load_config
from daecore.daemon import trust
from daecore.daemon.pidfile import running_record, write_pidfile
from daecore.daemon.tls import generate_identity
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import proof, transaction
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore.relay_support import processes
from daecore.storage.index import pointer
from tests._helpers.build_contract import install_controlled_embedder_assets
from tests._helpers.processes import kill_process_tree
from tests._helpers.workspace_registry import register_workspace
from tests.cli.test_refresh_damaged_index import _doctor
from tests.daemon._recovery_support import crashed_fence
from tests.daemon.test_pinned_tls import silent_listener
from tests.daemon.test_update_transaction import installation as _installation_fixture
from tests.indexing.test_global_build import _entry, _FakeEmbedder, _make_workspace, _sync_stanzas

installation = _installation_fixture


def _update(item) -> dict:
    """Run one whole update attempt over the installation and return its recorded result."""
    request = SimpleNamespace(**{name: item.payload[name] for name in (
        'candidate_version', 'predecessor_exe', 'requested_mode', 'requested_source', 'restart_daemon',
        'new_update_state',
    )})
    journal_id = update_journal.prepare_request(request, item.candidate, explicit_accelerator=False)
    payload, directory = update_journal.read_request(journal_id)
    transaction._execute(payload, directory)
    return json.loads((directory / 'result.json').read_text(encoding='utf-8'))


@pytest.fixture
def update(installation, monkeypatch):
    monkeypatch.setattr(proof, 'prove', lambda *_args: None)  # The candidate here is a fixture.
    transaction._execute(installation.payload, installation.directory)  # Closes the fixture's own request.
    return lambda: _update(installation)


@pytest.fixture
def indexed(installation, monkeypatch):
    """One indexed folder in the installation, with a model double."""
    from daecore.retrieval import embedders, rebuild
    from daecore.workspace.registry import load_registry

    folder = installation.home / 'folder'
    _make_workspace(folder, doc_name='note.md', body='# Note\n\nOne lesson worth finding.\n')
    register_workspace(_entry('ws-note', folder, 'note'))
    _sync_stanzas()
    monkeypatch.setattr(embedders, 'make_embedder', lambda **_kwargs: _FakeEmbedder())
    install_controlled_embedder_assets(installation.home, monkeypatch)
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        rebuild.build_global_index(load_config(), load_registry())
    return pointer.pointer_path(load_config().index_path)


def _daecore(monkeypatch, *line) -> int:
    from daecore.cli.entry import main

    monkeypatch.setattr(sys, 'argv', ['daecore', *line])
    try:
        return main() or 0
    except SystemExit as stop:
        return stop.code or 0


def test_an_unreadable_index_record_is_repaired_by_the_command_the_update_names(indexed, update, monkeypatch):
    indexed.write_text('{', encoding='utf-8')
    refused = update()
    assert refused['status'] == 'failed' and 'repair' not in refused
    assert refused['detail'] == (
        'Daecore could not be paused safely: the record that selects the search index cannot be read; '
        'run `daecore refresh --all`, then try again'
    )

    assert _daecore(monkeypatch, 'refresh', '--all') == 0

    assert update()['status'] == 'committed'


def test_an_index_record_of_another_format_sends_the_update_to_the_check_that_names_the_file(indexed, update):
    indexed.write_text('{"schema": 99}', encoding='utf-8')

    assert update()['detail'].endswith('run `daecore doctor`, which names the repair')
    assert _doctor() == 'retrieval_index_format_unknown'


def test_a_pending_recovery_never_names_the_refresh_that_it_refuses(indexed, monkeypatch, capsys):
    crashed_fence()
    indexed.write_text('{', encoding='utf-8')

    assert _daecore(monkeypatch, 'refresh', '--all') != 0

    said = capsys.readouterr()
    assert 'the record that selects the search index cannot be read' in said.out + said.err
    assert 'daecore refresh' not in said.out + said.err


def test_a_service_that_never_answers_is_named_and_ending_it_lets_the_update_through(
    installation, update, monkeypatch,
):
    monkeypatch.setattr(trust, 'IDENTITY_PROOF_TIMEOUT_SEC', 0.5)
    certificate, _key = generate_identity()
    service = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
    try:
        with silent_listener() as port:
            monkeypatch.setenv('DAECORE_DAEMON_PORT', str(port))
            write_pidfile(installation.home / 'daemon.pid', running_record(
                pid=service.pid, host='127.0.0.1', port=port, started_at=1, version='test',
                runtime_fingerprint='test', python_executable='test', config='test', attach_token='secret',
                tls_certificate=certificate, process_start_token=processes.process_start_token(service.pid),
            ))
            refused = update()
            assert service.poll() is None
    finally:
        kill_process_tree(service)
    assert refused['status'] == 'failed' and 'repair' not in refused
    assert refused['detail'] == (
        f'Daecore could not be paused safely: it is running as process {service.pid} but did not answer; '
        'try again, and if this repeats, end that process first'
    )
    assert update()['status'] == 'committed'


def test_another_program_on_the_port_is_never_called_daecore(update, monkeypatch):
    monkeypatch.setattr(trust, 'IDENTITY_PROOF_TIMEOUT_SEC', 0.5)
    with silent_listener() as port:
        monkeypatch.setenv('DAECORE_DAEMON_PORT', str(port))
        refused = update()
    assert refused['detail'] == (
        f'Daecore could not be paused safely: 127.0.0.1:{port} answers, but not as a proven Daecore; '
        'stop the program that uses it, then try again'
    )
    assert 'repair' not in refused
    assert update()['status'] == 'committed'
