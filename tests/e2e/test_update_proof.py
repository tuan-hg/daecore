"""A real proof process under a real fence, driven as the updater drives it.

The proof reads a seeded memory from a published encrypted index over the actual frozen recall
route, with deterministic CPU inference in the proof child. The installation verifier runs the
release models.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

from daecore.relay_support.processes import process_start_token
from daecore.subprocesses import no_window_kwargs
from tests.e2e._drill_harness import assert_crashed, drill_env, result, run_driver
from tests.e2e._proof_input import DECISION

pytestmark = pytest.mark.e2e

_JOURNAL_ID = 'proof-drill'

_DRIVER = r'''
import json, sys
from pathlib import Path

from daecore.config import load_daemon_config
from daecore.daemon import fence
from daecore.daemon.update import proof as update_proof
from daecore.evidence_identity import DISPLAY_BODY_LENGTH, abbreviate
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from tests.e2e._proof_input import seed

home = Path(sys.argv[1])
home.mkdir(parents=True)
(home / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
config = load_daemon_config()
record_id = abbreviate(seed(config), minimum=DISPLAY_BODY_LENGTH)
if sys.argv[2:] == ['behind-uninstall']:
    # The block a keep-memory uninstall leaves; an update must still prove the release that lifts it.
    from daecore.daemon.uninstall_transaction import (
        begin_uninstall_transaction,
        commit_uninstall_transaction,
        complete_uninstall_transaction,
    )
    from daecore.setup.uninstall_intent import build_uninstall_intent
    from daecore.setup.uninstall_bundle_proof import prove_bundle_adoptable

    root = home.resolve()
    bundle = prove_bundle_adoptable(root, config=config)
    assert bundle.record_count == 1
    record = begin_uninstall_transaction(build_uninstall_intent(
        items=[], purge=False, system_home=root, home_id=bundle.home_id, manifest_version='test',
        manifest_created_at='2026-09-13T00:00:00+00:00', record_count=bundle.record_count,
        bundle_proof=bundle.as_dict()))
    commit_uninstall_transaction(record)
    complete_uninstall_transaction(record.transaction_id, disposition='uninstalled')
directory = home / 'recovery' / 'updates' / 'proof-drill'
directory.mkdir(parents=True)


class Journal:
    id = 'proof-drill'
    directory = directory
    state = {}

    def record(self, **changes):
        self.state.update(changes)
        (directory / 'state.json').write_text(json.dumps(self.state), encoding='utf-8')


seen = {}
ask = update_proof.ask
launch = update_proof.runtime_popen


def launch_with_models(command, **kwargs):
    # The child runs isolated (-I), so install the test model factories ahead of the original entry.
    script = command.index('-c') + 1
    command[script] = (
        'import sys; from pathlib import Path; sys.path[:0] = [sys.argv[1], str(Path(sys.argv[1]).parent)]; '
        'from tests.e2e._proof_input import use_offline_models; use_offline_models()\n' + command[script]
    )
    return launch(command, **kwargs)


def observe_recall(url, credential, tool, arguments, *, timeout):
    seen['credential_is_private_to_the_update'] = credential.parent == directory
    seen['no_published_pidfile'] = not (home / 'daemon.pid').exists()
    assert tool == 'recall'
    served = ask(url, credential, tool, arguments, timeout=timeout)
    seen['served'] = isinstance(served.get('result'), dict) and not served['result'].get('isError')
    if seen['served']:
        packet = json.loads(served['result']['content'][0]['text'])
        seen['returned'] = packet['returned']
        seen['evidence'] = [item['content'] for item in packet.get('items', ()) if item['id'] == record_id]
    refused = ask(url, credential, 'remember', {'content': 'not during an update'}, timeout=timeout)
    seen['write_refused'] = 'updating' in refused.get('error', {}).get('message', '')
    if sys.argv[2:] == ['mutate-index']:
        # Simulate a defect in the updater itself, outside the blocked tool.
        from contextlib import closing
        from daecore.storage.index import connections, metadata
        from daecore.storage.index.pointer import capture_generation_snapshot

        path = capture_generation_snapshot(config.index_path).path
        with closing(connections.open_db(path)) as writer:
            metadata.set_meta(writer, 'proof_sample', 'changed')
            writer.commit()
    return served


update_proof.ask = observe_recall
update_proof.runtime_popen = launch_with_models
with operation_scope('daecore.internal.runtime.update', initiator=Initiator.INTERNAL) as operation:
    owner = fence.enter_offline_maintenance(config, operation_context=operation,
        operation_journal_kind='runtime-update-v1', operation_journal_id='proof-drill')
    try:
        owner.mark_cutover()
        from daecore import sqlite_identity

        from daecore.daemon.maintenance.identity import HeldReads
        from daecore.daemon.maintenance.verification import verify_reopen_state

        digest, digests = sqlite_identity.semantic_database_digest, sqlite_identity.semantic_database_digests
        scans, store_scans, held = [], [], HeldReads()
        def counted_store(conn, views):
            if len(views) == 3:
                store_scans.append(1)
            return digests(conn, views)
        def reopened(reads):
            """The identity reopening selects, as the updater asks for it right after the proof."""
            return verify_reopen_state(config, select_captured=True, operation_verification_sha256='a' * 64,
                                       entry_identity=owner.manifest.frozen_identity,
                                       held_reads=reads).selected_identity_sha256
        def counted(conn, **kwargs):
            if 'shared_payloads' in kwargs.get('exclude_tables', ()):
                scans.append(1)
            return digest(conn, **kwargs)
        sqlite_identity.semantic_database_digest = counted
        sqlite_identity.semantic_database_digests = counted_store
        try:
            update_proof.prove(config, Journal(), held)
            if sys.argv[2:] == ['mutate-store-later']:
                from daecore.daemon.maintenance.identity import capture_held_identity
                from daecore.memory.store import MemoryStore
                from daecore.storage.database import open_encrypted_db
                from contextlib import closing

                with closing(MemoryStore(config, create=False, recovery_ro=True)) as store:
                    path, key = store.database.store_path, store.database._key
                with closing(open_encrypted_db(path, key)) as editor:
                    editor.execute("UPDATE daecore_meta SET value='7' WHERE key='project_link_revision'")
                    editor.commit()
            selected = reopened(held)
            seen['index_scans'], seen['store_scans'] = len(scans), len(store_scans)
            seen['reopening_matches_a_full_read'] = selected == reopened(None)
        except update_proof.ProofFailed as exc:
            seen['failed'] = str(exc)
            seen['index_scans'], seen['store_scans'] = len(scans), len(store_scans)
        finally:
            sqlite_identity.semantic_database_digest = digest
            sqlite_identity.semantic_database_digests = digests
        events = map(json.loads, (home / 'daemon_events.jsonl').read_text(encoding='utf-8').splitlines())
        steps = [row['step'] for row in events
                 if row['kind'] == 'update.step_duration' and row['update_id'] == 'proof-drill']
        from daecore.daemon.uninstall_barrier import inspect_uninstall_transaction

        print('RESULT ' + json.dumps({**seen, 'state': Journal.state, 'steps': steps,
                                      'left_behind': sorted(p.name for p in directory.iterdir()),
                                      'startup': inspect_uninstall_transaction().status.value}))
    finally:
        owner.defer_to_recovery()
'''


@pytest.mark.parametrize('before', ['installed', 'behind-uninstall'])
def test_a_real_process_serves_under_the_fence_and_leaves_nothing(tmp_path, before):
    """Behind a keep-memory uninstall the proof still serves, so an update can deliver the setup that lifts
    the block, and the update leaves the block for that setup."""
    evidence = result(run_driver(_DRIVER, tmp_path / 'home', before, timeout=120, starts_service=True))
    assert evidence.pop('startup') == {'installed': 'none', 'behind-uninstall': 'uninstalled'}[before]
    assert evidence == {
        'credential_is_private_to_the_update': True,
        'no_published_pidfile': True,
        'served': True,
        'returned': 1,
        'evidence': [DECISION],
        'write_refused': True,
        # The search and reopening use the one read taken before the search.
        'index_scans': 1,
        'store_scans': 1,
        'reopening_matches_a_full_read': True,
        'state': {'proof_process': None, 'proof': {'searched': True}},
        'steps': ['proof_identity_before', 'proof_serving', 'proof_recall', 'proof_identity_after'],
        'left_behind': ['state.json'],
    }


def test_a_real_search_cannot_pass_after_an_index_change(tmp_path):
    evidence = result(run_driver(_DRIVER, tmp_path / 'home', 'mutate-index', timeout=120, starts_service=True))
    assert evidence['served'] and evidence['write_refused']
    assert evidence['failed'] == 'the real search changed stored data'
    assert (evidence['index_scans'], evidence['store_scans']) == (2, 1)
    assert 'proof' not in evidence['state']


def test_reopening_reads_a_store_again_that_changed_after_the_search(tmp_path):
    evidence = result(run_driver(_DRIVER, tmp_path / 'home', 'mutate-store-later', timeout=120, starts_service=True))
    assert evidence['state']['proof'] == {'searched': True}
    assert (evidence['index_scans'], evidence['store_scans']) == (1, 2)
    assert evidence['reopening_matches_a_full_read']


def test_a_process_that_will_not_serve_fails_the_proof(tmp_path):
    evidence = result(run_driver(_DRIVER, tmp_path / 'home', crash_at='update-proof-serving', timeout=120,
                                 starts_service=True))
    assert 'stopped before serving' in evidence['failed']
    assert 'proof' not in evidence['state']
    assert evidence['left_behind'] == ['state.json']


def _journaled_process(home):
    state = json.loads((home / 'recovery' / 'updates' / _JOURNAL_ID / 'state.json').read_text(encoding='utf-8'))
    return state['proof_process']


@pytest.mark.parametrize('boundary', ['update-proof-journaled', 'update-proof-recalling'])
def test_a_killed_updater_takes_the_process_with_it(tmp_path, boundary):
    home = tmp_path / 'home'
    assert_crashed(run_driver(_DRIVER, home, crash_at=boundary, timeout=120, starts_service=True), boundary)
    process = _journaled_process(home)
    assert process['start'] is not None
    deadline = time.monotonic() + 15
    while process_start_token(process['pid']) == process['start']:
        assert time.monotonic() < deadline, 'the proof process outlived its updater'
        time.sleep(.05)


_ENTRY = 'import sys; from daecore.server import proof_process; sys.exit(proof_process.main(sys.argv[1]))'


def test_a_closed_pipe_before_the_go_line_opens_nothing(tmp_path):
    directory = tmp_path / 'update'
    directory.mkdir()
    done = subprocess.run([sys.executable, '-c', _ENTRY, str(directory)], input=b'', capture_output=True, timeout=60,
                          env=drill_env(tmp_path / 'home'), **no_window_kwargs())
    assert done.returncode == 1, done.stderr
    assert done.stdout == b''
    assert list(directory.iterdir()) == []
    assert not (tmp_path / 'home').exists()


def test_the_process_serves_only_inside_its_own_update(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    (home / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
    directory = tmp_path / 'update'
    directory.mkdir()
    process = subprocess.Popen([sys.executable, '-c', _ENTRY, str(directory)], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, env=drill_env(home), **no_window_kwargs())
    try:
        # The pipe stays open: closing it is the signal to exit, not to answer.
        process.stdin.write(b'go\n')
        process.stdin.flush()
        assert 'its own update' in json.loads(process.stdout.readline())['failed']
        assert process.wait(timeout=30) == 1
    finally:
        process.kill()
        process.stdin.close()
        process.stdout.close()
        process.wait()
