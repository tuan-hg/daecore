"""Key-material behaviour owned by `daecore serve`.

Provider selection, minting refusals, home identity and domain-key
derivation belong to the interface and are proved in
``tests/security/key_material/``. What is proved here is what only serve
can show: the config-driven artifact probe over an encrypted index, and
the diagnostic plane serve keeps when no key opens the store.
"""
from __future__ import annotations

import sys
import tempfile
import types
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _config():
    """Build a minimal config namespace for mandatory encryption."""
    return types.SimpleNamespace()


def test_startup_reports_both_metadata_recoveries(monkeypatch, capsys):
    from daecore.cli.daemon_commands.serve import cmd_serve

    monkeypatch.setattr('daecore.workspace.config_transaction.recover_config_transaction',
                        lambda: types.SimpleNamespace(status='completed', detail='intake restored'))
    monkeypatch.setattr('daecore.workspace.reattach.recover_reattach',
                        lambda: types.SimpleNamespace(status='pending', detail='corpus catch-up needed'))
    monkeypatch.setattr('daecore.cli.daemon_commands._check_singleton', lambda *_args: 0)
    assert cmd_serve(types.SimpleNamespace(host='127.0.0.1', port=0, pidfile=None)) == 0
    output = capsys.readouterr().err
    assert 'configuration transaction recovery: completed' in output
    assert 'workspace reattachment recovery: pending' in output
    assert 'intake restored' in output and 'corpus catch-up needed' in output


class ServeKeyMaterialTests(unittest.TestCase):
    def setUp(self) -> None:
        # Every test uses its own tempdir so DAECORE_HOME is isolated
        # from the operator's live ~/.daecore.
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        home_patch = mock.patch('daecore.paths.home', return_value=self._tmp)
        home_patch.start()
        self.addCleanup(home_patch.stop)
        # This file pins the STRICT keystore posture (weak machine-derived
        # tier refused); the suite exports the opt-out globally, so drop it.
        import os

        strict_env = {
            k: v for k, v in os.environ.items()
            if k != 'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'
        }
        env_patch = mock.patch.dict(os.environ, strict_env, clear=True)
        env_patch.start()
        self.addCleanup(env_patch.stop)
    def _cleanup(self) -> None:
        import shutil
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_existing_encrypted_index_rejects_wrong_resolved_master_key(self) -> None:
        from daecore.security.key_material import (
            KeyMaterialUnavailableError,
            derive_index_key,
            validate_master,
        )
        from daecore.storage.encrypted import open_encrypted_db

        index_path = self._tmp / 'index.db'
        correct_master = bytes(reversed(range(32)))
        conn = open_encrypted_db(
            index_path,
            derive_index_key(correct_master),
            durability='full',
        )
        try:
            conn.execute('CREATE TABLE proof (value TEXT)')
            conn.execute("INSERT INTO proof VALUES ('ok')")
            conn.commit()
        finally:
            conn.close()

        config = types.SimpleNamespace(
            memory_root=self._tmp / 'memory',
            index_path=index_path,
        )
        with self.assertRaisesRegex(
            KeyMaterialUnavailableError,
            'rejected the resolved master key',
        ):
            validate_master(b'y' * 32, config)

        validate_master(correct_master, config)

    def test_serve_keeps_diagnostic_plane_for_store_with_missing_key(
        self,
    ) -> None:
        from daecore.cli import daemon_commands
        from daecore.security import lock_state
        from daecore.security.key_material import KeyMaterialUnavailableError

        store = self._tmp / 'projects' / 'default' / 'store.enc'
        store.parent.mkdir(parents=True)
        store.write_bytes(b'encrypted-store-placeholder')
        config = types.SimpleNamespace(
            index_path=self._tmp / 'index.db',
            memory_root=self._tmp / 'memory',
            daemon=types.SimpleNamespace(keep_running=False),
        )
        args = types.SimpleNamespace(
            host='127.0.0.1',
            port=0,
            pidfile=str(self._tmp / 'daemon.pid'),
            allow_remote=False,
            config=None,
        )
        lease = mock.MagicMock()
        missing = KeyMaterialUnavailableError('test key unavailable')
        lock_state.clear_locked()
        try:
            with mock.patch.object(
                daemon_commands, '_check_singleton', return_value=None,
            ), mock.patch.object(
                daemon_commands, '_load_daemon_boot_state',
                return_value=(config, None),
            ), mock.patch(
                'daecore.config.application.write_runtime_config_stamp',
                return_value=True,
            ), mock.patch.object(
                daemon_commands, '_ensure_daemon_store_filesystems', return_value=None,
            ), mock.patch.object(
                daemon_commands, 'bootstrap_master', side_effect=missing,
            ), mock.patch(
                'daecore.daemon.lock.acquire_exclusive',
                side_effect=lambda _path: nullcontext(),
            ), mock.patch.object(
                daemon_commands, '_start_heartbeat', return_value=None,
            ), mock.patch.object(
                daemon_commands, '_start_scheduler',
            ) as scheduler, mock.patch.object(
                daemon_commands, '_start_assurance_monitor_loop',
            ) as assurance_monitor, mock.patch.object(
                daemon_commands, '_start_convergence_executor',
            ) as convergence, mock.patch(
                'threading.Thread',
            ) as thread, mock.patch(
                'daecore.server.run_http', return_value=None,
            ) as run_http:
                rc = daemon_commands._cmd_serve_with_lifecycle_lease(
                    args,
                    startup_lease=lease,
                )

            self.assertIsNone(rc)
            self.assertTrue(lock_state.snapshot().locked)
            run_http.assert_called_once_with(host='127.0.0.1', port=0)
            scheduler.assert_not_called()
            assurance_monitor.assert_not_called()
            convergence.assert_not_called()
            # Only lifecycle infrastructure is constructed: pidfile publisher
            # plus the sentinel watcher. Model warmup is not.
            self.assertEqual(thread.call_count, 2)
            self.assertEqual(
                {call.kwargs.get('name') for call in thread.call_args_list},
                {'daecore-pidfile-writer', 'daecore-lifecycle-watcher'},
            )
        finally:
            lock_state.clear_locked()
