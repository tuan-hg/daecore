"""Key-material behaviour owned by `daecore serve`.

Provider selection, minting refusals, home identity and domain-key
derivation belong to the interface and are proved in
``tests/security/key_material/``. What is proved here is what only serve
can show: the config-driven artifact probe over an encrypted index, and
the diagnostic plane serve keeps when no key opens the store.
"""
from __future__ import annotations

import os
import threading
import types
from contextlib import nullcontext
from unittest import mock

import pytest

from tests._helpers.boot import boot_stages


def _config():
    """Build a minimal config namespace for mandatory encryption."""
    return types.SimpleNamespace()


def test_startup_reports_both_metadata_recoveries(monkeypatch, capsys):
    from daecore.cli.commands.serve import cmd_serve

    monkeypatch.setattr('daecore.workspace.config_transaction.recover_config_transaction',
                        lambda: types.SimpleNamespace(status='completed', detail='intake restored'))
    monkeypatch.setattr('daecore.workspace.reattach.recover_reattach',
                        lambda: types.SimpleNamespace(status='pending', detail='corpus catch-up needed'))
    monkeypatch.setattr('daecore.daemon_process.serve._check_singleton', lambda *_args: 0)
    assert cmd_serve(types.SimpleNamespace(host='127.0.0.1', port=0, pidfile=None)) == 0
    output = capsys.readouterr().err
    assert 'configuration transaction recovery: completed' in output
    assert 'workspace reattachment recovery: pending' in output
    assert 'intake restored' in output and 'corpus catch-up needed' in output


class ServeKeyMaterialTests:
    @pytest.fixture(autouse=True)
    def _isolated_home(self, tmp_path, monkeypatch) -> None:
        # Every test uses its own directory so DAECORE_HOME is isolated
        # from the operator's live ~/.daecore.
        self._tmp = tmp_path
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        # This file pins the STRICT keystore posture (weak machine-derived
        # tier refused); the suite exports the opt-out globally, so drop it.
        monkeypatch.delenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', raising=False)

    def test_existing_encrypted_index_rejects_wrong_resolved_master_key(self) -> None:
        from daecore.security.key_material import (
            KeyMaterialUnavailableError,
            derive_index_key,
            validate_master,
        )
        from daecore.storage.database import open_encrypted_db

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
        with pytest.raises(KeyMaterialUnavailableError, match='rejected the resolved master key'):
            validate_master(b'y' * 32, config)

        validate_master(correct_master, config)

    @pytest.mark.parametrize(('published', 'reserve_changed'), [(False, False), (True, False), (False, True)])
    def test_serve_keeps_diagnostic_plane_for_store_with_missing_key(
        self,
        monkeypatch,
        published,
        reserve_changed,
        capsys,
    ) -> None:
        import daecore.config as configuration
        import daecore.daemon_process.serve as daemon_serve
        import daecore.daemon_process.services as daemon_services
        import daecore.daemon_process.start as daemon_start
        import daecore.daemon_process.watch as daemon_watch
        import daecore.security.key_material as key_material
        from daecore.relay_support import spawn_tracking
        from daecore.relay_support.environment import handoff_value
        from daecore.security import lock_state
        from daecore.security.key_material import KeyMaterialUnavailableError
        from tests._helpers.handoffs import capture_handoffs, register_current_receiver

        store = self._tmp / 'projects' / 'default' / 'store.enc'
        store.parent.mkdir(parents=True)
        store.write_bytes(b'encrypted-store-placeholder')
        config = types.SimpleNamespace(
            index_path=self._tmp / 'index.db',
            memory_root=self._tmp / 'memory',
            daemon=types.SimpleNamespace(keep_running=False),
            resources=types.SimpleNamespace(gpu_reserve_mb=9),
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
        env = {}
        attempt = spawn_tracking.DaemonSpawnAttempt(env)
        register_current_receiver(spawn_tracking, monkeypatch, env)
        monkeypatch.setenv(spawn_tracking.SPAWN_OUTCOME_ENV, env[spawn_tracking.SPAWN_OUTCOME_ENV])
        capture_handoffs(monkeypatch)
        real_thread = threading.Thread
        thread = mock.MagicMock()
        diagnostic_threads = []

        def make_thread(*args, **kwargs):
            # The diagnostic writer must really finish and release its descriptor.
            if kwargs.get('name') == 'daecore-stderr-note':
                worker = real_thread(*args, **kwargs)
                diagnostic_threads.append(worker)
                return worker
            return thread(*args, **kwargs)

        def run_service(**_kwargs):
            from daecore.inference.memory_budget import gpu_reserve_mb

            assert gpu_reserve_mb() == 9
            if published:
                writer = next(
                    call.kwargs['target'] for call in thread.call_args_list
                    if call.kwargs.get('name') == 'daecore-pidfile-writer'
                )
                writer()
                # A child started after publication inherits no startup
                # channel, and returning from serving must not publish failed.
                assert spawn_tracking.SPAWN_OUTCOME_ENV not in os.environ.copy()
                assert handoff_value(spawn_tracking.SPAWN_OUTCOME_ENV) is None
            else:
                assert spawn_tracking.SPAWN_OUTCOME_ENV not in os.environ
                assert handoff_value(spawn_tracking.SPAWN_OUTCOME_ENV) == str(attempt.path)

        from daecore.inference.memory_budget import gpu_reserve_mb, pin_gpu_reserve_mb

        if reserve_changed:
            pin_gpu_reserve_mb(8)  # Recovery ran before this later configuration was resolved.
        lock_state.clear_locked()
        try:
            with mock.patch.object(
                daemon_serve, '_check_singleton', return_value=None,
            ), mock.patch(
                'daecore.workspace.config_transaction.recover_config_transaction',
                return_value=types.SimpleNamespace(status='none'),
            ), mock.patch(
                'daecore.workspace.reattach.recover_reattach',
                return_value=types.SimpleNamespace(status='none'),
            ), mock.patch.object(
                configuration, 'resolve_daemon_authority',
                return_value=(config, None),
            ), mock.patch(
                'daecore.config.write_runtime_config_stamp',
                return_value=True,
            ) as stamp, mock.patch.object(
                daemon_start, '_ensure_daemon_store_filesystems', return_value=None,
            ), mock.patch.object(
                key_material, 'bootstrap_master', side_effect=missing,
            ), mock.patch(
                'daecore.daemon_lock.acquire_exclusive',
                side_effect=lambda _path: nullcontext(),
            ), mock.patch.object(
                daemon_watch, 'start_heartbeat', return_value=None,
            ), mock.patch.object(
                daemon_services, 'start_scheduler',
            ) as scheduler, mock.patch.object(
                daemon_services, 'start_assurance_monitor',
            ) as assurance_monitor, mock.patch.object(
                daemon_services, 'start_drift_monitor',
            ) as convergence, mock.patch(
                'threading.Thread', side_effect=make_thread,
            ), mock.patch(
                'daecore.daemon_process.start._daemon_listener_owned',
                return_value=True,
            ), mock.patch(
                'daecore.server.transport.run_http', side_effect=run_service,
            ) as run_http:
                rc = spawn_tracking.report_spawn_failure(daemon_serve._serve_with_lifecycle_lease)(
                    host=args.host, port=args.port, pidfile=args.pidfile,
                    allow_remote=args.allow_remote, startup_lease=lease,
                )

            if reserve_changed:
                assert rc == 1
                stamp.assert_not_called()
                run_http.assert_not_called()
                assert gpu_reserve_mb() == 8
                assert 'resources.gpu_reserve_mb changed after startup' in capsys.readouterr().err
                return
            assert rc is None
            assert attempt.outcome() == (None if published else 'failed')
            # Each step before the listener answers is timed, and the first
            # /health answer closes the startup clock.
            assert boot_stages() == [
                'process_start', 'workspace_authority_recovery', 'singleton_check', 'configuration_pin',
                'store_filesystems', 'key_bootstrap', 'configuration_ready', 'listener_identity',
                # The code must be loaded before any thread starts.
                'code_load', 'publication_start',
                *(['listener_live'] if published else []),
            ]
            assert lock_state.snapshot().locked
            listener_failed = run_http.call_args.kwargs['listener_failed']
            assert isinstance(listener_failed, threading.Event)
            assert run_http.call_count == 1
            assert run_http.call_args.kwargs['host'] == '127.0.0.1'
            assert run_http.call_args.kwargs['port'] == 0
            assert run_http.call_args.kwargs['certificate'].startswith('-----BEGIN CERTIFICATE-----')
            assert run_http.call_args.kwargs['private_key'].startswith(b'-----BEGIN PRIVATE KEY-----')
            scheduler.assert_not_called()
            assurance_monitor.assert_not_called()
            convergence.assert_not_called()
            # Publication also arms attachment lifetime accounting. No model
            # warmup or other noncritical service starts in diagnostic mode.
            names = {'daecore-pidfile-writer', 'daecore-lifecycle-watcher'}
            if published:
                names.add('daecore-attachments')
            assert thread.call_count == len(names)
            assert {call.kwargs.get('name') for call in thread.call_args_list} == names
        finally:
            for worker in diagnostic_threads:
                worker.join(timeout=5)
                assert not worker.is_alive()
            attempt.close()
            lock_state.clear_locked()
