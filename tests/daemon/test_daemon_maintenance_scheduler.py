"""Maintenance scheduler wiring.

Covered invariants:
  1. Default config (nothing enabled) registers no maintenance task and
     returns None when passive release checks are disabled.
  2. synthesis_enabled=True registers 'coactivation_synthesis', starts the
     loop thread without relying on release checks, and fires under its own
     admitted background operation.
  3. A raising maintenance callback does not stop the sibling hygiene task
     from firing in the same replay pass.
  4. The daily 'artifact_prune' task registers by default and is suppressed
     by its env switch.

There is no decay task: owned-memory lifecycle is derived from typed events
against a dormancy deadline, so nothing periodically rescores records.

All tests patch the owning modules for the heavy callables so no real store is
opened.
"""
from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.cli import daemon_commands  # noqa: E402


def _make_cfg(
    *,
    synthesis_enabled: bool = False,
    interval_sec: int = 86400,
) -> SimpleNamespace:
    """Minimal config stub that mirrors the real Config shape for the scheduler."""
    return SimpleNamespace(
        maintenance=SimpleNamespace(
            synthesis_enabled=synthesis_enabled,
            interval_sec=interval_sec,
        ),
    )


class DefaultConfigTests:
    """Daily cleanup remains active when optional work is off."""

    def test_default_cleanup_starts_when_optional_tasks_are_off(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        result = daemon_commands._start_scheduler(config=_make_cfg())
        assert result is not None
        assert result.last_run('artifact_prune') is not None

    def test_default_cleanup_records_scheduler_state(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        daemon_commands._start_scheduler(config=_make_cfg())
        assert (tmp_path / 'scheduler_state.json').is_file()


def test_maintenance_store_fs_refusal_logs_full_reason(
    monkeypatch,
    tmp_path,
    caplog,
):
    import daecore.memory.store as memory_package
    from daecore.storage.fs_safety import StoreFsUnsafeError

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
    monkeypatch.setattr(
        memory_package,
        'MemoryStore',
        lambda _config: (_ for _ in ()).throw(
            StoreFsUnsafeError('rule=cloud-tag; relocate first'),
        ),
    )
    stop = threading.Event()

    with caplog.at_level(logging.ERROR):
        scheduler = daemon_commands._start_scheduler(
            config=_make_cfg(synthesis_enabled=True),
            stop_event=stop,
            wake_sec=9999.0,
        )
    stop.set()

    assert scheduler is not None
    assert 'StoreFsUnsafeError: rule=cloud-tag; relocate first' in caplog.text


class SynthesisOnlyTests:
    """synthesis_enabled=True starts the scheduler with the synthesis task."""

    def test_synthesis_task_registered_and_fires(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        synthesis_calls: list = []
        stop = threading.Event()

        import daecore.memory.store as _mem_pkg
        import daecore.memory.synthesis as _synth_mod

        monkeypatch.setattr(
            _mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace(_config=cfg),
        )
        from daecore.operations.context import current_operation_context
        from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

        def synthesize(_store, *, apply=False):
            current = current_operation_context()
            synthesis_calls.append((
                apply,
                current.descriptor.operation_type if current else None,
            ))
            return []

        monkeypatch.setattr(_synth_mod, 'synthesize_coactivations', synthesize)

        cfg = _make_cfg(synthesis_enabled=True, interval_sec=86400)
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        stop.set()

        assert scheduler is not None
        assert scheduler.last_run('coactivation_synthesis') is not None
        assert synthesis_calls == [(
            True,
            BACKGROUND_ENTRYPOINT_OPERATION_TYPES['coactivation-synthesis'],
        )]

class ReleaseCheckGateTests:
    """Passive release checks are an independent reason to start the loop."""

    def test_release_refresh_not_registered_when_passive_checks_are_off(
        self, monkeypatch, tmp_path,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        stop = threading.Event()
        stop.set()

        import daecore.memory.store as _mem_pkg
        import daecore.memory.synthesis as _synth_mod

        monkeypatch.setattr(_mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace())
        monkeypatch.setattr(
            _synth_mod, 'synthesize_coactivations',
            lambda store, *, apply=False: [],
        )

        cfg = _make_cfg(synthesis_enabled=True)
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        assert scheduler is not None
        assert scheduler.last_run('release_notice_refresh') is None


class FailSoftIsolationTests:
    """One raising task must not stop its siblings in the same replay pass."""

    def test_a_raising_synthesis_does_not_block_the_prune_task(
        self, monkeypatch, tmp_path,
    ):
        """Scheduler.replay_overdue runs tasks sequentially, wrapping each in
        its own try/except. This confirms that isolation survives end-to-end
        through _start_scheduler's registration rather than only inside the
        Scheduler's own unit tests.
        """
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
        stop = threading.Event()

        import daecore.memory.store as _mem_pkg
        import daecore.memory.synthesis as _synth_mod

        monkeypatch.setattr(_mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace())
        monkeypatch.setattr(
            _synth_mod, 'synthesize_coactivations',
            lambda store, *, apply=False: (_ for _ in ()).throw(
                RuntimeError('synthesis boom')
            ),
        )

        cfg = _make_cfg(synthesis_enabled=True)
        # No exception may propagate out of _start_scheduler.
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        stop.set()

        assert scheduler is not None
        assert scheduler.last_run('artifact_prune') is not None
        # The failing task got a near-term retry stamp, not a silent drop.
        assert scheduler.last_run('coactivation_synthesis') is not None


class NoMaintenanceAttributeTests:
    """A minimal config object defaults maintenance work to off."""

    def test_config_without_maintenance_attr_still_works(self, monkeypatch, tmp_path):
        """A missing maintenance section still runs mandatory cache hygiene."""
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        cfg = SimpleNamespace()
        result = daemon_commands._start_scheduler(config=cfg)
        assert result is not None
        assert result.last_run('artifact_prune') is not None


class ArtifactPruneSchedulerTests:
    """The janitor's only automatic caller — the daily ``artifact_prune`` task.

    Registration is gated by ``DAECORE_ARTIFACT_PRUNE_DISABLED`` (registered in
    envconf.REGISTRY; a missing registration would KeyError-crash daemon
    bootstrap before a single task registered). The scheduler only starts when
    some task is enabled, so these piggyback on ``synthesis_enabled=True``.
    """

    def _start_with_synthesis(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_UPDATE_CHECK', '0')
        import daecore.memory.store as _mem_pkg
        import daecore.memory.synthesis as _synth_mod
        monkeypatch.setattr(_mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace())
        monkeypatch.setattr(
            _synth_mod, 'synthesize_coactivations',
            lambda store, *, apply=False: [],
        )
        stop = threading.Event()
        cfg = _make_cfg(synthesis_enabled=True, interval_sec=86400)
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        stop.set()
        return scheduler

    def test_artifact_prune_registered_and_fires_by_default(self, monkeypatch, tmp_path):
        monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
        scheduler = self._start_with_synthesis(monkeypatch, tmp_path)
        assert scheduler is not None
        assert scheduler.last_run('artifact_prune') is not None, (
            'the artifact_prune hygiene task (janitor auto-caller) must register '
            'and fire on the initial replay by default'
        )

    def test_artifact_prune_suppressed_when_disabled(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
        scheduler = self._start_with_synthesis(monkeypatch, tmp_path)
        assert scheduler is not None
        assert scheduler.last_run('artifact_prune') is None, (
            'DAECORE_ARTIFACT_PRUNE_DISABLED=1 must suppress the prune task'
        )
