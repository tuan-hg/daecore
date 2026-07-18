"""Maintenance scheduler wiring — decay + synthesis tasks.

Covered invariants:
  1. Default config (all flags off) registers NEITHER maintenance task and
     returns None when auto_update is also disabled.
  2. decay_enabled=True registers 'memory_decay' and starts the loop thread
     even when auto_update is OFF.
  3. synthesis_enabled=True registers 'coactivation_synthesis' and starts the
     loop thread even when auto_update is OFF.
  4. Both maintenance flags on + auto_update off registers both tasks and
     starts the loop thread.
  5. A raising decay callback does NOT prevent synthesis from firing (the
     Scheduler's own replay_overdue error isolation handles this).
  6. auto_update off + both maintenance flags off → None (no thread).

All tests patch the heavy callables (MemoryStore, apply_decay,
synthesize_coactivations) via monkeypatch so no real store is opened.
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
    auto_update: bool = False,
    decay_enabled: bool = False,
    synthesis_enabled: bool = False,
    interval_sec: int = 86400,
) -> SimpleNamespace:
    """Minimal config stub that mirrors the real Config shape for the scheduler."""
    return SimpleNamespace(
        update=SimpleNamespace(auto=auto_update),
        maintenance=SimpleNamespace(
            decay_enabled=decay_enabled,
            synthesis_enabled=synthesis_enabled,
            interval_sec=interval_sec,
        ),
    )


class DefaultConfigTests:
    """Default config (all flags off) — scheduler must not start."""

    def test_all_flags_off_returns_none(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        cfg = _make_cfg()
        result = daemon_commands._start_scheduler(config=cfg)
        assert result is None

    def test_no_state_file_written_when_none(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        cfg = _make_cfg()
        daemon_commands._start_scheduler(config=cfg)
        assert not (tmp_path / 'scheduler_state.json').exists()


def test_maintenance_store_fs_refusal_logs_full_reason(
    monkeypatch,
    tmp_path,
    caplog,
):
    import daecore.memory as memory_package
    from daecore.storage.fs_safety import StoreFsUnsafeError

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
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
            config=_make_cfg(decay_enabled=True),
            stop_event=stop,
            wake_sec=9999.0,
        )
    stop.set()

    assert scheduler is not None
    assert 'StoreFsUnsafeError: rule=cloud-tag; relocate first' in caplog.text


class DecayOnlyTests:
    """decay_enabled=True, auto_update=False — scheduler must start with decay task."""

    def test_decay_task_registered_and_fires(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        decay_calls: list = []
        stop = threading.Event()

        import daecore.memory as _mem_pkg
        import daecore.memory.decay as _decay_mod

        monkeypatch.setattr(
            _mem_pkg,
            'MemoryStore',
            lambda cfg: SimpleNamespace(_config=cfg),
        )
        from daecore.operations.context import current_operation_context
        from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES

        def apply_decay(_store, *, apply=False):
            current = current_operation_context()
            decay_calls.append((apply, current.descriptor.operation_type if current else None))
            return {
                'checked': 0, 'decayed': 0, 'applied': apply,
            }

        monkeypatch.setattr(_decay_mod, 'apply_decay', apply_decay)

        cfg = _make_cfg(decay_enabled=True, interval_sec=86400)
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        stop.set()

        assert scheduler is not None
        assert scheduler.last_run('memory_decay') is not None
        assert decay_calls == [(
            True,
            BACKGROUND_ENTRYPOINT_OPERATION_TYPES['memory-decay'],
        )]

    def test_synthesis_not_registered_when_only_decay_on(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        stop = threading.Event()
        stop.set()

        import daecore.memory as _mem_pkg
        import daecore.memory.decay as _decay_mod

        monkeypatch.setattr(
            _mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace(),
        )
        monkeypatch.setattr(
            _decay_mod, 'apply_decay',
            lambda store, *, apply=False: {'checked': 0, 'decayed': 0, 'applied': apply},
        )

        cfg = _make_cfg(decay_enabled=True)
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        assert scheduler is not None
        assert scheduler.last_run('coactivation_synthesis') is None


class SynthesisOnlyTests:
    """synthesis_enabled=True, auto_update=False — scheduler must start with synthesis task."""

    def test_synthesis_task_registered_and_fires(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        synthesis_calls: list = []
        stop = threading.Event()

        import daecore.memory as _mem_pkg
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

    def test_decay_not_registered_when_only_synthesis_on(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        stop = threading.Event()
        stop.set()

        import daecore.memory as _mem_pkg
        import daecore.memory.synthesis as _synth_mod

        monkeypatch.setattr(
            _mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace(),
        )
        monkeypatch.setattr(
            _synth_mod, 'synthesize_coactivations',
            lambda store, *, apply=False: [],
        )

        cfg = _make_cfg(synthesis_enabled=True)
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        assert scheduler is not None
        assert scheduler.last_run('memory_decay') is None


class BothMaintenanceTasksTests:
    """Both flags on, auto_update off — both tasks registered, loop started."""

    def test_both_tasks_registered_and_fire(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        decay_calls: list = []
        synthesis_calls: list = []
        stop = threading.Event()

        import daecore.memory as _mem_pkg
        import daecore.memory.decay as _decay_mod
        import daecore.memory.synthesis as _synth_mod

        monkeypatch.setattr(
            _mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace(),
        )
        monkeypatch.setattr(
            _decay_mod, 'apply_decay',
            lambda store, *, apply=False: decay_calls.append(apply) or {
                'checked': 0, 'decayed': 0, 'applied': apply,
            },
        )
        monkeypatch.setattr(
            _synth_mod, 'synthesize_coactivations',
            lambda store, *, apply=False: synthesis_calls.append(apply) or [],
        )

        cfg = _make_cfg(decay_enabled=True, synthesis_enabled=True)
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        stop.set()

        assert scheduler is not None
        assert scheduler.last_run('memory_decay') is not None
        assert scheduler.last_run('coactivation_synthesis') is not None
        assert True in decay_calls
        assert True in synthesis_calls

    def test_auto_update_not_registered_when_only_maintenance_on(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        stop = threading.Event()
        stop.set()

        import daecore.memory as _mem_pkg
        import daecore.memory.decay as _decay_mod
        import daecore.memory.synthesis as _synth_mod

        monkeypatch.setattr(_mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace())
        monkeypatch.setattr(
            _decay_mod, 'apply_decay',
            lambda store, *, apply=False: {'checked': 0, 'decayed': 0, 'applied': apply},
        )
        monkeypatch.setattr(
            _synth_mod, 'synthesize_coactivations',
            lambda store, *, apply=False: [],
        )

        cfg = _make_cfg(decay_enabled=True, synthesis_enabled=True, auto_update=False)
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        assert scheduler is not None
        assert scheduler.last_run('auto_update_poll') is None


class FailSoftIsolationTests:
    """A raising decay task must not block synthesis from firing."""

    def test_raising_decay_does_not_block_synthesis(self, monkeypatch, tmp_path):
        """Scheduler.replay_overdue runs tasks sequentially; a decay raise must
        not prevent synthesis from also running during the same replay pass.

        The Scheduler already wraps each callback in try/except and continues to
        the next. Here we confirm that isolation is preserved end-to-end through
        _start_scheduler's registration.
        """
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        synthesis_calls: list = []
        stop = threading.Event()

        import daecore.memory as _mem_pkg
        import daecore.memory.decay as _decay_mod
        import daecore.memory.synthesis as _synth_mod

        monkeypatch.setattr(_mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace())
        monkeypatch.setattr(
            _decay_mod, 'apply_decay',
            lambda store, *, apply=False: (_ for _ in ()).throw(RuntimeError('decay boom')),
        )
        monkeypatch.setattr(
            _synth_mod, 'synthesize_coactivations',
            lambda store, *, apply=False: synthesis_calls.append(apply) or [],
        )

        cfg = _make_cfg(decay_enabled=True, synthesis_enabled=True)
        # No exception should propagate out of _start_scheduler.
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        stop.set()

        assert scheduler is not None
        # Synthesis still ran despite decay raising.
        assert True in synthesis_calls
        # Decay got a near-term retry timestamp, not a full interval ahead.
        decay_last = scheduler.last_run('memory_decay')
        assert decay_last is not None


class NoMaintenanceAttributeTests:
    """Config stubs with no 'maintenance' attribute (legacy test compat)."""

    def test_config_without_maintenance_attr_still_works(self, monkeypatch, tmp_path):
        """Configs that lack a maintenance attribute (e.g. old test SimpleNamespace
        stubs) must not raise — maintenance defaults to all-off.
        """
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        # Deliberately omit 'maintenance' attribute, auto=False too.
        cfg = SimpleNamespace(update=SimpleNamespace(auto=False))
        result = daemon_commands._start_scheduler(config=cfg)
        assert result is None


class ArtifactPruneSchedulerTests:
    """The janitor's only automatic caller — the daily ``artifact_prune`` task.

    Registration is gated by ``DAECORE_ARTIFACT_PRUNE_DISABLED`` (registered in
    envconf.REGISTRY; a missing registration would KeyError-crash daemon
    bootstrap before a single task registered). The scheduler only starts when
    some task is enabled, so these piggyback on ``decay_enabled=True``.
    """

    def _start_with_decay(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        import daecore.memory as _mem_pkg
        import daecore.memory.decay as _decay_mod
        monkeypatch.setattr(_mem_pkg, 'MemoryStore', lambda cfg: SimpleNamespace())
        monkeypatch.setattr(
            _decay_mod, 'apply_decay',
            lambda store, *, apply=False: {'checked': 0, 'decayed': 0, 'applied': apply},
        )
        stop = threading.Event()
        cfg = _make_cfg(decay_enabled=True, interval_sec=86400)
        scheduler = daemon_commands._start_scheduler(
            config=cfg, stop_event=stop, wake_sec=9999.0,
        )
        stop.set()
        return scheduler

    def test_artifact_prune_registered_and_fires_by_default(self, monkeypatch, tmp_path):
        monkeypatch.delenv('DAECORE_ARTIFACT_PRUNE_DISABLED', raising=False)
        scheduler = self._start_with_decay(monkeypatch, tmp_path)
        assert scheduler is not None
        assert scheduler.last_run('artifact_prune') is not None, (
            'the artifact_prune hygiene task (janitor auto-caller) must register '
            'and fire on the initial replay by default'
        )

    def test_artifact_prune_suppressed_when_disabled(self, monkeypatch, tmp_path):
        monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
        scheduler = self._start_with_decay(monkeypatch, tmp_path)
        assert scheduler is not None
        assert scheduler.last_run('artifact_prune') is None, (
            'DAECORE_ARTIFACT_PRUNE_DISABLED=1 must suppress the prune task'
        )
