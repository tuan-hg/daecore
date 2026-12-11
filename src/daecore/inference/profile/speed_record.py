"""What setup measured when it timed this device's GPU against its CPU, and the route that result keeps.

Automatic acceleration keeps a GPU route only when setup timed it on this adapter, driver and runtime
release and found it clearly faster. Only setup times; status, Doctor and an update say when the
result no longer holds, with :data:`~daecore.runtime_contracts.ACCELERATOR_RECHECK_COMMAND`. The
result lives in ``acceleration-check.json`` in the Daecore home. It can always be measured again, so
an absent, unreadable or other-format file is simply no result.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from daecore.runtime_contracts import runtime_install_plan

_RECORD_FILENAME = 'acceleration-check.json'
_FORMAT = 1
# Each outcome and the routes it can keep. gpu and cpu: the faster route won. unstable: the timings could not be
# compared, so the route already serving stays. refused: the GPU could not run the models on this driver, so the
# CPU serves.
_KEPT_BY_OUTCOME = {'gpu': ('gpu',), 'cpu': ('cpu',), 'unstable': ('gpu', 'cpu'), 'refused': ('cpu',)}
# Report substantial drift on the same route; it says nothing about the other device.
_SLOWER_THAN_PREDICTED = 2.0


@dataclass(frozen=True)
class SpeedCheck:
    """One timing of a GPU route against the CPU on one adapter, driver and runtime release."""

    mode: str
    profile: str
    runtime: tuple[str, ...]
    adapter: str | None
    driver: str | None
    outcome: str
    kept: str
    reason: str
    measured_at: str
    # Milliseconds per passage on each route, and each route's pace against its reference time.
    reranker: dict | None = None
    embedder: dict | None = None
    stale: bool = False

    def pace_note(self, live_pace: float | None) -> str | None:
        """Compare warm live batches with setup on the same route."""
        predicted = (self.reranker or {}).get(f'{self.kept}_pace')
        if live_pace and predicted and live_pace > _SLOWER_THAN_PREDICTED * predicted:
            return f'Live {self.kept.upper()} reranking takes {live_pace / predicted:.1f} times as long as setup measured'
        return None

    def describes(self, profile, hardware) -> bool:
        """Whether this result was measured for ``profile`` on the adapter, driver and runtime in use now.

        A driver the probe cannot read now is unknown, not a change.
        """
        return (self.profile == profile.profile_id and self.mode == profile.mode
                and self.runtime == gpu_runtime_identity(profile.mode)
                and self.adapter == hardware.gpu_detail
                and (hardware.gpu_driver is None or self.driver == hardware.gpu_driver))


def gpu_runtime_identity(mode: str) -> tuple[str, ...]:
    """The pinned packages the ``mode`` route runs: a new runtime release can change its speed."""
    return tuple(runtime_install_plan(mode).install_requirements)


def speed_check_path(home: Path | None = None) -> Path:
    from daecore.paths import home as daecore_home

    return (home or daecore_home()) / _RECORD_FILENAME


def load_speed_check(home: Path | None = None) -> SpeedCheck | None:
    """The stored result, or None when there is none or it is not one setup could have written."""
    try:
        payload = json.loads(speed_check_path(home).read_bytes())
        if (not isinstance(payload, dict) or payload.pop('format', None) != _FORMAT
                or not isinstance(payload.get('runtime'), list)):
            return None
        check = SpeedCheck(**{**payload, 'runtime': tuple(payload['runtime'])})
        return check if _valid(check) else None
    except (OSError, ValueError, TypeError):
        return None


def _figures(block, *, notes: bool = False) -> bool:
    """A timing block: absent, or names mapped to numbers (and, for ``notes``, to text such as why it stopped)."""
    kinds = (int, float, str) if notes else (int, float)
    return block is None or (isinstance(block, dict) and all(
        isinstance(name, str) and (value is None or (isinstance(value, kinds) and not isinstance(value, bool)))
        for name, value in block.items()))


def _valid(check: SpeedCheck) -> bool:
    """Whether every field holds what setup writes, the mode is a GPU route, and the kept route fits the outcome."""
    from daecore.runtime_contracts import CPU_PROVIDER, runtime_modes

    gpu_modes = {mode for mode in runtime_modes() if runtime_install_plan(mode).provider != CPU_PROVIDER}
    return (isinstance(check.mode, str) and check.mode in gpu_modes and isinstance(check.profile, str)
            and all(isinstance(item, str) for item in check.runtime)
            and all(value is None or isinstance(value, str) for value in (check.adapter, check.driver))
            and all(isinstance(value, str) for value in (check.outcome, check.kept, check.reason, check.measured_at))
            and check.kept in _KEPT_BY_OUTCOME.get(check.outcome, ())
            and _figures(check.reranker) and _figures(check.embedder, notes=True) and type(check.stale) is bool)


def write_speed_check(check: SpeedCheck, home: Path | None = None) -> None:
    from daecore._atomic_file import atomic_write_bytes

    payload = {'format': _FORMAT, **asdict(check), 'runtime': list(check.runtime)}
    if not atomic_write_bytes(speed_check_path(home), (json.dumps(payload, indent=2) + '\n').encode('utf-8')):
        raise OSError(f'the GPU timing result could not be saved: {speed_check_path(home)}')


def mark_speed_check_stale(home: Path | None = None) -> None:
    """Make the next automatic choice time the GPU again, keeping this result to show until then."""
    check = load_speed_check(home)
    if check is not None and not check.stale:
        write_speed_check(replace(check, stale=True), home)


def gpu_recheck_due(record, check: SpeedCheck | None, *, adapter: str | None = None, driver: str | None = None) -> str | None:
    """Why automatic acceleration should time the GPU again, or ``None`` when it need not.

    ``record`` is the installation's accelerator record and ``check`` the stored timing. Status, Doctor
    and an update show the reason with the re-check command; none of them times anything. An
    ``adapter`` or ``driver`` the caller could not read is unknown, not a change.
    """
    if record is None or record.requested_mode != 'auto':
        return None
    if check is None:
        return None if record.mode == 'cpu' else 'this GPU was chosen before Daecore timed GPUs against the CPU'
    if check.stale:
        return 'the timing that was asked for did not finish'
    if ((adapter is not None and adapter != check.adapter) or (driver is not None and driver != check.driver)
            or check.runtime != gpu_runtime_identity(check.mode)):
        return "the GPU, its driver or Daecore's GPU runtime changed since the last timing"
    serving = 'cpu' if record.mode == 'cpu' else 'gpu'
    if check.kept != serving:
        return f'the last timing kept the {check.kept.upper()}, but the {serving.upper()} serves'
    if serving == 'gpu' and (record.mode != check.mode or record.active_profile != check.profile):
        return 'the GPU route serving now is not the one setup timed'
    if check.outcome == 'unstable':
        return 'the last timing could not compare the GPU with the CPU'
    return None


def cpu_kept_by_timing(record, check: SpeedCheck | None) -> bool:
    """Whether ``auto`` serves on the CPU because setup's timing kept it: the GPU slower, refused or untimeable."""
    return (record is not None and record.requested_mode == 'auto' and record.mode == 'cpu'
            and check is not None and check.kept == 'cpu')


def cpu_timed_faster(record, check: SpeedCheck | None) -> bool:
    """Whether ``auto`` serves on the CPU because setup timed the GPU and found it not clearly faster."""
    return cpu_kept_by_timing(record, check) and check.outcome == 'cpu'


__all__ = [
    'SpeedCheck',
    'cpu_kept_by_timing',
    'cpu_timed_faster',
    'gpu_recheck_due',
    'gpu_runtime_identity',
    'load_speed_check',
    'mark_speed_check_stale',
    'speed_check_path',
    'write_speed_check',
]
