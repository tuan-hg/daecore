"""The path a user takes: plain `daecore update`, from an older release to a newer one.

The update profile proves `update --source`. This one installs the floor release, sets
it up the way a person does, and lets plain `update` find the newer release on a
package index. Nothing else runs the published path before users meet it.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

from installation_verifier import (
    host_wiring,
    lifecycle,
    memory_readback,
    payload_identity,
    profiles,
    relay_session,
    runner,
    sandbox,
    update_drills,
    update_pipeline,
)
from installation_verifier.receipt import STATUS_NOT_RUN

_MEMORY_TOKEN = 'zarvintel'
_RELAY_SECONDS = 1500

#: What can go missing between an interrupted update and the next one.
AFTER_CRASH = ('candidate-removed', 'python-removed', 'no-network', 'maintenance-record-torn')

# Runs in the installed runtime: takes the update lock, says so in the marker, and holds it until the
# marker is gone.
_HOLD_THE_UPDATE_LOCK = (
    'import pathlib, sys, time\n'
    'from daecore.daemon.update.ownership import acquire_update_lock, update_lock_path\n'
    'lock = acquire_update_lock(update_lock_path())\n'
    'marker = pathlib.Path(sys.argv[1])\n'
    "marker.write_text('held' if lock is not None else 'refused')\n"
    'deadline = time.monotonic() + 600\n'
    'while marker.exists() and time.monotonic() < deadline:\n'
    '    time.sleep(.1)\n'
)


def require_upgrade(previous: str, candidate: str) -> None:
    """A repeat install or prerelease cannot prove a plain stable update."""
    from release_run import STABLE_TAG

    def stable(version: str) -> tuple[int, ...]:
        if not STABLE_TAG.fullmatch(f'v{version}'):
            raise ValueError('published-update needs two stable Daecore versions')
        return tuple(map(int, version.split('.')))

    if stable(previous) >= stable(candidate):
        raise ValueError('published-update needs a newer candidate than the baseline')


def _establish_floor(drive: runner.Runner, accelerator: str) -> dict | None:
    """Set the floor release up as a person does, and read what it holds."""
    runner.workspace_seed(drive.box.workspace)
    if not lifecycle.first_run_setup(drive, accelerator):
        return None
    lifecycle.write_first_memory(drive)
    if not lifecycle.publish_index(drive):
        return None
    _outcome, before = update_pipeline.update_pipeline_readback(drive, python=drive.active_runtime_python())
    return before


def _shim_folders(drive: runner.Runner) -> list[Path]:
    """Where a Python could land on PATH in this sandbox: the tool folder, and every folder uv puts Pythons in."""
    env = drive.child_environment()
    home = Path(env.get('USERPROFILE') or env.get('HOME') or drive.box.profile)
    folders = [drive.box.bin_dir, home / '.local' / 'bin']
    folders += [Path(env[name]) for name in ('UV_PYTHON_BIN_DIR', 'XDG_BIN_HOME') if env.get(name)]
    if env.get('XDG_DATA_HOME'):
        folders.append(Path(env['XDG_DATA_HOME']).parent / 'bin')
    return list(dict.fromkeys(folders))


def _managed_python_left_no_trace(drive: runner.Runner) -> bool:
    """The managed Python stays private: nothing lands on PATH or in the registry."""
    root = sandbox.managed_python_root(drive.box)
    on_path = sorted(str(path) for folder in _shim_folders(drive) if folder.is_dir()
                     for path in folder.iterdir() if path.name.casefold().startswith('python'))
    in_registry = False
    if os.name == 'nt':
        listed = subprocess.run(['reg', 'query', r'HKCU\Software\Python', '/s'], capture_output=True, text=True,
                                errors='replace', timeout=60, check=False)
        in_registry = str(root).casefold() in listed.stdout.casefold()
    return runner.check(
        drive, 'managed_python_left_no_trace', root.is_dir() and not on_path and not in_registry,
        passed='the managed Python is in its private folder, with nothing on PATH or in the registry',
        failed='the managed Python left something outside its private folder',
        data={'private_folder': root.is_dir(), 'on_path': on_path, 'in_registry': in_registry},
    )


def _attach_a_relay(drive: runner.Runner) -> relay_session.RelaySession | None:
    """Start the relay a host would, and keep it through the update as a host does."""
    host = host_wiring.host_mcp_command(drive)
    if host is None:
        return None
    server, server_env = host
    relay = relay_session.open_relay(
        server, drive.child_environment(environment={**server_env, 'DAECORE_SPAWN_TIMEOUT': str(_RELAY_SECONDS)}),
        cwd=drive.box.workspace, timeout=_RELAY_SECONDS,
    )
    runner.check(
        drive, 'relay_attached_before_update', relay is not None and relay.answers(timeout=_RELAY_SECONDS),
        passed='a relay from the floor release is attached and answering',
        failed='no relay from the floor release could attach',
    )
    return relay


def _marker_text(marker: Path, *, seconds: float) -> str:
    """What a helper wrote to its marker, once it wrote anything."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        with contextlib.suppress(OSError):
            if text := marker.read_text(encoding='utf-8'):
                return text
        time.sleep(.1)
    return ''


def _update_stops_beside_a_live_owner(drive: runner.Runner) -> bool:
    """A second update leaves a running one alone, says so, and changes nothing."""
    active = drive.active_runtime_python()
    before = payload_identity.installed_payload_identity(active)
    marker = drive.box.root / 'update-lock-held.txt'
    script = _HOLD_THE_UPDATE_LOCK.replace('sys.argv[1]', repr(str(marker)))
    with drive.background_python(script, python=active, stderr=drive.box.root / 'update-lock-holder.txt') as holder:
        held = _marker_text(marker, seconds=60) == 'held'
        stopped = drive.run('update', timeout=900, accept=(1,), pin_dependencies=False)
        marker.unlink(missing_ok=True)
        with contextlib.suppress(subprocess.TimeoutExpired):
            holder.wait(timeout=30)
    said_so = 'another' in (stopped.stdout + stopped.stderr).casefold()
    unchanged = payload_identity.installed_payload_identity(drive.active_runtime_python()) == before
    return runner.check(
        drive, 'update_stops_beside_a_live_owner', held and stopped.accepted and said_so and unchanged,
        passed='a second update left the live one alone and said so',
        failed='a second update did not stop beside the live one',
        data={'lock_held': held, 'said_so': said_so, 'unchanged': unchanged, **stopped.receipt_evidence()},
    )


@contextlib.contextmanager
def _hostile_project(drive: runner.Runner) -> Iterator[None]:
    """The project a person happens to run from names another index and the lowest versions."""
    settings = drive.box.workspace / 'uv.toml'
    settings.write_text('[pip]\nindex-url = "file:///no-such-index"\nresolution = "lowest"\n', encoding='utf-8')
    try:
        yield
    finally:
        settings.unlink()


def _update_reaches_candidate(drive: runner.Runner, candidate_manifest: Path) -> Path | None:
    """The active runtime once plain update resolves to the newest release, else ``None``."""
    with _hostile_project(drive):
        updated = drive.run('update', timeout=3600, pin_dependencies=False,
                            environment={'UV_RESOLUTION': 'lowest'})
    drive.step(
        'published_update', updated,
        proof='plain update moved the floor release to the newest release, past a hostile project',
    )
    if not updated.ok or not update_drills.real_search_ran(drive, 'published_real_search'):
        return None
    active = drive.active_runtime_python()
    expected = payload_identity.manifest_payload_identity(candidate_manifest)
    observed = payload_identity.installed_payload_identity(active)
    resolved = active is not None and expected is not None and observed == expected
    runner.check(
        drive, 'published_runtime_resolved', resolved,
        passed='the managed runtime holds the exact newest release',
        failed='the managed runtime does not hold the exact newest release',
        data={'expected_payload_sha256': expected, 'active_payload_sha256': observed},
    )
    return active if resolved else None


def _damage(drive: runner.Runner, kind: str) -> bool:
    """Take away one thing the interrupted update relied on."""
    if kind == 'candidate-removed':
        candidate = update_drills.pending_candidate_python(drive)
        target = candidate.parent.parent if candidate is not None else None
        if target is not None:
            shutil.rmtree(target)
    elif kind == 'python-removed':
        target = sandbox.managed_python_root(drive.box)
        shutil.rmtree(target)
    else:
        target = update_drills.maintenance_manifest(drive)
        if kind == 'maintenance-record-torn' and target is not None:
            target.write_bytes(target.read_bytes()[:40])
    return runner.check(
        drive, 'update_damaged_after_interruption', target is not None or kind == 'no-network',
        passed=f'{kind}: the interrupted update lost what it relied on',
        failed=f'{kind}: there was nothing to take away',
        data={'kind': kind},
    )


def _finish_with_no_network(drive: runner.Runner) -> bool:
    """The next update can reach no index, so only the update's own kit can finish it."""
    nowhere = (drive.box.root / 'no-such-index').as_uri()
    finished = drive.run('update', timeout=3600, pin_dependencies=False,
                         environment={'UV_INDEX': f'verifier={nowhere}', 'UV_DEFAULT_INDEX': nowhere})
    drive.step('update_finished_from_its_kit', finished,
               proof='with no index reachable, the interrupted update finished from its recovery kit')
    return finished.ok


def _kill_the_daemon(drive: runner.Runner) -> int | None:
    """Kill the sandbox's daemon and its workers outright, as a crash would; returns its pid."""
    import psutil  # noqa: PLC0415

    try:
        record = json.loads((drive.box.home / 'daemon.pid').read_text(encoding='utf-8'))
        daemon = psutil.Process(int(record['pid']))
        # A recorded pid can belong to anything by now; only a process from this sandbox is the daemon.
        if not Path(daemon.exe()).resolve().is_relative_to(drive.box.root.resolve()):
            return None
        family = [daemon, *daemon.children(recursive=True)]
    except (OSError, ValueError, KeyError, TypeError, psutil.Error):
        return None
    for process in family:
        with contextlib.suppress(psutil.Error):
            process.kill()
    psutil.wait_procs(family, timeout=30)
    return daemon.pid


def _restart(drive: runner.Runner, relay: relay_session.RelaySession) -> None:
    """What a restart leaves: no host relay and no daemon, so nothing holds the managed Python open."""
    relay.close()
    _kill_the_daemon(drive)


def _relay_outlasts_the_update(drive: runner.Runner, relay: relay_session.RelaySession) -> bool:
    """The floor's relay reaches the new daemon, then starts one when none is running."""
    reached = runner.check(
        drive, 'old_relay_reaches_the_new_daemon', relay.answers(timeout=_RELAY_SECONDS),
        passed='the relay from the floor release reached the newer daemon',
        failed='the relay from the floor release could not reach the newer daemon',
    )
    pid = _kill_the_daemon(drive)
    started = relay.answers(timeout=_RELAY_SECONDS)
    relay.close()
    return runner.check(
        drive, 'old_relay_starts_the_new_daemon', pid is not None and started,
        passed='with no daemon running, the relay from the floor release started the newer one',
        failed='the relay from the floor release could not start a daemon after the update',
        data={'daemon_was_stopped': pid is not None},
    ) and reached


def _second_update_is_a_noop(drive: runner.Runner) -> bool:
    before = payload_identity.installed_payload_identity(drive.active_runtime_python())
    repeated = drive.run('update', timeout=1800, pin_dependencies=False)
    after = payload_identity.installed_payload_identity(drive.active_runtime_python())
    no_op = bool(
        repeated.ok and before is not None and before == after
        and 'already up to date' in (repeated.stdout + repeated.stderr).casefold()
    )
    if not no_op:
        drive.retain_for_diagnosis(repeated)
    return runner.check(
        drive, 'published_update_noop', no_op,
        passed='a second plain update found nothing to do',
        failed='a second plain update changed state or did not say so',
        data={**repeated.receipt_evidence(), 'payload_before': before, 'payload_after': after},
    )


def exercise_published_update(
    drive: runner.Runner,
    *,
    candidate_manifest: Path,
    crash_at: str | None = None,
    after_crash: str | None = None,
    accelerator: str = 'cpu',
    expected_additions=None,
) -> bool:
    """Update the installed floor release to the newest one on the index, as a user would."""
    before = _establish_floor(drive, accelerator)
    if before is None:
        drive.receipt.open_claim(
            name='published_update', status=STATUS_NOT_RUN,
            reason='the floor release did not reach a readable state',
        )
        return False
    if not _managed_python_left_no_trace(drive) or not _update_stops_beside_a_live_owner(drive):
        return False
    relay = _attach_a_relay(drive)
    if relay is None:
        return False
    if crash_at is not None and not update_drills.record_interruption(drive, crash_at, pin_dependencies=False):
        return False
    if after_crash == profiles.RESTARTING_DAMAGE:
        _restart(drive, relay)
        relay = None
    if after_crash is not None and not _damage(drive, after_crash):
        return False
    if after_crash == 'no-network' and not _finish_with_no_network(drive):
        return False
    active = _update_reaches_candidate(drive, candidate_manifest)
    if active is None:
        return False
    _outcome, after = update_pipeline.update_pipeline_readback(drive, python=active, expected_additions=expected_additions)
    problems = update_pipeline.pipeline_problems(before, after, candidate=True, expected_additions=expected_additions)
    runner.check(
        drive, 'published_pipeline_convergence', not problems,
        passed='memory, index and vectors survived the update and are current',
        failed='the update did not preserve the floor release\'s state',
        data={'problems': problems[:20]},
    )
    if problems or not _second_update_is_a_noop(drive):
        return False
    if relay is not None and not _relay_outlasts_the_update(drive, relay):
        return False
    return memory_readback.record_memory_readback(
        drive, name='post_update_memory_readback', token=_MEMORY_TOKEN,
        failure_detail='the memory written before the update was not delivered after it',
    )


__all__ = ['exercise_published_update']
