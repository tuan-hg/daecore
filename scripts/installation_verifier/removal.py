"""Uninstall exercises: what survives a plain removal and what a purge leaves behind."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from installation_verifier import (
    daemon_readiness,
    host_wiring,
    memory_readback,
    profiles,
    runner,
    sandbox,
    update_drills,
)
from installation_verifier.receipt import (
    STATUS_FAILED,
    STATUS_NOT_RUN,
)


def exercise_removal(drive: runner.Runner) -> bool:
    """Remove an installed system, then adopt its retained memory through setup."""
    content = 'The archivellis marker survives uninstall and later setup.'
    written = drive.run('remember', content, '--json')
    reference = (runner.json_object(written) or {}).get('memory_id')
    drive.step('removal_memory_seed', written, proof='a synthetic memory was committed before removal')
    if not written.ok or not isinstance(reference, str) or not reference:
        drive.record('uninstall_retains_memory_bundle', status=STATUS_FAILED,
                     detail='no committed memory identity was available for the retention proof')
        return False

    host_wiring.plant_foreign_host_content(drive)
    removed = drive.run('uninstall', '--yes', timeout=300)
    manifest = drive.box.home / 'orphaned.json'
    evidence = {
        'manifest_retained': manifest.is_file(),
        'encrypted_store_retained': any((drive.box.home / 'projects').glob('*/store.enc')),
        'key_identity_retained': (drive.box.home / '.keystore' / 'home-id.json').is_file(),
        'runtime_removed': not (drive.box.home / 'runtime').exists(),
        'authority_removed': not (drive.box.home / 'daecore.toml').exists(),
        'mcp_unwired': host_wiring.codex_mcp_unwired(drive),
        'instructions_unwired': host_wiring.codex_instructions_unwired(drive),
        'foreign_host_content_retained': host_wiring.foreign_host_content_survived(drive),
        'daemon_stopped': not daemon_readiness.port_settles(drive.box.port, expected=False),
    }
    retained = removed.ok and all(evidence.values())
    if not retained:
        drive.retain_for_diagnosis(removed)
    runner.check(
        drive, 'uninstall_retains_memory_bundle', retained,
        passed='uninstall left the encrypted bundle and unrelated host content',
        failed='uninstall did not establish the required retained bundle and removal state',
        data={**evidence, **removed.receipt_evidence()},
        duration_ms=removed.duration_ms,
    )
    if not retained:
        return False

    # Uninstall correctly removed the old authority. Re-establish only this
    # verifier's isolated port before the fresh setup; retain no old runtime,
    # workspace configuration or readiness evidence.
    sandbox.write_product_authority(drive.box)
    # Skipped steps deliberately retain the orphan marker and uninstall fence.
    # Completed adoption therefore requires the complete public setup path.
    adopted = host_wiring.setup_installed(drive, '--yes', '--host', 'codex')
    host_ready = host_wiring.record_host_setup(drive, name='adopted_host_setup', installed=adopted,
                                    proof='normal setup rewired the retained home')
    inspected = drive.run('search', '--inspect', reference, '--json') if host_ready else adopted
    body_matches = inspected.ok and memory_readback.exact_memory_matches(runner.json_object(inspected) or {}, reference, content)
    adopted_ok = (host_ready and body_matches and not manifest.exists() and host_wiring.foreign_host_content_survived(drive))
    if not adopted_ok:
        drive.retain_for_diagnosis(inspected)
    runner.check(
        drive, 'setup_adopts_retained_memory', adopted_ok,
        passed='setup adopted the bundle and exact inspection decrypted the original memory',
        failed='the retained memory or host content did not survive normal re-setup',
        data={'exact_body_returned': body_matches, 'orphan_manifest_consumed': not manifest.exists(),
                       'foreign_host_content_retained': host_wiring.foreign_host_content_survived(drive),
                       **inspected.receipt_evidence()},
        duration_ms=inspected.duration_ms,
    )
    return adopted_ok


#: Text that marks content setup installed: markdown sections, whole-file
#: ownership lines and JSON stamps. A removed installation leaves none of it.
_SETUP_OWNERSHIP_MARKERS = ('daecore-setup:', '_daecore_owned', '_daecore_setup_')


#: The model queue's lock files, which a purge keeps: a process that loaded a model holds them open
#: for its whole life, so removing one could split the queue.
_MODEL_QUEUE_LOCKS = frozenset({'model-execution-state.lock', 'model-execution.lock'})


#: The purge has already proved the daemon stopped; this only waits out exits.
_REMOVAL_QUIET_SEC = 120


# Asked of the installed product before the purge, so the record's location
# comes from the code that writes it rather than from a copy of its rules.
_UNINSTALL_RECORD_PATH = (
    'import json\n'
    'from daecore.daemon.uninstall_transaction import uninstall_journal_path\n'
    'print(json.dumps({"path": str(uninstall_journal_path())}))\n'
)


def _uninstall_record_path(drive) -> Path | None:
    # The active runtime is the code the uninstall command hands off to.
    probe = drive.probe_python(_UNINSTALL_RECORD_PATH, python=drive.active_runtime_python())
    try:
        path = json.loads(probe.stdout).get('path') if probe.ok else None
    except (ValueError, AttributeError):
        path = None
    if not isinstance(path, str) or not path:
        drive.retain_for_diagnosis(probe)
        return None
    return Path(path)


def _read_record(path: Path | None) -> dict:
    try:
        record = json.loads(path.read_text(encoding='utf-8')) if path is not None else {}
    except (OSError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def _files_with_setup_markers(root: Path, *, skip: Path | None) -> tuple[list[str], list[str]]:
    """``(marked, unreadable)`` paths under ``root``, relative to it.

    A file or directory that cannot be read cannot be shown free of setup
    content, so it counts against the removal as well. ``os.walk`` reports a
    directory it cannot list, where ``Path.rglob`` would pass over it silently.
    """
    marked, unreadable = [], []
    if not root.is_dir():
        return marked, unreadable
    for directory, subdirectories, files in os.walk(root, onerror=lambda error: unreadable.append(
            _relative(root, error.filename))):
        here = Path(directory)
        subdirectories[:] = [name for name in subdirectories
                             if skip is None or not (here / name).is_relative_to(skip)]
        for name in files:
            path = here / name
            try:
                text = path.read_bytes().decode('utf-8', 'ignore')
            except OSError:
                unreadable.append(_relative(root, path))
                continue
            if any(marker in text for marker in _SETUP_OWNERSHIP_MARKERS):
                marked.append(_relative(root, path))
    return sorted(marked), sorted(unreadable)


def _control_entries(control: Path) -> tuple[list[str], list[str]]:
    """``(entries, unreadable)`` under the control directory, relative to it.

    A directory that cannot be listed could hide a lock file, so it counts
    against the removal; ``Path.rglob`` would pass over it silently.
    """
    entries, unreadable = [], []
    for directory, subdirectories, files in os.walk(control, onerror=lambda error: unreadable.append(
            _relative(control, error.filename))):
        entries.extend(_relative(control, Path(directory) / name) for name in (*subdirectories, *files))
    return sorted(entries), sorted(unreadable)


def _relative(root: Path, path) -> str:
    return Path(path).relative_to(root).as_posix() if path else '<unnamed>'


def _set_aside(python_root: Path) -> list[str]:
    """Copies of the managed Python a purge moved aside to delete and then left behind."""
    try:
        siblings = list(python_root.parent.iterdir())
    except FileNotFoundError:
        return []
    return sorted(path.name for path in siblings if path.name.startswith(f'{python_root.name}-removing-'))


def exercise_full_removal(drive: runner.Runner, *, installer_python: Path) -> bool:
    """Remove everything as a user does, then prove nothing setup installed remains.

    ``uninstall --purge`` deletes the home with its memory, keys and models,
    unwires the hosts and stops the daemon, leaving only its per-user record of
    the purge, which keeps a stale launcher from starting a daemon again. The
    installer then removes the package, which product uninstall cannot do for
    itself. Synthetic user content in the host files must survive both.
    """
    purge_scenario, package_scenario, residue_scenario = profiles.FULL_REMOVAL_SCENARIOS
    box = drive.box
    host_wiring.plant_foreign_host_content(drive)
    record_path = _uninstall_record_path(drive)
    python_root = sandbox.managed_python_root(box)
    python_installed = python_root.is_dir()
    purged = drive.run('uninstall', '--purge', '--yes', '--confirm-purge', 'PURGE', timeout=600)
    record = _read_record(record_path)
    # The verifier's interpreter: a purge leaves no runtime, and the launcher holds no psutil.
    quiet = update_drills.await_quiet(drive, Path(sys.executable), seconds=_REMOVAL_QUIET_SEC)
    evidence = {
        'home_removed': not os.path.lexists(box.home),
        'mcp_unwired': host_wiring.codex_mcp_unwired(drive),
        'instructions_unwired': host_wiring.codex_instructions_unwired(drive),
        'foreign_host_content_retained': host_wiring.foreign_host_content_survived(drive),
        'purge_recorded': record.get('phase') == 'complete' and record.get('disposition') == 'purged',
        'daemon_stopped': not daemon_readiness.port_settles(box.port, expected=False),
        'sandbox_quiet': quiet['quiet'],
        'managed_python_removed': python_installed and not os.path.lexists(python_root) and not _set_aside(python_root),
    }
    purge_ok = purged.ok and all(evidence.values())
    if not purge_ok:
        drive.retain_for_diagnosis(purged)
    runner.check(
        drive, purge_scenario, purge_ok,
        passed='the purge removed the home, the host wiring and every process, and recorded itself',
        failed='the purge did not remove the installation completely',
        data={**evidence, 'processes': quiet['processes'], **purged.receipt_evidence()},
        duration_ms=purged.duration_ms,
    )
    if not purge_ok:
        for scenario in (package_scenario, residue_scenario):
            drive.receipt.open_claim(name=scenario, status=STATUS_NOT_RUN,
                                     reason='the purge did not remove the installation')
        return False

    removed = drive.uninstall_package(installer_python)
    # A POSIX launcher is a link into the tool environment: once that is gone,
    # following the link would report a leftover launcher as removed.
    package_evidence = {
        'launcher_removed': not os.path.lexists(box.daecore_exe),
        'mcp_launcher_removed': not os.path.lexists(box.mcp_exe),
        'tool_environment_removed': not os.path.lexists(box.venv_python.parent.parent),
    }
    package_ok = removed.ok and all(package_evidence.values())
    if not package_ok:
        drive.retain_for_diagnosis(removed)
    runner.check(
        drive, package_scenario, package_ok,
        passed=f'{box.installer} removed both launchers and the tool environment',
        failed=f'{box.installer} did not remove the package completely',
        data={**package_evidence, **removed.receipt_evidence()},
        duration_ms=removed.duration_ms,
    )

    control = record_path.parent if record_path is not None else None
    marked, unreadable = _files_with_setup_markers(box.profile, skip=control)
    entries, unreadable_control = _control_entries(control) if control else ([], [])
    # The purge removes the control directory's lock files, apart from the model queue's, and keeps its record.
    lock_files = [entry for entry in entries
                  if '/' not in entry and entry.endswith('.lock') and entry not in _MODEL_QUEUE_LOCKS]
    # Checked again because the installer ran after the purge's own check.
    user_content_kept = host_wiring.foreign_host_content_survived(drive)
    clean = (control is not None and not marked and not unreadable and not unreadable_control
             and not lock_files and user_content_kept and not os.path.lexists(box.home))
    runner.check(
        drive, residue_scenario, clean,
        passed='no host file carries setup content, user content is kept, the home and the released '
                 'lock files are gone; the control directory keeps the purge record',
        failed='setup content, a lock file or the home outlived the removal, a path could not be read, '
                 'or user content did not',
        data={'host_files_with_setup_content': marked, 'unreadable_host_paths': unreadable,
                       'lock_files_left': lock_files, 'foreign_host_content_retained': user_content_kept,
                       'control_directory_located': control is not None, 'control_entries': entries,
                       'unreadable_control_paths': unreadable_control},
    )
    return package_ok and clean
