"""Installed update proof for process retention, scheduled retirement and disclosure."""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from installation_verifier.receipt import STATUS_FAILED, STATUS_PASSED

_PROBE = Path(__file__).with_name('storage_probe.py')
_TOKEN = 'retentaris'


class RehearsalError(RuntimeError):
    """A required installed observation was absent or contradicted the claim."""


def _require(condition, message):
    if not condition:
        raise RehearsalError(message)


def _script(function: str, **arguments) -> str:
    return (f"import json, runpy; probe = runpy.run_path({str(_PROBE)!r}); "
            f"print(json.dumps(probe[{function!r}](**{arguments!r})))")


def _candidate_python(drive):
    python = drive.active_runtime_python()
    _require(python is not None, 'the candidate runtime selector is unavailable')
    return python


def _probe(drive, operation, **arguments):
    python = _candidate_python(drive)
    outcome = drive.probe_python(_script(
        'probe', operation=operation, root=str(drive.box.root),
        home=str(drive.box.home), **arguments,
    ), python=python)
    try:
        result = json.loads(outcome.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        result = None
    if not outcome.ok or not isinstance(result, dict):
        drive.retain_for_diagnosis(outcome)
        raise RehearsalError(f'installed storage probe failed: {operation}')
    return result


class VolumeSamples:
    """Sample the containing volume, explicitly including concurrent host activity."""

    def __init__(self, root):
        self.root = root
        self.stopped = threading.Event()
        self.values = []
        self.error = None
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while True:
            try:
                self.values.append((time.monotonic(), shutil.disk_usage(self.root).free))
            except OSError as exc:
                self.error = type(exc).__name__
                return
            if self.stopped.wait(0.25):
                return

    def close(self):
        self.stopped.set()
        self.thread.join(timeout=5)
        _require(not self.thread.is_alive(), 'volume sampler did not stop')
        _require(self.values and self.error is None, 'volume sampling was incomplete')
        return {
            'scope': 'containing volume; includes concurrent host activity',
            'method': '250 ms samples, not a continuous or directory-attributed peak',
            'samples': len(self.values),
            'free_start': self.values[0][1], 'free_min': min(value for _, value in self.values),
            'free_end': self.values[-1][1],
            'max_sample_gap_ms': round(max((right[0] - left[0] for left, right in
                                           zip(self.values, self.values[1:], strict=False)), default=0) * 1000, 3),
        }


class HeldRuntime:
    def __init__(self, predecessor, directory, process, samples):
        self.predecessor = predecessor
        self.directory, self.process, self.samples = directory, process, samples
        info = predecessor.parent.parent.stat()
        self.identity = [info.st_dev, info.st_ino]
        self.released = False

    def wait_ready(self):
        deadline = time.monotonic() + 30
        ready = self.directory / 'ready.json'
        while not ready.exists() and self.process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        _require(ready.exists() and self.process.poll() is None, 'predecessor child did not become ready')
        data = json.loads(ready.read_text(encoding='utf-8'))
        root = self.predecessor.parent.parent.resolve()
        _require(data.get('pid') == self.process.pid and data.get('startup_pin') is True
                 and Path(data['prefix']).resolve() == root
                 and Path(data['module']).resolve().is_relative_to(root),
                 'predecessor child did not load and pin its installed runtime at startup')

    def release(self):
        if self.released:
            return
        _require(self.process.poll() is None, 'predecessor child exited before release')
        (self.directory / 'release').touch()
        try:
            code = self.process.wait(timeout=30)
        except subprocess.TimeoutExpired as exc:
            raise RehearsalError('predecessor child did not exit after release') from exc
        done = self.directory / 'done.json'
        _require(code == 0 and done.exists()
                 and json.loads(done.read_text(encoding='utf-8')).get('late_import') is True,
                 'predecessor child could not import after update and cleanup')
        self.released = True


@contextmanager
def predecessor_process(drive, predecessor):
    """The holder starts after rollback drills, and is reaped on every exit."""
    directory = drive.box.root / 'runtime-holder'
    directory.mkdir()
    samples = VolumeSamples(drive.box.root)
    samples.thread.start()
    try:
        with drive.background_python(
            _script('hold', directory=str(directory)), python=predecessor,
            stderr=directory / 'stderr.txt',
        ) as process:
            held = HeldRuntime(predecessor, directory, process, samples)
            held.wait_ready()
            yield held
    finally:
        samples.close()


def _restart_due(drive):
    stopped = drive.run('disable', timeout=120)
    _require(stopped.ok, 'sandbox daemon did not stop before scheduler fixture preparation')
    _probe(drive, 'due')
    started = drive.run('enable', timeout=180)
    _require(started.ok, 'sandbox daemon did not restart for scheduled cleanup')
    deadline = time.monotonic() + 120
    while True:
        # -v keeps the per-file list of retained files in the JSON result.
        outcome = drive.run('status', '--json', '-v', timeout=60)
        try:
            status = json.loads(outcome.stdout)
            resources = status['resources']
        except (ValueError, KeyError, TypeError):
            resources = {}
        if (outcome.ok and resources.get('disk', {}).get('state') == 'available'
                and resources.get('artifacts', {}).get('state') == 'available'):
            return resources
        if time.monotonic() >= deadline:
            drive.retain_for_diagnosis(outcome)
            raise RehearsalError('restart did not publish a complete fresh resource observation')
        time.sleep(1)


def _unsupported_row(resources, path):
    rows = [row for row in resources['artifacts']['items'] if Path(row['path']) == path]
    _require(len(rows) == 1 and rows[0]['compatibility'] == 'unsupported'
             and rows[0]['cleanup'] == 'protected' and rows[0]['blockers'],
             'status did not disclose and protect the unsupported checkpoint')
    return rows[0]


def exercise(drive, held, *, read_state, state_problems, state_evidence, read_memory) -> bool:
    """Cross the installed scheduler boundary, preserving a later accepted write."""
    root = held.predecessor.parent.parent
    _require(held.process.poll() is None, 'predecessor child exited during update')
    _require(_probe(drive, 'gate', predecessor=str(root))['exclusive'] is False,
             'the running predecessor did not exclude retirement')
    accepted = drive.run('remember', f'{_TOKEN} marker accepted after update reopening.', '--json')
    _require(accepted.ok, 'candidate refused the post-reopening memory')
    _answer, readable, _evidence = read_memory(drive, token=_TOKEN)
    _require(readable, 'post-reopening memory was not publicly readable before cleanup')

    checkpoint = drive.box.root / 'storage-backup'
    backup = drive.run('memory', 'backup', str(checkpoint), '--json', timeout=180)
    _require(backup.ok, 'public backup creation failed')
    fixture = _probe(drive, 'unsupported', checkpoint=str(checkpoint))
    unsupported = Path(fixture['path'])
    refusal = drive.run('memory', 'restore', str(unsupported), '--dry-run', '--json', accept=(1,))
    try:
        refused = json.loads(refusal.stdout)
    except ValueError:
        refused = {}
    _require(refusal.accepted and not refusal.ok and refused.get('ok') is False
             and "this version cannot read the backup's format" in refused.get('detail', ''),
             'restore did not specifically refuse the unsupported checkpoint format')

    before_probe, before_state = read_state(drive, python=_candidate_python(drive), verify_vectors=False)
    _require(before_state is not None, 'accepted state could not be read before cleanup')
    retained = _restart_due(drive)
    _require(held.process.poll() is None and root.is_dir(), 'scheduled cleanup removed an active runtime')
    before_locations = _probe(drive, 'retirement', predecessor=str(root), identity=held.identity)
    _require(str(root) in before_locations['locations'], 'the retained runtime changed identity')
    _unsupported_row(retained, unsupported)
    _require(_probe(drive, 'checkpoint', checkpoint=str(unsupported))['digest'] == fixture['digest'],
             'scheduled cleanup changed the unsupported checkpoint')

    # Stop the worker before dropping the holder, so the positive gate probe
    # cannot race a legitimate scheduled retirement of the old directory.
    _require(drive.run('disable', timeout=120).ok, 'daemon did not stop before holder release')
    held.release()
    _require(_probe(drive, 'gate', predecessor=str(root))['exclusive'] is True,
             'retirement remained blocked after the predecessor exited')
    passes = 0
    while passes < 8:
        passes += 1
        retired = _restart_due(drive)
        locations = _probe(drive, 'retirement', predecessor=str(root), identity=held.identity)
        if locations['physically_absent']:
            break
    _require(locations['physically_absent'] and not root.exists(),
             'scheduled cleanup did not physically remove the released runtime')
    row = _unsupported_row(retired, unsupported)
    _require(_probe(drive, 'checkpoint', checkpoint=str(unsupported))['digest'] == fixture['digest'],
             'retirement changed the unsupported checkpoint')
    verbose = drive.run('status', '-v', timeout=60)
    _require(verbose.ok and 'unsupported format' in verbose.stdout.casefold(),
             'verbose status did not explain the unsupported retained artifact')

    after_probe, after_state = read_state(drive, python=_candidate_python(drive), probe_models=True)
    problems = state_problems(before_state, after_state)
    _require(not problems, 'scheduled cleanup changed accepted state: ' + '; '.join(problems))
    answer, readable, evidence = read_memory(drive, token=_TOKEN)
    _require(readable, 'post-reopening memory was lost during cleanup')
    volume = held.samples.close()
    drive.record(
        'candidate_storage_retirement', status=STATUS_PASSED,
        detail='scheduled cleanup retained the live predecessor, retired it after exit, and preserved later memory and unsupported backup bytes',
        data={
            'predecessor_directory_identity': held.identity, 'retirement_passes': passes,
            'startup_pin': True, 'late_import': True, 'physical_retirement': locations,
            'unsupported_fixture': {'digest': fixture['digest'], 'refusal': refusal.receipt_evidence(),
                                    'observation': row},
            'resources_with_holder': retained, 'resources_after_retirement': retired,
            'volume_samples': volume, 'accepted_state_before': state_evidence(before_state),
            'accepted_state_after': state_evidence(after_state), 'memory_readback': evidence,
            'probes': [item.receipt_evidence() for item in (before_probe, after_probe, answer, verbose)],
        },
    )
    return True


def record_failure(drive, exc):
    drive.record('candidate_storage_retirement', status=STATUS_FAILED,
                 detail=f'installed storage rehearsal failed: {exc}')
