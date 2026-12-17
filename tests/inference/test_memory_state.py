"""Shared memory evidence survives process boundaries and torn publications."""
import json
import mmap
import os
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import psutil
import pytest

from daecore.inference.hardware import CUDA_PROVIDER
from daecore.inference.memory_budget import MEMORY_BUDGET, DeviceMemory
from daecore.lifecycle_gate import lifecycle_control_dir, process_start_mark
from daecore.subprocesses import no_window_kwargs
from tests._helpers.processes import correct_wall_clock, kill_process_tree, publish_service


def publish(state, *, torn=False):
    header = struct.Struct('<QII')
    path = lifecycle_control_dir() / 'model-memory.state'
    with path.open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as mapping:
        slot_bytes = (4 << 20) // 2
        sequence, slot = max((header.unpack_from(mapping, slot * slot_bytes)[0], slot) for slot in range(2))
        body = json.dumps(state, separators=(',', ':')).encode()
        offset = (1 - slot) * slot_bytes
        mapping[offset + header.size:offset + header.size + len(body)] = body
        mapping[offset:offset + header.size] = header.pack(sequence + 1, len(body), zlib.crc32(body) ^ int(torn))


def test_torn_publication_retains_last_complete_memory_record():
    before = MEMORY_BUDGET.snapshot()
    publish(dict(before, schema=999), torn=True)
    assert MEMORY_BUDGET.snapshot() == before
    assert (lifecycle_control_dir() / 'model-memory.state').stat().st_size == (4 << 20) + 8 + 128 * 2048


def test_first_memory_publisher_may_die_before_committing_a_header():
    directory = lifecycle_control_dir()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'model-memory.state').write_bytes(bytes((4 << 20) + 8 + 128 * 2048))
    publish({'schema': 999}, torn=True)
    assert MEMORY_BUDGET.snapshot() == {'schema': 1, 'devices': {}, 'estimates': {}}


def test_unknown_memory_schema_is_not_reset_over_possible_live_allocations():
    state = MEMORY_BUDGET.snapshot()
    publish(dict(state, schema=999))
    with pytest.raises(RuntimeError, match='Invalid model memory journal'):
        MEMORY_BUDGET.snapshot()


def test_reused_pid_does_not_keep_a_dead_footprint():
    state = MEMORY_BUDGET.snapshot()
    state['devices']['vram:test'] = {'owners': {'old': {
        'identity': [os.getpid(), psutil.Process().create_time() - 1],
        'used': 1000, 'models': {}, 'observed': 0}}, 'peaks': [], 'unknown_until': 0}
    publish(state)
    assert MEMORY_BUDGET.snapshot()['devices'] == {}


@pytest.mark.parametrize('record', ['footprint', 'estimate'])
@pytest.mark.skipif(sys.platform != 'linux', reason='only Linux derives a start time from the boot time')
def test_a_clock_correction_keeps_another_living_process_records(record, tmp_path, monkeypatch):
    other = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], stdin=subprocess.PIPE)
    try:
        identity = [other.pid, process_start_mark(psutil.Process(other.pid))]
        state = MEMORY_BUDGET.snapshot()
        if record == 'footprint':
            state['devices']['vram:test'] = {'owners': {'other': {
                'identity': identity, 'used': 1000, 'models': {}, 'observed': 0}}, 'peaks': [], 'unknown_until': 0}
        else:
            state['estimates']['test'] = {'bytes': 1000, 'at': time.time(), 'identity': identity}
        publish(state)
        correct_wall_clock(tmp_path, monkeypatch, os.getpid(), other.pid)
        kept = MEMORY_BUDGET.snapshot()
        assert 'vram:test' in kept['devices'] if record == 'footprint' else 'test' in kept['estimates']
    finally:
        other.stdin.close()
        other.wait(timeout=10)


def test_status_finds_the_gpu_memory_its_own_service_recorded(tmp_path):
    from daecore.status.process_memory import measure_process_memory

    state = MEMORY_BUDGET.snapshot()
    state['devices']['vram:test'] = {'owners': {'service': {
        'identity': [os.getpid(), process_start_mark(psutil.Process())],
        'used': 1000, 'models': {}, 'observed': 0}}, 'peaks': [], 'unknown_until': 0, 'total': 8000}
    publish(state)
    publish_service()
    memory = measure_process_memory(os.getpid(), tmp_path)
    assert memory['gpu'] == {'used_bytes': 1000, 'total_bytes': 8000}


def test_status_reads_what_named_processes_recorded_without_changing_the_journal():
    from daecore.inference.memory_budget import recorded_gpu_use

    state = MEMORY_BUDGET.snapshot()
    me = [os.getpid(), process_start_mark(psutil.Process())]
    stranger = [os.getpid(), 'another process']

    def owner(identity, used):
        return {'identity': identity, 'used': used, 'models': {}, 'observed': 0}

    state['devices']['vram:test'] = {'owners': {'me': owner(me, 1000), 'stranger': owner(stranger, 7000)},
                                     'peaks': [], 'unknown_until': 0, 'total': 8000}
    state['devices']['ram:system RAM'] = {'owners': {'me': owner(me, 50)}, 'peaks': [], 'unknown_until': 0}
    publish(state)
    path = lifecycle_control_dir() / 'model-memory.state'
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert recorded_gpu_use([tuple(me)]) == {'used_bytes': 1000, 'total_bytes': 8000}
    assert recorded_gpu_use([(os.getpid(), 1.0)]) is None
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    # A torn write keeps the last complete record; an unmeasured process makes the total unknown.
    publish(dict(state, schema=999), torn=True)
    assert recorded_gpu_use([tuple(me)]) == {'used_bytes': 1000, 'total_bytes': 8000}
    state['devices']['vram:test']['owners']['stranger']['used'] = None
    publish(state)
    assert recorded_gpu_use([tuple(me), tuple(stranger)]) == {'used_bytes': None, 'total_bytes': 8000}


def test_status_reads_a_journal_not_yet_sized_as_no_record_and_a_short_one_as_damaged():
    from daecore.inference.memory_budget import recorded_gpu_use

    directory = lifecycle_control_dir()
    directory.mkdir(parents=True, exist_ok=True)
    me = [(os.getpid(), psutil.Process().create_time())]
    # A starting worker creates the journal before sizing it.
    (directory / 'model-memory.state').write_bytes(b'')
    assert recorded_gpu_use(me) is None
    (directory / 'model-memory.state').write_bytes(bytes(100))
    with pytest.raises(RuntimeError, match='Invalid model memory journal size'):
        recorded_gpu_use(me)


def test_two_processes_share_footprints_and_dead_owners_are_pruned(tmp_path):
    children = []
    try:
        for label, own in [('daemon', 1000), ('build', 2000)]:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name('_memory_process.py')),
                                     str(tmp_path), label, str(own)], stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, **no_window_kwargs())
            children.append(proc)
            until = time.monotonic() + 10
            ready = tmp_path / (label + '.ready')
            while not ready.exists() and proc.poll() is None and time.monotonic() < until:
                time.sleep(.005)
            assert ready.exists(), proc.communicate(timeout=2)[1].decode(errors='replace')
        state = MEMORY_BUDGET.snapshot()
        owners = state['devices']['vram:shared-adapter']['owners']
        assert sorted(row['used'] for row in owners.values()) == [1000, 2000]
        assert len({tuple(row['identity']) for row in owners.values()}) == 2
        sample = DeviceMemory(CUDA_PROVIDER, 'shared-adapter', 10000, 6000, None, 0, ('fake',))
        capacity = MEMORY_BUDGET.observe(CUDA_PROVIDER, reading=sample)
        assert capacity.daecore_bytes == 3000
        assert capacity.external_now_bytes == 3000
        # The earlier external high stays reserved; a new owner cannot rewrite history.
        assert capacity.external_peak_bytes >= 3000
        for label, proc in zip(('daemon', 'build'), children, strict=False):
            (tmp_path / (label + '.release')).touch()
            assert proc.wait(timeout=10) == 0
        remaining = MEMORY_BUDGET.snapshot()['devices']['vram:shared-adapter']['owners']
        assert len(remaining) == 1
        assert next(iter(remaining.values()))['identity'][0] == os.getpid()
        assert not next(iter(remaining.values()))['models']
    finally:
        for proc in children:
            if proc.poll() is None:
                # On Windows the venv launcher can parent the actual Python process.
                for child in psutil.Process(proc.pid).children(recursive=True):
                    child.kill()
                proc.kill()
            proc.wait(timeout=5)
            proc.stdout.close()
            proc.stderr.close()


@pytest.mark.parametrize('readable', [True, False], ids=['measured', 'unreadable'])
def test_an_exited_process_stops_counting_as_outside_use(tmp_path, monkeypatch, readable):
    from daecore.inference import memory_budget
    from daecore.inference.hardware import CPU_PROVIDER

    def ram(used, own=500):
        return DeviceMemory(CPU_PROVIDER, 'shared-adapter', 10000, used, None, own, ('fake',))

    # Outside use measured while this process was alone is kept for the whole window.
    MEMORY_BUDGET.observe(CPU_PROVIDER, reading=ram(3500))
    proc = subprocess.Popen([sys.executable, str(Path(__file__).with_name('_memory_process.py')),
                             str(tmp_path), 'worker', '4000', 'ram'], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, **no_window_kwargs())
    try:
        ready = tmp_path / 'worker.ready'
        until = time.monotonic() + 10
        while not ready.exists() and proc.poll() is None and time.monotonic() < until:
            time.sleep(.005)
        assert ready.exists(), proc.communicate(timeout=2)[1].decode(errors='replace')
        worker = json.loads(ready.read_text())['pid']
        # macOS does not tell an ordinary account another process's private
        # memory, so the worker's 4000 bytes can only be charged as outside use.
        real = memory_budget.private_resident_bytes
        monkeypatch.setattr(memory_budget, 'private_resident_bytes',
                            lambda pid=None: (4000 if readable else None) if pid == worker else real(pid))
        alive = MEMORY_BUDGET.observe(CPU_PROVIDER, reading=ram(6500))
        assert (alive.daecore_bytes, alive.external_now_bytes) == ((4500, 2000) if readable else (500, 6000))
        (tmp_path / 'worker.release').touch()
        assert proc.wait(timeout=10) == 0
    finally:
        if proc.poll() is None:
            kill_process_tree(proc)
        proc.stdout.close()
        proc.stderr.close()
    after = MEMORY_BUDGET.observe(CPU_PROVIDER, reading=ram(2500))
    assert (after.external_now_bytes, after.external_peak_bytes, after.available_bytes) == (2000, 3000, 6500)


def test_a_peak_naming_an_exited_process_stops_counting_on_every_device():
    # A GPU reading without per-process figures names its own observer, so
    # that observer's exit ends its samples the same way.
    state = MEMORY_BUDGET.snapshot()
    now = time.perf_counter_ns()

    def owner(identity):
        return {'identity': identity, 'used': None, 'models': {}, 'observed': 0}

    for key in ('ram:system', 'vram:device'):
        state['devices'][key] = {
            'owners': {'me': owner([os.getpid(), process_start_mark(psutil.Process())]),
                       'gone': owner([os.getpid(), 'another process'])},
            # A sample written before samples named anyone keeps counting.
            'peaks': [[now, 3000], [now, 6000, ['gone', 'me']], [now, 5000, ['me']]],
            'unknown_until': 0}
    publish(state)
    kept = MEMORY_BUDGET.snapshot()['devices']
    assert {key: device['peaks'] for key, device in kept.items()} == {
        key: [[now, 3000], [now, 5000, ['me']]] for key in ('ram:system', 'vram:device')}


def test_unverifiable_identity_loses_credit_on_every_device(monkeypatch):
    from copy import deepcopy
    state = MEMORY_BUDGET.snapshot()
    owner = {'identity': [99999999, 1.], 'used': 1000, 'models': {}, 'observed': 0}
    state['estimates']['owner'] = {'bytes': 1000, 'at': time.time(), 'identity': owner['identity']}
    state['estimates']['other'] = {'bytes': 2000, 'at': time.time(), 'identity': [99999998, 1.]}
    for key in ('ram:system', 'vram:device'):
        state['devices'][key] = {'owners': {'unverifiable': deepcopy(owner)}, 'peaks': [], 'unknown_until': 0}
    publish(state)
    original = psutil.Process
    def process(pid=None):
        if pid in (99999999, 99999998):
            raise psutil.AccessDenied(pid)
        return original(pid)
    monkeypatch.setattr(psutil, 'Process', process)
    result = MEMORY_BUDGET.snapshot()
    assert len(result['devices']) == 2  # lack of access is not proof of death
    assert all(row['used'] is None for device in result['devices'].values() for row in device['owners'].values())
    assert result['estimates'] == state['estimates']


def test_background_admissions_are_retained_and_bounded_without_profile_logging():
    from daecore.inference.memory_budget import MEMORY_BUDGET
    from tests._helpers.memory_capacity import capacity
    for index in range(140):
        capacity(index).admit(0)
    receipts = MEMORY_BUDGET.admissions()
    assert len(receipts) == 128
    assert [row['sequence'] for row in receipts] == list(range(13, 141))
    assert [row['available_bytes'] for row in receipts] == list(range(12, 140))
    assert all(row['executor'][0] == os.getpid() for row in receipts)


def test_request_profile_can_correlate_its_admission_to_the_shared_receipt():
    from daecore.inference.execution import inference_request
    from tests._helpers.memory_capacity import capacity
    with inference_request(deadline=None) as request:
        capacity(1234).admit(123)
        receipt = MEMORY_BUDGET.admissions()[-1]
        assert request.memory_decisions[-1] == receipt
    assert receipt['required_bytes'] == 123


@pytest.mark.parametrize('label', ['a', '\u2318', '\x00'])
def test_long_admission_labels_keep_numerical_evidence_and_request_correlation(label):
    from dataclasses import replace

    from daecore.inference.execution import inference_request
    from tests._helpers.memory_capacity import capacity
    with inference_request(deadline=None) as request:
        replace(capacity(1234), adapter=label * 4000, sources=(label * 4000,) * 4).admit(123)
        receipt = MEMORY_BUDGET.admissions()[-1]
        assert request.memory_decisions[-1] == receipt
    assert receipt['required_bytes'] == 123
    assert receipt['available_bytes'] == 1234
    assert len(json.dumps(receipt['adapter']).encode()) <= 128
    assert receipt['labels_truncated'] is True


def test_torn_admission_does_not_hide_previous_receipts_or_reuse_its_sequence():
    from tests._helpers.memory_capacity import capacity
    capacity(1).admit(0)
    capacity(2).admit(0)
    path = lifecycle_control_dir() / 'model-memory.state'
    with path.open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as mapping:
        header = struct.Struct('<QII')
        offset = (4 << 20) + 8 + 2 * 2048
        sequence, length, checksum = header.unpack_from(mapping, offset)
        mapping[offset:offset + header.size] = header.pack(sequence, length, checksum ^ 1)
    assert [row['sequence'] for row in MEMORY_BUDGET.admissions()] == [1]
    capacity(3).admit(0)
    assert [row['sequence'] for row in MEMORY_BUDGET.admissions()] == [1, 3]
