"""Crash publication and process-identity recovery through the queue interface."""
from __future__ import annotations

import json
import mmap
import os
import struct
import time
import zlib

import psutil
import pytest

from daecore.inference.execution import MODEL_SCHEDULER
from daecore.lifecycle_gate import lifecycle_control_dir


def publish_queue_record(state, *, torn=False):
    """Simulate a publisher dying during the documented two-slot commit."""
    header = struct.Struct('<QII')
    path = lifecycle_control_dir() / 'model-execution.state'
    with path.open('r+b') as stream, mmap.mmap(stream.fileno(), 0) as mapping:
        slot_bytes = len(mapping) // 2
        sequence, slot = max((header.unpack_from(mapping, slot * slot_bytes)[0], slot) for slot in range(2))
        body = json.dumps(state, separators=(',', ':')).encode()
        offset = (1 - slot) * slot_bytes
        mapping[offset + header.size:offset + header.size + len(body)] = body
        checksum = zlib.crc32(body) ^ int(torn)
        mapping[offset:offset + header.size] = header.pack(sequence + 1, len(body), checksum)


def test_torn_publication_preserves_the_last_complete_queue_record():
    before = MODEL_SCHEDULER.snapshot()
    publish_queue_record(dict(before, burst=4), torn=True)
    assert MODEL_SCHEDULER.snapshot() == before
    with MODEL_SCHEDULER.hold():
        assert MODEL_SCHEDULER.snapshot()['active']['phase'] == 'running'
    assert MODEL_SCHEDULER.snapshot()['active'] is None


def test_first_publisher_can_die_before_any_header_is_committed():
    directory = lifecycle_control_dir()
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'model-execution.state').write_bytes(bytes(1024 * 1024))
    initial = {'schema': 1, 'burst': 0, 'active': None, 'waiting': []}
    publish_queue_record(dict(initial, burst=4), torn=True)
    assert MODEL_SCHEDULER.snapshot() == initial
    with MODEL_SCHEDULER.hold():
        assert MODEL_SCHEDULER.snapshot()['active']['phase'] == 'running'


def test_unknown_queue_schema_is_not_silently_reset():
    before = MODEL_SCHEDULER.snapshot()
    publish_queue_record(dict(before, schema=999))
    with pytest.raises(RuntimeError, match='Invalid native execution queue'):
        MODEL_SCHEDULER.snapshot()


def test_reused_pid_is_pruned_but_elapsed_time_cannot_expire_a_live_owner():
    with MODEL_SCHEDULER.hold():
        before = MODEL_SCHEDULER.snapshot()
        template = dict(before['active'], executor=None, phase='waiting', deadline=time.perf_counter() - 1000)
        live = dict(template, id='a' * 32)
        reused = dict(template, id='b' * 32, owner=[os.getpid(), psutil.Process().create_time() - 1])
        publish_queue_record(dict(before, waiting=[reused, live]))
        assert MODEL_SCHEDULER.snapshot()['waiting'] == [live]
        publish_queue_record(before)


def test_completed_history_has_fixed_file_count_and_size():
    MODEL_SCHEDULER.snapshot()
    before = {path.name: path.stat().st_size for path in lifecycle_control_dir().glob('model-execution*')}
    for _ in range(100):
        with MODEL_SCHEDULER.hold():
            pass
    assert MODEL_SCHEDULER.snapshot()['active'] is None
    assert MODEL_SCHEDULER.snapshot()['waiting'] == []
    assert {path.name: path.stat().st_size for path in lifecycle_control_dir().glob('model-execution*')} == before
    assert len(before) == 3
