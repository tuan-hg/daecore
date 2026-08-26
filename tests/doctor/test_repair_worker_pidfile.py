"""Doctor repair worker availability uses the canonical pidfile contract."""
from __future__ import annotations

import time

from daecore.daemon.pidfile import running_record, write_pidfile
from daecore.doctor.repair.session import _worker_available


def test_worker_availability_reads_the_shared_pidfile_contract(tmp_path):
    now = time.time()
    write_pidfile(tmp_path / 'daemon.pid', running_record(
        pid=4242,
        host='127.0.0.1',
        port=7424,
        started_at=now,
        tool_timeout_sec=30.0,
        version='test',
        runtime_fingerprint='test-fingerprint',
        python_executable='python',
        config=None,
        attach_token='test-token',
    ))
    (tmp_path / 'daemon.last_seen').write_text(str(now), encoding='utf-8')

    assert _worker_available(tmp_path, now=now + 1.0) is True


def test_incomplete_current_pidfile_is_not_a_background_worker(tmp_path):
    now = time.time()
    write_pidfile(tmp_path / 'daemon.pid', {
        'schema': 2,
        'state': 'running',
        'pid': 4242,
        'host': '127.0.0.1',
        'port': 7424,
    })
    (tmp_path / 'daemon.last_seen').write_text(str(now), encoding='utf-8')

    assert _worker_available(tmp_path, now=now + 1.0) is False
