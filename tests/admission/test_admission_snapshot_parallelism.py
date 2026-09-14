from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import replace

from daecore.admission import cascade
from daecore.admission.discovery import Candidate


def test_snapshot_capture_parallelizes_without_reordering(tmp_path, monkeypatch):
    candidates = [
        Candidate(tmp_path / f"{index}.md", f"{index}.md", 1)
        for index in range(40)
    ]
    thread_ids: set[int] = set()
    lock = threading.Lock()

    def _capture(candidate, _destination):
        with lock:
            thread_ids.add(threading.get_ident())
        time.sleep(0.002)
        return replace(
            candidate,
            snapshot_sha256=hashlib.sha256(candidate.rel_path.encode()).hexdigest(),
            snapshot_sniff_sample="sample",
            snapshot_admission_sample="sample",
        )

    monkeypatch.setattr(cascade, "_snapshot_candidate", _capture)
    monkeypatch.setattr(cascade.os, "cpu_count", lambda: 12)

    snapshots, inventory, _rules, store = cascade._snapshot_admission_inputs(
        tmp_path,
        candidates,
        capture_content_snapshot=False,
    )

    assert [candidate.rel_path for candidate in snapshots] == [
        candidate.rel_path for candidate in candidates
    ]
    assert len(thread_ids) > 1
    assert inventory.complete is True
    assert store is None


def test_snapshot_submission_is_bounded_for_large_candidate_sets(tmp_path):
    candidates = [
        Candidate(tmp_path / f"{index}.md", f"{index}.md", 1)
        for index in range(600)
    ]

    windows = list(cascade._snapshot_job_windows(candidates, None))

    assert [len(window) for window in windows] == [256, 256, 88]
