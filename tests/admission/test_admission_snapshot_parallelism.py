from __future__ import annotations

import hashlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from daecore.admission import cascade
from daecore.admission.discovery import Candidate
from daecore.admission.prototypes import RELEASE_BANDS
from tests.admission._support import _AbstainingStudent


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
    monkeypatch.setattr(cascade, "available_cpu_count", lambda: 12)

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


@pytest.mark.parametrize(
    ("file_count", "available_cpus", "expected_workers"),
    [(3, 2, None), (40, 2, 2), (40, 64, 8)],
)
def test_snapshot_workers_respect_the_process_cpu_allocation(
    tmp_path, monkeypatch, file_count, available_cpus, expected_workers,
):
    names = {f"policy-{index}.md" for index in range(file_count)}
    for name in names:
        (tmp_path / name).write_text(
            f"# {name}\n\nKeep inspection records for three years.\n", encoding="utf-8",
        )
    configured_workers = []

    def capture_pool(*args, **kwargs):
        configured_workers.append(kwargs["max_workers"])
        return ThreadPoolExecutor(*args, **kwargs)

    monkeypatch.setattr(cascade, "available_cpu_count", lambda: available_cpus)
    monkeypatch.setattr(cascade, "ThreadPoolExecutor", capture_pool)
    report = cascade.classify_workspace(
        tmp_path, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )

    assert configured_workers == ([] if expected_workers is None else [expected_workers])
    assert report.discovery_inventory.complete is True
    assert {verdict.rel_path for verdict in report.admitted} == names


def test_snapshot_submission_is_bounded_for_large_candidate_sets(tmp_path):
    candidates = [
        Candidate(tmp_path / f"{index}.md", f"{index}.md", 1)
        for index in range(600)
    ]

    windows = list(cascade._snapshot_job_windows(candidates, None))

    assert [len(window) for window in windows] == [256, 256, 88]
