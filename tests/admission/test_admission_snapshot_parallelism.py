from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.admission import cascade, snapshot
from daecore.admission.discovery import discover_candidates_with_report
from daecore.admission.prototypes import RELEASE_BANDS
from tests.admission._support import _AbstainingStudent


def test_snapshot_capture_parallelizes_without_reordering(tmp_path, monkeypatch):
    from daecore import source_capture

    names = [f"{index:02d}.md" for index in range(40)]
    for name in names:
        (tmp_path / name).write_text(
            f"# {name}\n\nKeep inspection records for three years.\n", encoding="utf-8",
        )
    thread_ids: set[int] = set()
    lock = threading.Lock()
    real_open = source_capture.open_checked_regular

    def recording_open(self, **kwargs):
        # Snapshot capture reads each candidate once in binary mode.
        if self.name in names:
            with lock:
                thread_ids.add(threading.get_ident())
            time.sleep(0.002)
        return real_open(self, **kwargs)

    monkeypatch.setattr(source_capture, 'open_checked_regular', recording_open)
    monkeypatch.setattr(snapshot, "available_cpu_count", lambda: 12)

    report = cascade.classify_workspace(
        tmp_path, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )

    discovered, _excluded, _report = discover_candidates_with_report(tmp_path)
    assert [item.rel_path for item in report.discovery_inventory.candidates] == [
        candidate.rel_path for candidate in discovered
    ]
    assert len(thread_ids) > 1
    assert report.discovery_inventory.complete is True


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

    monkeypatch.setattr(snapshot, "available_cpu_count", lambda: available_cpus)
    monkeypatch.setattr(snapshot, "ThreadPoolExecutor", capture_pool)
    report = cascade.classify_workspace(
        tmp_path, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
    )

    assert configured_workers == ([] if expected_workers is None else [expected_workers])
    assert report.discovery_inventory.complete is True
    assert {verdict.rel_path for verdict in report.admitted} == names


def test_snapshot_submission_is_bounded_for_large_candidate_sets(tmp_path, monkeypatch):
    for index in range(600):
        (tmp_path / f"note-{index:03d}.md").write_text(
            "An ordinary note about source control.\n", encoding="utf-8",
        )
    windows = []

    class RecordingPool(ThreadPoolExecutor):
        def map(self, fn, *iterables, **kwargs):
            (window,) = (tuple(iterable) for iterable in iterables)
            windows.append(len(window))
            return super().map(fn, window, **kwargs)

    monkeypatch.setattr(snapshot, "ThreadPoolExecutor", RecordingPool)
    monkeypatch.setattr(snapshot, "available_cpu_count", lambda: 4)

    report = cascade.classify_workspace(
        tmp_path, student_model=_AbstainingStudent(), bands=RELEASE_BANDS,
        reuse_decisions=False,
    )

    assert windows == [256, 256, 88]
    assert len(report.admitted) == 600
