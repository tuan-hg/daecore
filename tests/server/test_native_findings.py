"""Imports of agent memory overlap, so what health shows follows when each started, not when it finished."""
from __future__ import annotations

import pytest

from daecore.memory.native_import import SkippedItem
from daecore.server.watch.native_findings import NativeFindings


@pytest.fixture
def note(tmp_path):
    path = tmp_path / 'MEMORY.md'
    path.write_text('A note.', encoding='utf-8')
    return path


def test_an_import_that_started_before_a_full_sync_changes_none_of_its_failures(note):
    findings = NativeFindings()
    before, full, after = (findings.turn() for _ in range(3))
    findings.record_failures(('the disk is full',), full, full=True)
    findings.record_failures(('an older failure',), before, full=False)
    assert findings.failures() == (['the disk is full'], 1)
    findings.record_failures((), before, full=True)
    assert findings.failures() == (['the disk is full'], 1)
    findings.record_failures((f'{note}: locked',), after, full=False, file_outcomes={note: f'{note}: locked'})
    assert findings.failures() == (['the disk is full', f'{note}: locked'], 2)


def test_a_file_that_reads_again_clears_its_own_failure_only(note):
    findings, other = NativeFindings(), note.with_name('other.md')
    failed = {path: f'{path}: locked' for path in (note, other)}
    findings.record_failures(tuple(failed.values()), findings.turn(), full=True, file_outcomes=failed)
    findings.record_failures((), findings.turn(), full=False, file_outcomes={note: None})
    assert findings.failures() == ([failed[other]], 1)


def test_an_import_that_started_before_a_full_sync_changes_none_of_its_refusals(note):
    findings, refusal = NativeFindings(), SkippedItem(note, 'over the limit for one file')
    before, full, after = (findings.turn() for _ in range(3))
    findings.record_refusals((refusal,), None, full)
    findings.record_refusals((), {note}, before)
    findings.record_refusals((), None, before)
    assert findings.refusals() == [str(refusal)]
    findings.record_refusals((), {note}, after)
    assert findings.refusals() == []
