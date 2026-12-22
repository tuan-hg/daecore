"""Imports of agent memory overlap, so what health shows follows when each started, not when it finished."""
from __future__ import annotations

import pytest

from daecore.memory.native_import import ImportProblem
from daecore.server.watch.native_findings import NativeFindings
from tests._helpers.native_import import refused


@pytest.fixture
def note(tmp_path):
    path = tmp_path / 'MEMORY.md'
    path.write_text('A note.', encoding='utf-8')
    return path


def test_an_import_that_started_before_a_full_sync_changes_none_of_its_failures(note):
    findings = NativeFindings()
    before, full, after = (findings.turn() for _ in range(3))
    findings.record_failures((ImportProblem('the disk is full'),), full, full=True)
    findings.record_failures((ImportProblem('an older failure'),), before, full=False)
    assert findings.failures() == (['the disk is full'], 1)
    findings.record_failures((), before, full=True)
    assert findings.failures() == (['the disk is full'], 1)
    findings.record_failures((ImportProblem('locked', path=note),), after, full=False)
    assert findings.failures() == (['the disk is full', f'{note}: locked'], 2)


def test_a_file_that_reads_again_clears_its_own_failure_only(note):
    findings, other = NativeFindings(), note.with_name('other.md')
    findings.record_failures([ImportProblem('locked', path=path) for path in (note, other)], findings.turn(), full=True)
    findings.record_failures((), findings.turn(), full=False, cleared={note})
    assert findings.failures() == ([f'{other}: locked'], 1)


def test_a_folder_read_by_a_later_change_clears_its_failure_before_the_next_full_sync(note):
    findings, folder = NativeFindings(), note.parent
    older = findings.turn()
    findings.record_failures((ImportProblem('unreadable', path=folder, folder=True),), findings.turn(), full=True)
    findings.record_failures((), findings.turn(), full=False, cleared={folder})
    assert findings.failures() == ([], 0)
    # An import that started before the folder was read cannot bring the failure back.
    findings.record_failures((ImportProblem('unreadable', path=folder, folder=True),), older, full=False)
    assert findings.failures() == ([], 0)


def test_an_import_that_started_before_a_full_sync_changes_none_of_its_refusals(note):
    findings, refusal = NativeFindings(), refused(note, 'over the limit for one file')
    before, full, after = (findings.turn() for _ in range(3))
    findings.record_refusals((refusal,), None, full)
    findings.record_refusals((), {note}, before)
    findings.record_refusals((), None, before)
    assert findings.refusals() == [str(refusal)]
    findings.record_refusals((), {note}, after)
    assert findings.refusals() == []
