"""A workspace's result line says what the build did to its files, counted by why each was due."""
from __future__ import annotations

import io

from daecore import term
from daecore.retrieval.build.workspace_progress import WorkspaceProgress
from daecore.retrieval.ledger_comparison import SweepResult


def _settled(due: dict[str, str], outcomes: dict[str, str], files: int, *, stream=None):
    watch = WorkspaceProgress('Handbook', 1, 2, 'C:/work/handbook', stream=stream or io.StringIO())
    for index in range(1, files + 1):
        watch.compare(index, files, f'docs/{index}.md')
    watch.looked(SweepResult(due, {}, {}, True))
    watch.reads(len(outcomes))
    for key, outcome in outcomes.items():
        watch.turn(key)
        watch.turned(key, outcome)
    return watch


def _result(due: dict[str, str], outcomes: dict[str, str], files: int) -> str:
    with _settled(due, outcomes, files) as watch:
        return watch.result()


def _line(*parts: str, stream=None) -> str:
    return f' {term.glyph("·", stream or io.StringIO())} '.join(parts)


def test_each_kind_of_change_is_counted_once_and_unchanged_text_is_not():
    due = {'a': 'new', 'b': 'changed', 'c': 'reader', 'd': 'gone', 'e': 'changed', 'f': 'changed', 'g': 'local'}
    outcomes = {'a': 'indexed', 'b': 'indexed', 'c': 'indexed', 'd': 'withdrawn', 'e': 'reused', 'f': 'attempt',
                'g': 'left_out'}

    assert _result(due, outcomes, 6) == _line('6 files', '1 new', '1 changed', '1 reindexed', '1 removed', '1 left out',
                                              '1 could not be read')


def test_a_file_queued_without_a_reason_this_look_counts_as_changed():
    assert _result({}, {'docs/1.md': 'indexed'}, 3) == _line('3 files', '1 changed')


def test_files_all_new_to_the_index_read_as_indexed_even_when_their_text_was_reused():
    due = {f'docs/{index}.md': 'new' for index in range(1, 5)}
    outcomes = {key: 'reused' if key.endswith('4.md') else 'indexed' for key in due}

    assert _result(due, outcomes, 4) == '4 files indexed'


def test_a_workspace_nothing_changed_in_says_so():
    assert _result({}, {}, 1024) == _line('1,024 files', 'no changes')


def test_finishing_leaves_one_result_line_and_no_phase_rows():
    stream = io.StringIO()
    with _settled({'docs/1.md': 'changed'}, {'docs/1.md': 'indexed'}, 2, stream=stream):
        pass

    lines = stream.getvalue().splitlines()
    assert len(lines) == 1, lines
    assert lines[0].startswith('    Handbook ') and lines[0].endswith(_line('2 files', '1 changed', stream=stream))
