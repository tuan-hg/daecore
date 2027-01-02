"""What a call, a saved memory or an edited file costs stays the same while the index and the memory store grow."""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

import pytest

from daecore.documents.identity import document_id
from daecore.storage.index import connections
from tests._helpers.database_work import DatabaseWork, Work
from tests._helpers.model_stubs import model_free_release_stack
from tests.server._growing_home import MODEL, SHOWN_AS, WORKSPACE, GrowingHome

SMALL, LARGE = 70, 370

# What still reads more as the index grows, with the most steps it may take for each file and memory added. Lower or
# remove an entry when that improves.
STILL_GROW = {
    'save a memory': 110,  # It looks for similar memories, and each save makes the list of them stale.
    'undo a correction': 45,  # It first checks that every passage has its file.
    'drop a deleted file': 4,  # It counts the files of the workspace.
    'recall after a save': 215,  # A change makes the lists of passages a search may use stale.
    'recall after an edit': 140,
    'list the newest passages': 25,  # Both lists sort every item by its date.
    'list the newest files': 25,
    'find the memories that name a file': 215,  # It says how many memories no check has read yet, so it reads them all.
    'check the index': 150,  # The service compares every passage with its entry for search every five minutes.
    'let Doctor check the index': 2600,  # It reads every row, and looks up one stored text past what the service keeps.
}
WITHOUT_OPERATION = {'health': 'counts everything'}
# These hold what was forgotten or undone, so no file and no memory adds to them.
COUNTED_WHOLE = {'erasure_markers', 'erasure_comparison_families'}


class Operation(NamedTuple):
    act: Callable
    prepare: Callable = tuple  # Runs first, unmeasured. What it returns are the arguments of ``act``.


@pytest.fixture
def work(monkeypatch):
    log = DatabaseWork()
    log.install(monkeypatch)
    return log


@pytest.fixture
def home(monkeypatch, work, index_and_store_write_authority, manual_memory_projection):
    with model_free_release_stack(monkeypatch=monkeypatch, embedder=MODEL):
        yield GrowingHome(monkeypatch)


def _changes(home, cited: str) -> dict[str, Operation]:
    """A memory saved, noted, cited, corrected or restored and a file edited, new or deleted, until search has it."""
    target = document_id(WORKSPACE, cited)

    def text():
        return f'The settled fact number {next(home.numbers)} stands. See {target}.'

    def save():
        saved = home.change('remember', content=text())
        return saved['id'], saved['memory_revision']

    def correct(memory, revision):
        return home.change('correct_memory', operation='replace', new_content=text(), correction_reason='It changed.',
                           targets=[{'id': memory, 'memory_revision': revision}])['correction_id'],

    def note(memory, revision):
        home.change('annotate_memory', id=memory, memory_revision=revision, content='It still holds.')

    def cite(memory, revision):
        home.change('update_citations', id=memory, memory_revision=revision,
                    add=[{'target_id': target, 'target_quote': 'what was decided'}])

    def undo(correction):
        home.change('revert_correction', correction_id=correction)

    return {
        'save a memory': Operation(save),
        'add a note': Operation(note, save),
        'add a citation': Operation(cite, save),
        'correct a memory': Operation(correct, save),
        'undo a correction': Operation(undo, lambda: correct(*save())),
        **_file_changes(home),
        'recall after a save': Operation(lambda *_saved: _recall(home), save),
        'recall after an edit': Operation(lambda: _recall(home), lambda: home.update(_edited(home))),
    }


def _file_changes(home) -> dict[str, Operation]:
    def added(path='docs/added-{}.md'):
        return home.write(path.format(next(home.numbers)), 'a new file'),

    def deleted():
        path, = added()
        home.update(path)
        (home.root / path).unlink()
        return path,

    return {
        'index an edited file': Operation(home.update, lambda: (_edited(home),)),
        'index a new file': Operation(home.update, added),
        'index a new declared file': Operation(home.update, lambda: added('filler/added-{}.json')),
        'drop a deleted file': Operation(home.update, deleted),
    }


def _edited(home) -> str:
    return home.write('docs/edited.md', f'version {next(home.numbers)}')


def _recall(home, **filters) -> None:
    home.call('recall', query='what was decided about the guide', workspaces=[SHOWN_AS], **filters)


def _reads(home, path: str) -> dict[str, Operation]:
    """Calls that name one item, list one page or repeat a question."""
    guide = document_id(WORKSPACE, path)
    with closing(connections.open_db_readonly(home.config.index_path, allow_wal=True)) as conn:
        passage, = (str(row[0]) for row in conn.execute('SELECT id FROM chunks WHERE source_path=?', (path,)))
    plain = home.change('remember', content=f'The plain note {next(home.numbers)} stands.')['id']
    naming = home.change('remember', content=f'See {passage} and {guide} beside {plain}.',
                         citations=[{'target_path': str(home.root / path)}, {'target_id': plain}])['id']

    def call(tool, **arguments):
        return Operation(lambda: home.call(tool, **arguments))

    def select(tool, include=(), **where):
        return call(tool, query={'where': where, **({'include': include} if include else {})}, workspaces=[SHOWN_AS])

    def linked(tool, **arguments):
        return call(tool, workspaces=[SHOWN_AS], **arguments)

    of_guide = {'source_path': path}
    return {
        'inspect a passage': call('inspect', id=passage, include=['context', 'occurrence']),
        'inspect a passage by a short id': call('inspect', id=passage[:20]),
        'inspect a file': call('inspect', id=guide),
        'inspect a memory': call('inspect', id=naming, include=['lineage', 'bodies', 'events', 'provenance']),
        'inspect the links of a memory': linked('inspect', id=naming, links=True),
        'inspect the links of a passage': linked('inspect', id=passage, links=True),
        'walk from a memory that names ids': linked('explore_link', root=naming),
        'walk into a file': linked('explore_link', root=path, direction='in'),
        'walk into a memory': linked('explore_link', root=plain, direction='in'),
        'list the passages of a file': select('browse', id_prefix=['corp_'], **of_guide),
        'list one file': select('browse', id_prefix=['doc_'], **of_guide),
        'find a word in a file': select('browse', id_prefix=['corp_'], contains='guide', **of_guide),
        'count the passages of a file': select('fetch_stats', id_prefix=['corp_'], **of_guide),
        'count one file': select('fetch_stats', id_prefix=['doc_'], **of_guide),
        'find a rare word': select('browse', include=['totals'], contains=Path(path).stem),
        'find the memories that name a file': select('browse', named_file=path),
        'list the newest memories': select('browse', id_prefix=['mem_']),
        'list the newest passages': select('browse', id_prefix=['corp_']),
        'list the newest files': select('browse', id_prefix=['doc_']),
        'list what changed': linked('recent_context')._replace(prepare=lambda: home.update(_edited(home))),
        'recall again': Operation(lambda: _recall(home, id_prefix=['corp_'])),
    }


def _check_the_index(home) -> None:
    from daecore.retrieval.assurance_provider.inspection import inspect_retrieval_generation
    from daecore.security.key_material import resolve_master

    found = inspect_retrieval_generation(home.config, resolve_master().key)
    assert found.present and not found.index_faults


def _let_doctor_check_the_index(home) -> None:
    from daecore.retrieval.assurance_provider.full_inspection import (
        inspect_retrieval_generation_full,
    )
    from daecore.security.key_material import resolve_master

    found = inspect_retrieval_generation_full(home.config, resolve_master().key)
    assert found.present and not found.index_faults and not found.consistency_faults


def _cost(work, operation) -> Work:
    """The cheaper of two runs, because the first may load what a service keeps. An answer it keeps until something
    changes needs a change in ``prepare``, or the second run measures nothing."""
    runs = []
    for _ in range(2):
        arguments = operation.prepare() or ()
        with work.measured() as run:
            operation.act(*arguments)
        runs.append(run)
    return min(runs, key=lambda run: run.steps.total())


def _costs(home, work, size: int) -> dict[str, Work]:
    # Each size asks about files of its own, so that no memory or link of the size before counts.
    guide, cited = (home.write(f'docs/{name}{size}.md', f'the {name}') for name in ('guide', 'cited'))
    _edited(home)
    home.grow(size)
    operations = {**_changes(home, cited), **_reads(home, guide),
                  'check the index': Operation(lambda: _check_the_index(home)),
                  'let Doctor check the index': Operation(lambda: _let_doctor_check_the_index(home))}
    return {label: _cost(work, operation) for label, operation in operations.items()}


def _growing(small: Work, large: Work) -> Counter[str]:
    """Steps more for each item added, for the statements that take at least one. The cheapest read of them all takes 3."""
    more = Counter(large.steps)
    more.subtract(small.steps)
    added = LARGE - SMALL
    return Counter({statement: steps / added for statement, steps in more.items() if steps >= added})


def _problem(label: str, small: Work, large: Work) -> str | None:
    """What is wrong with the growth of one operation, or None."""
    growing, allowed = _growing(small, large), STILL_GROW.get(label, 0)
    steps = growing.total()
    if steps < allowed / 2:
        return f'{label}: only {steps:.1f} steps more for each item. Lower or remove its entry in STILL_GROW.'
    counted = set() if allowed else large.whole_tables - COUNTED_WHOLE
    if steps <= allowed and not counted:
        return None
    found = [f'{more:.1f} in {statement[:300]}' for statement, more in growing.most_common(3)]
    found += [f'a count of every row of {table}' for table in counted]
    return '\n    '.join([f'{label}: {steps:.1f} steps more for each item, {allowed} allowed.', *found])


def test_work_does_not_grow_with_the_index(home, work):
    small, large = _costs(home, work, SMALL), _costs(home, work, LARGE)
    problems = [_problem(label, small[label], large[label]) for label in small]
    assert not any(problems), '\n'.join(filter(None, problems))
    # A tool added later needs its own operation above, or a reason why it has none.
    assert home.called | WITHOUT_OPERATION.keys() == set(home.tools)
