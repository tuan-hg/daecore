"""The Demo1 story replays without a refusal Daecore would give, and keeps the events its samples need.

Building the documentation samples from the story loads models and takes minutes, so these
checks catch a broken story first: a citation whose quoted words are not in the file at that
time, a correction of a memory that is already retired, or a file change that changed nothing.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from tests.cli.test_public_voice_contract import _FIRST_PERSON, _INTERNAL_STAGE_MARKER

pytestmark = pytest.mark.ci

ROOT = Path(__file__).resolve().parents[2]


def _load_story():
    spec = importlib.util.spec_from_file_location('demo1_story', ROOT / 'tools' / 'demo1' / 'story.py')
    module = importlib.util.module_from_spec(spec)
    # Dataclasses look their module up by name while the class is built.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


STORY = _load_story()
WRITTEN = (STORY.Save, STORY.Replace, STORY.Merge)


def _words(text: str) -> str:
    """Text with every run of spaces and line breaks as one space, as quoted citations compare it."""
    return ' '.join(text.split())


def _replay():
    """Each step with the project's files and the current memories as they are just before it."""
    files: dict[str, str] = {}
    current: dict[str, str] = {}
    for step in STORY.STEPS:
        yield step, dict(files), dict(current)
        if isinstance(step, STORY.Write):
            files[step.path] = step.text
        elif isinstance(step, STORY.Save):
            current[step.key] = step.content
        elif isinstance(step, STORY.Replace):
            current.pop(step.target, None)
            current[step.key] = step.content
        elif isinstance(step, STORY.Merge):
            for target in step.targets:
                current.pop(target, None)
            current[step.key] = step.content
        elif isinstance(step, STORY.Retire):
            current.pop(step.target, None)
    yield None, files, current


def test_the_story_runs_in_time_order_and_ends_after_its_last_step():
    times = [step.at for step in STORY.STEPS]
    assert times == sorted(times)
    assert STORY.END > times[-1]


def test_every_file_change_changes_the_file():
    # A version built with str.replace whose old text is missing would silently equal the last one.
    for step, files, _current in _replay():
        if isinstance(step, STORY.Write):
            assert files.get(step.path) != step.text, step.path


def test_every_memory_is_new_text_under_a_new_key():
    # Daecore names a memory by its text, so a repeated text would reaffirm the earlier memory.
    written = [step for step in STORY.STEPS if isinstance(step, WRITTEN)]
    assert len({step.key for step in written}) == len(written)
    assert len({step.content for step in written}) == len(written)


def test_corrections_notes_and_citations_name_memories_that_are_current_then():
    for step, _files, current in _replay():
        if isinstance(step, STORY.Replace | STORY.Retire | STORY.Note):
            assert step.target in current, step
        if isinstance(step, STORY.Merge):
            assert len(set(step.targets)) >= 2 and set(step.targets) <= current.keys(), step
        if isinstance(step, STORY.Replace):
            assert step.content != current[step.target], step.key
        for cite in getattr(step, 'cites', None) or ():
            if cite.memory is not None:
                assert cite.memory in current, (step.key, cite)


def test_every_cited_file_exists_then_and_holds_the_quoted_words_once():
    for step, files, _current in _replay():
        for cite in getattr(step, 'cites', None) or ():
            if cite.path is None:
                continue
            assert cite.path in files, (step.key, cite.path)
            if cite.quote is None:
                # An unquoted source file is watched, and the memory must name its path.
                assert cite.path in step.content, (step.key, cite.path)
            else:
                assert _words(files[cite.path]).count(_words(cite.quote)) == 1, (step.key, cite)


def test_the_story_ends_with_a_citation_whose_source_changed():
    # The samples show an agent finding evidence that changed after a memory cited it.
    *_, (_end, files, current) = _replay()
    stale = [
        (step.key, cite.quote)
        for step in STORY.STEPS if isinstance(step, WRITTEN) and step.key in current
        for cite in (getattr(step, 'cites', None) or ()) if cite.quote is not None
        and _words(cite.quote) not in _words(files[cite.path])
    ]
    assert stale == [('rollback-window', 'within 30 minutes without restoring the database')]


def test_story_text_reads_as_public_documentation():
    texts = [step.text for step in STORY.STEPS if isinstance(step, STORY.Write) and step.path.endswith('.md')]
    texts += [note.text for note in STORY.AGENT_NOTES]
    for step in STORY.STEPS:
        texts += [getattr(step, name) for name in ('content', 'reason') if hasattr(step, name)]
    for text in texts:
        assert _FIRST_PERSON.search(text) is None, text
        assert _INTERNAL_STAGE_MARKER.search(text) is None, text
