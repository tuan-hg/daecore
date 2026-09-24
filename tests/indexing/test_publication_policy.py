"""Original file declarations survive parsing and shared corpus projection."""
from types import SimpleNamespace

import pytest

from daecore.config.schema import ArchiveConfig, SourceConfig
from daecore.parsers.auto import parse_auto_outcome
from daecore.retrieval.build.source import iter_workspace_chunk_windows
from daecore.retrieval.projection import CorpusProjector, detect_corpus_state


@pytest.mark.parametrize(('suffix', 'text', 'expected'), [
    ('.md', '# Guide\n\n```text\nStatus: Archived\n```\n\n## Setup\n\nCurrent instructions.', 'live'),
    ('.md', '---\nstatus: archived\ntitle: Guide\n---\n\n# Guide\n\n## Setup\n\nHistorical instructions.', 'sealed'),
    ('.md', '# Guide\n\n> **Status:** Archived\n\n## Setup\n\nHistorical instructions.', 'sealed'),
    ('.txt', 'Status: Archived\n\nHistorical instructions.', 'sealed'),
    ('.log', 'Status: Archived\n\nA log entry, not a publication declaration.', 'live'),
    ('.jsonl', '{"content":"Status: Archived","date":"2026-09-24"}\n', 'live'),
])
def test_parser_hands_file_publication_state_to_every_projected_passage(tmp_path, suffix, text, expected):
    path = tmp_path / ('guide' + suffix)
    path.write_text(text, encoding='utf-8')
    outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
    assert outcome.chunks
    for chunk in outcome.chunks:
        chunk['workspace_id'] = 'ws-test'
    original = [chunk['content'] for chunk in outcome.chunks]
    source = SourceConfig(name='docs', path='.')
    projector = CorpusProjector(projection_version='corpus-projection.v1', observed_at='2026-09-24T00:00:00Z', served_from='2026-09-24T00:00:00Z')
    projected = projector.project_source(outcome.chunks, source)
    assert {chunk['corpus_state'] for chunk in projected} == {expected}
    assert [chunk['content'] for chunk in projected] == original


def test_configured_live_exception_beats_all_sealing_rules_without_admitting_other_paths():
    policy = ArchiveConfig(live_globs=('docs/archive/README.md',), sealed_globs=('docs/**',))
    assert detect_corpus_state('docs/archive/README.md', document_sealed=True, source_sealed=True,
                               sealed_globs=('docs/**',), archive=policy) == ('live', None)
    assert detect_corpus_state('docs/archive/old.md', archive=policy) == ('sealed', 'source_glob')
    assert detect_corpus_state('other/current.md', archive=policy) == ('live', None)


def test_full_build_source_reader_applies_workspace_exceptions(tmp_path):
    folder = tmp_path / 'archived'
    folder.mkdir()
    path = folder / 'guide.md'
    path.write_text('# Guide\n\n## Setup\n\nUseful current instructions.\n', encoding='utf-8')
    source = SourceConfig(name='docs', path='archived')
    config = SimpleNamespace(repo_root=tmp_path, sources=(source,), workspace_id='ws-test',
                             archive=ArchiveConfig(live_globs=('archived/guide.md',)))
    projector = CorpusProjector(projection_version='corpus-projection.v1', observed_at='2026-09-24T00:00:00Z', served_from='2026-09-24T00:00:00Z')
    windows = list(iter_workspace_chunk_windows(config, max_groups=10, projector=projector, source_plan=[(source, [path])]))
    assert windows
    assert {chunk['corpus_state'] for window in windows for chunk in window} == {'live'}
