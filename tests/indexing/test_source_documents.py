"""Source documents: every build path records the same document for the same bytes.

The fixture workspace holds each form a workspace indexes: real repository
documentation (this repository's own architecture guide), a heading-rich guide
with H5/H6, numbered duplicates, explicit anchors and a section long enough to
be split into passages, a plain-text notes file and a JSON Lines record file.
"""
from __future__ import annotations

import shutil
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from daecore.config import Config, LiveReindexConfig, SourceConfig
from daecore.documents.outline import HeadingLocator, match_heading
from daecore.retrieval import file_ingest, rebuild
from daecore.storage.index import connections, document_writers, metadata, model_policy
from daecore.storage.index import document_reads as documents
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._helpers.watching import apply_file_turn
from tests._helpers.workspace_registry import register_workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'model_free_release')

_WSID = 'ws-docs'
_ARCHITECTURE = Path(__file__).resolve().parents[2] / 'docs' / 'architecture' / 'documents.md'

# Longer than the section cap with H3 headings: the chunker splits it at them.
_LONG_SECTION = '\n\n'.join(
    f'### Step {number}\n\n' + ' '.join(['Each careful step keeps its reasoning visible.'] * 12)
    for number in range(1, 13)
)
# Longer than the section cap with no heading beneath it: the chunker cuts parts.
_WALL = ' '.join(['A sentence with no heading anywhere beneath it.'] * 160)
GUIDE = (
    '# Operator Guide\n\nWhy this guide exists.\n\n'
    '## Install\n\nRun the installer once.\n\n'
    '<a id="legacy-install"></a>\n\n'
    '## Install\n\nA repeated heading gets a numbered anchor.\n\n'
    '## Deep Dive {#deep}\n\nThe deep dive explains the internals.\n\n'
    '##### Level five\n\nRarely used.\n\n'
    '###### Level six\n\nEven rarer.\n\n'
    '## Long Section\n\n' + _LONG_SECTION + '\n\n'
    '## Wall of Text\n\n' + _WALL + '\n'
)
# A declared name and links of several forms, one of them a malformed address
# that must stay an unresolved link rather than stop the build.
NAMED = (
    '---\nname: named-note # shown to readers\n---\n# Named\n\n'
    'See [the guide](guide.md#install-1), `notes/field-notes.txt`, [[guide]] and '
    '[bad](file://[).\n'
)


def _config(repo: Path) -> Config:
    return Config(
        repo_root=repo,
        config_path=None,
        index_path=repo / 'index.db',
        memory_root=repo / '.daecore' / 'memory',
        embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        reranker_model=model_policy.DEFAULT_RERANKER_MODEL,
        sources=(
            SourceConfig(name='docs', path='docs', files=('*.md',), parser='auto'),
            SourceConfig(name='notes', path='notes', files=('*.txt',), parser='auto'),
            SourceConfig(name='data', path='data', files=('*.jsonl',), parser='auto'),
        ),
        live_reindex=LiveReindexConfig(),
        workspace_id=_WSID,
    )


@pytest.fixture
def workspace(tmp_path):
    repo = tmp_path / 'repo'
    (repo / 'docs').mkdir(parents=True)
    (repo / 'notes').mkdir()
    (repo / 'data').mkdir()
    shutil.copyfile(_ARCHITECTURE, repo / 'docs' / 'architecture.md')
    (repo / 'docs' / 'guide.md').write_text(GUIDE, encoding='utf-8')
    (repo / 'docs' / 'windows.md').write_bytes(
        '\ufeff# Windows File\r\n\r\nWritten with CRLF line endings.\r\n'.encode(),
    )
    (repo / 'docs' / 'named.md').write_text(NAMED, encoding='utf-8')
    (repo / 'notes' / 'field-notes.txt').write_text(
        'Plain notes about the rollout.\nNo headings here.\n', encoding='utf-8',
    )
    (repo / 'data' / 'events.jsonl').write_text(
        '{"title": "first", "body": "One event with enough words to index."}\n'
        '{"title": "second", "body": "Another event with enough words to index."}\n',
        encoding='utf-8',
    )
    register_workspace(WorkspaceEntry(
        workspace_id=_WSID, display_name=_WSID, root_path=str(repo),
        added_at='2026-09-23T00:00:00Z',
    ))
    _settings(_config(repo))
    return repo


def _settings(config):
    from json import dumps

    from tests._authority_fixtures import sync_authority_with_registry

    stanza = ''.join(f'[[workspace."{_WSID}".sources]]\nname = {dumps(source.name)}\n'
                    f'path = {dumps(source.path)}\nfiles = {dumps(list(source.files))}\n'
                    for source in config.sources)
    sync_authority_with_registry({_WSID: f'[workspace."{_WSID}".discovery]\nenabled = false\n' + stanza})


def _build(cfg: Config, *, cold: bool = False) -> None:
    rebuild.build_global_index(cfg, load_registry(), cold=cold)


def _documents(cfg: Config) -> dict[str, tuple]:
    conn = connections.open_db(cfg.index_path)
    try:
        result = {}
        for (doc_id,) in conn.execute('SELECT id FROM documents ORDER BY id').fetchall():
            stored = documents.read_document_by_id(conn, doc_id, include_text=True)
            result[stored.source_path] = (stored, stored.text)
        return result
    finally:
        conn.close()


def test_build_binds_hygiene_to_each_indexed_input_and_copies_it_on_refresh(workspace):
    import hashlib
    import json

    cfg = _config(workspace)

    def evidence():
        with closing(connections.open_db(cfg.index_path)) as conn:
            return {path: (whole, units, json.loads(features)) for path, whole, units, features in conn.execute(
                'SELECT d.source_path, d.input_sha256_bytes, h.units, h.features FROM documents d '
                'LEFT JOIN document_hygiene h ON h.document_id=d.id WHERE d.workspace_id=?', (_WSID,))}

    _build(cfg)
    first = evidence()
    assert len(first) == 6
    for path, (whole, units, features) in first.items():
        assert whole == hashlib.sha256((workspace / path).read_bytes()).digest()
        assert units and not len(units) % 32 and features['line_count'] > 0
    _build(cfg)
    assert evidence() == first
    _build(cfg, cold=True)
    assert evidence() == first


def test_ignore_line_preview_matches_the_next_build(workspace):
    from json import dumps

    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.status.source_review import preview_ignore_lines
    from tests._authority_fixtures import sync_authority_with_registry

    declared = f'[[workspace."{_WSID}".sources]]\nname="manual"\npath="docs"\nfiles=["*.md"]\n'
    (workspace / 'discard[1].md').write_bytes(b'Only the literal name should match.')
    (workspace / 'discard1.md').write_bytes(b'A second discovered document.')
    sync_authority_with_registry({_WSID: declared})
    policy = resolve_workspace_policy(load_authority_document(), _WSID)
    lines = [r'/discard\[1\].md', '/docs/']
    preview = preview_ignore_lines(workspace, policy, lines)
    assert preview['excluded'] == ['discard[1].md']
    assert 'docs/guide.md' in preview['kept']
    sync_authority_with_registry({_WSID: declared + f'[workspace."{_WSID}".ignore]\npatterns={dumps(lines)}\n'})
    cfg = _config(workspace)
    _build(cfg)
    assert sorted(_documents(cfg)) == preview['kept']


def test_per_file_and_cold_builds_record_identical_documents(workspace) -> None:
    cfg = _config(workspace)
    _build(cfg)
    first = _documents(cfg)
    assert {path: stored.format for path, (stored, _text) in first.items()} == {
        'docs/architecture.md': 'markdown',
        'docs/guide.md': 'markdown',
        'docs/windows.md': 'markdown',
        'docs/named.md': 'markdown',
        'notes/field-notes.txt': 'text',
        'data/events.jsonl': 'records',
    }
    assert len(first['docs/architecture.md'][0].entries) > 10
    # Real documentation carries written links; every build path must agree on them too.
    assert len(first['docs/architecture.md'][0].links) > 10
    named = first['docs/named.md'][0]
    assert named.declared_name == 'named-note'
    assert [(link.kind, link.target_kind) for link in named.links] == [
        ('markdown', 'path'), ('code', 'path'), ('wiki', 'name'), ('markdown', 'absolute'),
    ]

    guide = workspace / 'docs' / 'guide.md'
    guide.write_text(GUIDE.replace('## Deep Dive', '## Deeper Dive') + '\n## Added\n\nNew.\n',
                     encoding='utf-8')
    (workspace / 'docs' / 'named.md').write_text(
        NAMED.replace('named-note', 'renamed-note').replace('[[guide]]', '[[windows]]'),
        encoding='utf-8',
    )
    (workspace / 'docs' / 'added.md').write_text('# Added File\n\nFresh words.\n', encoding='utf-8')
    for path in (guide, workspace / 'docs' / 'named.md', workspace / 'docs' / 'added.md'):
        apply_file_turn(cfg, path)
    by_delta = _documents(cfg)
    assert by_delta['docs/guide.md'][0].input_sha256 != first['docs/guide.md'][0].input_sha256
    assert by_delta['docs/named.md'][0].declared_name == 'renamed-note'
    assert [link.target for link in by_delta['docs/named.md'][0].links if link.kind == 'wiki'] == ['windows']
    assert by_delta['docs/architecture.md'] == first['docs/architecture.md']

    with patch.object(file_ingest.packed_files, 'read_file', wraps=file_ingest.packed_files.read_file) as read:
        _build(cfg, cold=True)
    assert {call.kwargs['source_path'] for call in read.call_args_list} == set(by_delta)
    assert _documents(cfg) == by_delta


def test_a_file_in_two_sources_keeps_one_document_on_the_whole_and_scoped_paths(workspace) -> None:
    """Two sources listing one file still give it one document, whichever build indexes it."""
    cfg = _config(workspace)
    cfg = replace(cfg, sources=(*cfg.sources, SourceConfig(name='overlap', path='docs', files=('guide.md',), parser='auto')))
    _settings(cfg)
    _build(cfg)
    whole = _documents(cfg)
    assert sum(path == 'docs/guide.md' for path in whole) == 1

    scoped = rebuild.build_workspace_index(cfg, load_registry(), _WSID)

    assert scoped.get('scoped') is True
    assert _documents(cfg) == whole


def test_whole_and_scoped_builds_stamp_the_same_identity(workspace) -> None:
    """A per-file update and every staleness check read these stamps, whichever build wrote them."""
    cfg = _config(workspace)
    keys = ('embedder_model', 'embedder_fingerprint', 'embedder_dim', 'embedder_max_seq', 'chunking_contract_version',
            'geometry_version', 'passage_counter_sha256', 'passage_total_tokens', 'resolver_contract_version')

    def stamps():
        with closing(connections.open_db(cfg.index_path)) as conn:
            return {key: metadata.get_meta(conn, key) for key in (*keys, 'rebuild_nonce')}

    _build(cfg)
    whole = stamps()
    rebuild.build_workspace_index(cfg, load_registry(), _WSID)
    scoped = stamps()

    assert all(whole[key] for key in keys)
    assert {key: scoped[key] for key in keys} == {key: whole[key] for key in keys}
    assert scoped['rebuild_nonce'] != whole['rebuild_nonce']


@pytest.mark.parametrize('scoped', [False, True])
def test_the_freshness_watermark_predates_reading_the_sources(workspace, monkeypatch, scoped) -> None:
    """A file edited while a build runs must still read as newer than the index it produces."""
    cfg = _config(workspace)
    _build(cfg)
    (workspace / 'docs' / 'guide.md').write_text('Updated before the build.\n', encoding='utf-8')
    first_read = []

    def noting_the_read(read):
        def noted(*args, **kwargs):
            first_read.append(time.time())
            return read(*args, **kwargs)
        return noted

    monkeypatch.setattr(file_ingest.packed_files, 'read_file',
                        noting_the_read(file_ingest.packed_files.read_file))
    if scoped:
        rebuild.build_workspace_index(cfg, load_registry(), _WSID)
    else:
        _build(cfg)

    with closing(connections.open_db(cfg.index_path)) as conn:
        assert float(metadata.get_meta(conn, 'indexed_at_micro')) <= min(first_read)


def test_a_filename_with_leading_spaces_keeps_its_identity_on_every_build_path(workspace) -> None:
    from dataclasses import replace

    source = workspace / ' guide.md'
    source.write_text('# Guide\n\nOriginal evidence.\n', encoding='utf-8')
    cfg = replace(_config(workspace), sources=(SourceConfig(name='root', path='.', files=('/*.md',), parser='auto'),))
    _settings(cfg)
    _build(cfg)
    first = _documents(cfg)
    assert set(first) == {' guide.md'}
    source.write_text('# Guide\n\nChanged evidence.\n', encoding='utf-8')
    apply_file_turn(cfg, source)
    changed = _documents(cfg)
    assert set(changed) == {' guide.md'}
    assert changed[' guide.md'][0].id == first[' guide.md'][0].id
    assert changed != first
    _build(cfg, cold=True)
    assert _documents(cfg) == changed


def test_an_edit_moves_the_whole_file_clock_and_keeps_an_unchanged_section_passage(workspace):
    cfg = _config(workspace)
    path = workspace / 'docs' / 'dated.md'
    body = '\n\n## 2026-01-01\n- TRAP (2026-01-01) Keep this bullet unchanged.\n'
    path.write_text('Original prose.' + body, encoding='utf-8')
    _build(cfg)
    first, _ = _documents(cfg)['docs/dated.md']

    def passages():
        with closing(connections.open_db(cfg.index_path)) as conn:
            return dict(conn.execute("SELECT section_path, id FROM chunks WHERE source_path='docs/dated.md'"))

    before = passages()
    path.write_text('Replacement prose.' + body, encoding='utf-8')
    apply_file_turn(cfg, path)
    changed, text = _documents(cfg)['docs/dated.md']
    assert text.startswith('Replacement prose.')
    assert changed.input_sha256 != first.input_sha256
    assert changed.first_indexed_at > first.first_indexed_at
    assert changed.recorded_at == changed.first_indexed_at and changed.time_basis == 'first_indexed'
    # Every unit reaches a passage: the edited prose replaces its own passage, and the dated section keeps its.
    after = passages()
    assert after[None] != before[None] and after['2026-01-01'] == before['2026-01-01']
    _build(cfg, cold=True)
    assert _documents(cfg)['docs/dated.md'] == (changed, text)


def test_whole_file_observation_survives_source_date_availability_changes(workspace):
    import subprocess

    cfg = _config(workspace)
    path = workspace / 'docs' / 'guide.md'
    for arguments in (['init'], ['add', str(path)],
                      ['-c', 'commit.gpgsign=false', '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid',
                       'commit', '-m', 'Record the guide']):
        subprocess.run(['git', '-C', str(workspace), *arguments], check=True, capture_output=True)
    _build(cfg)
    first, text = _documents(cfg)['docs/guide.md']
    assert first.time_basis == 'last_committed'
    # Simulate a workspace whose Git metadata becomes unavailable, retaining
    # exactly the same source bytes and an independently dated index snapshot.
    metadata_dir, parked = workspace / '.git', workspace / '.git-unavailable'
    assert metadata_dir.resolve().parent == parked.resolve().parent == workspace.resolve()
    metadata_dir.rename(parked)
    try:
        _build(cfg, cold=True)
        unknown, _ = _documents(cfg)['docs/guide.md']
        assert unknown.input_sha256 == first.input_sha256
        assert (unknown.recorded_at, unknown.time_basis) == (first.first_indexed_at, 'first_indexed')
    finally:
        parked.rename(metadata_dir)
    _build(cfg, cold=True)
    assert _documents(cfg)['docs/guide.md'] == (first, text)


@pytest.mark.parametrize('contract_key,old_value,told', [
    ('resolver_contract_version', '1', 'resolver_contract_version'),
    ('chunking_contract_version', '0', 'chunking_contract_version'),
    ('word_rule', 'another rule', "another Daecore version's rule"),
])
def test_changed_document_rules_require_a_whole_rebuild(workspace, contract_key, old_value, told) -> None:
    from daecore.retrieval.freshness import index_contracts_current

    cfg = _config(workspace)
    _build(cfg)
    assert index_contracts_current(cfg)
    built = _documents(cfg)
    # The inputs are unchanged, but a runtime rule change requires a complete
    # build. Only a resolver change invalidates an otherwise reusable outline.
    conn = connections.open_db(cfg.index_path)
    try:
        if contract_key == 'resolver_contract_version':
            conn.execute("UPDATE document_outline SET title = 'Stale' WHERE ordinal = 1")
        metadata.set_meta(conn, contract_key, old_value)
        conn.commit()
    finally:
        conn.close()

    assert not index_contracts_current(cfg)
    from daecore.corpus_pause import read_corpus_pause

    assert apply_file_turn(cfg, workspace / 'docs' / 'guide.md') == 'contract'
    assert told in read_corpus_pause().detail
    _build(cfg)

    assert _documents(cfg) == built
    assert index_contracts_current(cfg)


@pytest.mark.parametrize('mode', ['delta', 'full'])
def test_a_document_write_failure_keeps_the_served_passages_and_document(workspace, monkeypatch, mode):
    from daecore.storage.index.pointer import read_pointer

    cfg = _config(workspace)
    _build(cfg)
    before = _documents(cfg)
    pointer = read_pointer(cfg.index_path)
    guide = workspace / 'docs' / 'guide.md'
    guide.write_text(GUIDE + '\n## New evidence\n\nChanged words.\n', encoding='utf-8')
    with closing(connections.open_db(cfg.index_path)) as conn:
        passages = [tuple(row) for row in conn.execute(
            'SELECT id, content_ref FROM chunks ORDER BY id',
        )]

    def update():
        if mode == 'delta':
            apply_file_turn(cfg, guide)
        else:
            _build(cfg)

    write_document = document_writers.write_document

    def fail_after_write(conn, document, passages):
        write_document(conn, document, passages)
        raise OSError('injected document write failure')

    with monkeypatch.context() as fault:
        fault.setattr(document_writers, 'write_document', fail_after_write)
        with pytest.raises(OSError, match='injected document write failure'):
            update()
        assert read_pointer(cfg.index_path) == pointer
        assert _documents(cfg) == before
        with closing(connections.open_db(cfg.index_path)) as conn:
            assert [tuple(row) for row in conn.execute(
                'SELECT id, content_ref FROM chunks ORDER BY id',
            )] == passages

    update()
    assert _documents(cfg)['docs/guide.md'][1] == guide.read_text(encoding='utf-8')


def test_documents_keep_every_heading_level_anchor_and_duplicate(workspace) -> None:
    cfg = _config(workspace)
    _build(cfg)
    stored, text = _documents(cfg)['docs/guide.md']

    assert text == GUIDE
    titles = [(entry.level, entry.title, entry.slug) for entry in stored.entries[1:]]
    assert (5, 'Level five', 'level-five') in titles
    assert (6, 'Level six', 'level-six') in titles
    assert [slug for _level, title, slug in titles if title == 'Install'] == ['install', 'install-1']
    assert {(anchor.name, anchor.kind) for anchor in stored.anchors} == {
        ('legacy-install', 'html'), ('deep', 'attribute'),
    }
    long_section = next(entry for entry in stored.entries if entry.title == 'Long Section')
    steps = [entry for entry in stored.entries if entry.parent == long_section.ordinal]
    assert len(steps) == 12
    wall = next(entry for entry in stored.entries if entry.title == 'Wall of Text')
    assert long_section.subtree_end == wall.start
    assert wall.subtree_end == len(GUIDE.encode('utf-8'))


def test_split_sections_stay_whole_outline_sections(workspace) -> None:
    cfg = _config(workspace)
    _build(cfg)
    conn = connections.open_db(cfg.index_path)
    try:
        sections = [
            row[0] for row in conn.execute(
                "SELECT section_path FROM chunks WHERE source_path = 'docs/guide.md'",
            )
        ]
    finally:
        conn.close()
    # Each step is its own section; an oversized section is cut into passages that keep its one heading path.
    assert sum((section or '').startswith('Operator Guide > Long Section > Step ') for section in sections) == 12
    assert sections.count('Operator Guide > Wall of Text') > 2
    assert not any('(part' in (section or '') for section in sections)
    stored, _text = _documents(cfg)['docs/guide.md']
    assert [entry.title for entry in stored.entries].count('Long Section') == 1
    assert [entry.title for entry in stored.entries].count('Wall of Text') == 1


def test_a_windows_file_is_normalized_once_for_every_position(workspace) -> None:
    cfg = _config(workspace)
    _build(cfg)
    stored, text = _documents(cfg)['docs/windows.md']

    assert text == '# Windows File\n\nWritten with CRLF line endings.\n'
    assert [entry.title for entry in stored.entries[1:]] == ['Windows File']
    assert stored.entries[1].start == 0


def test_deleting_a_file_removes_only_its_document(workspace) -> None:
    cfg = _config(workspace)
    _build(cfg)
    before = _documents(cfg)
    notes = workspace / 'notes' / 'field-notes.txt'
    notes.unlink()

    result = apply_file_turn(cfg, notes)

    assert result in {'withdrawn', 'confirm'}
    after = _documents(cfg)
    assert 'notes/field-notes.txt' not in after
    assert after == {path: value for path, value in before.items() if path != 'notes/field-notes.txt'}


def test_a_renamed_heading_is_found_again_by_the_words_beneath_it(workspace) -> None:
    cfg = _config(workspace)
    _build(cfg)
    before, _text = _documents(cfg)['docs/guide.md']
    deep = next(entry for entry in before.entries if entry.title == 'Deep Dive')
    locator = HeadingLocator(
        path=deep.path, duplicate=deep.duplicate, own_fingerprint=deep.own_fingerprint,
        body_fingerprint=deep.body_fingerprint, ordinal=deep.ordinal,
        heading_count=len(before.entries) - 1,
    )
    guide = workspace / 'docs' / 'guide.md'
    guide.write_text(GUIDE.replace('## Deep Dive {#deep}', '## Renamed Dive {#deep}'),
                     encoding='utf-8')
    apply_file_turn(cfg, guide)

    after, text = _documents(cfg)['docs/guide.md']
    from daecore.documents.outline import outline_document

    found = match_heading(outline_document(text, markdown=True), locator)
    assert found.rule == 'body' and found.entry.title == 'Renamed Dive'
    assert [entry.title for entry in after.entries if entry.ordinal == deep.ordinal] == ['Renamed Dive']


def test_section_passages_record_the_frame_the_packer_prepended(workspace) -> None:
    cfg = _config(workspace)
    _build(cfg)
    conn = connections.open_db(cfg.index_path)
    try:
        from daecore.storage.index.payloads import hydrate_text_rows

        rows = hydrate_text_rows(conn, conn.execute(
            "SELECT id, content_ref, header_length, section_path FROM chunks WHERE source_path = 'docs/guide.md'",
        ).fetchall())
    finally:
        conn.close()
    # Both Install sections open with a frame that ends in their heading, then their own words as written.
    install = [row for row in rows if row['section_path'] == 'Operator Guide > Install']
    assert len(install) == 2
    for row in install:
        frame, words = row['content'][:row['header_length']], row['content'][row['header_length']:]
        assert frame.startswith('Operator Guide\n') and frame.endswith('\nInstall\n')
        assert words.startswith('## Install\n') and words in GUIDE
    # Every passage of a cut section repeats the frame; the words after it are the document's own.
    wall = [row for row in rows if row['section_path'] == 'Operator Guide > Wall of Text']
    assert len(wall) > 2
    assert all(row['content'][:row['header_length']].endswith('\nWall of Text\n') for row in wall)
    assert all(row['content'][row['header_length']:] in GUIDE for row in wall)
