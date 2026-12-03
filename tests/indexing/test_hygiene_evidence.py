"""Content measurements describe the reader's text independently of its location."""

import pytest


def test_unreadable_rule_uses_inclusive_line_and_character_boundaries_and_keeps_table_rows():
    from daecore.documents.hygiene import HygieneEvidence
    from daecore.documents.markdown_reader import read_markdown

    def leaves_out(lines):
        read = read_markdown('\n'.join(lines).encode(), 'sample.md')
        return HygieneEvidence.from_reader(read).almost_entirely_unreadable()

    for token in ('0123456789abcdef', 'a1234567-1234-5678-abcd-123456789abc', '0x123abc',
                  'Zz19' * 8, '\x1b[m'):
        assert leaves_out([token] * 5)
    for plain in ('a123456789bcdef', '0xabcde', 'Zz19' * 7 + 'Zz1', '9' * 40,
                  'ordinaryword' * 8, 'Keep the approved checksum: 0123456789abcdef'):
        assert not leaves_out([plain] * 20)
    # Eighteen marked characters out of thirty, including the trailing spaces.
    line = '0x1234567890abcdef' + ' ' * 12
    assert leaves_out([line] * 5)
    assert not leaves_out([line + ' '] * 5)
    assert not leaves_out([line] * 4 + ['', '   '])
    table = '| 0123456789abcdef |'
    assert leaves_out([line] * 19 + [table])
    assert not leaves_out([line] * 18 + [table] * 2)


def test_full_digests_with_a_note_of_three_words_stay_readable():
    """An authored list of digests keeps its notes searchable; bare digests with a label or two are still left out."""
    import hashlib

    from daecore.documents.hygiene import HygieneEvidence
    from daecore.documents.markdown_reader import read_markdown

    def leaves_out(lines):
        read = read_markdown('\n'.join(lines).encode(), 'checksums.md')
        return HygieneEvidence.from_reader(read).almost_entirely_unreadable()

    notes = ('Signed release for Linux.', 'Revoked after key rotation.', 'Mirror of the Windows build.',
             'Nightly build, not signed.', 'Replaced by the next release.')
    digests = [hashlib.sha256(note.encode()).hexdigest() for note in notes]
    assert not leaves_out([f'{digest} {note}' for digest, note in zip(digests, notes, strict=True)])
    assert leaves_out([f'{digest} Linux build' for digest in digests])


def test_numeric_measurements_and_delimited_table_contents_stay_readable():
    from daecore.documents.hygiene import HygieneEvidence
    from daecore.documents.readers import file_reader

    token = '0123456789abcdef'
    border = '================  ================'
    for name, lines in (
        ('data.md', ['1.234567890123456e12', '+12345678901234567890123456789012E-42'] * 22),
        ('grid.rst', [border, 'identifier        checksum', border, *[f'{token}  {token}'] * 80, border]),
        ('cells.adoc', ['|===', '|multi-line cell', *[token] * 80, '|===']),
        ('grid.md', ['key | value', '--- | ---', *[f'{token} | {token}'] * 80]),
    ):
        result = file_reader(name, declared=False).read('\n'.join(lines).encode(), name, {})
        features = HygieneEvidence.from_reader(result).features
        assert (features['unreadable_lines'], features['line_count']) == (0, len(lines)), name


def test_equal_units_ignore_spacing_but_keep_case_and_punctuation():
    from daecore.documents.hygiene import unit_fingerprint

    assert unit_fingerprint('one\t two\nthree') == unit_fingerprint(' one two  three ')
    assert unit_fingerprint('One two') != unit_fingerprint('one two')
    assert unit_fingerprint('One two!') != unit_fingerprint('One two')


def test_table_exemption_sentence_scripts_and_unreadable_line_threshold():
    from daecore.documents.hygiene import text_features

    text = '\n'.join(['|12|34|56|'] * 8 + ['讀書學習可以增長知識', 'one two three four five',
                                        'ref 1234567890abcdef1234567890abcdef', 'plain', 'plain'])
    features = text_features(text)
    assert features['line_count'] == 13
    assert features['pattern_line_count'] == 5
    assert features['sentence_line_share'] == 2 / 5
    assert features['distinct_templates'] == 4
    assert features['unreadable_lines'] == 1


def test_review_follows_the_indexed_revision_and_discloses_common_units(tmp_path):
    from contextlib import closing

    from daecore.documents.markdown_reader import read_markdown
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.document_writers import delete_document, write_document
    from daecore.storage.index.hygiene_review import workspace_review
    from daecore.storage.index.link_view import IndexLinkView
    from tests._helpers.hygiene import measured_markdown

    with closing(connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)) as conn:
        chunk_projection.init_schema(conn)
        for name, raw in [('a.md', b'alpha\n\nbeta'), ('nested/b.md', b'alpha\n\nbeta'),
                          ('c.md', b'alpha \n\nbeta'), ('d.md', b'alpha\n\ngamma')]:
            reader = read_markdown(raw, name)
            doc = measured_markdown('test', name, reader)
            write_document(conn, doc)
        report = workspace_review(conn, 'test', cap=2)
        files = {file['path']: file['signals'] for group in report['groups'] for file in group['files']}
        assert files['nested/b.md']['copy']['identical_file']
        assert 'copy' not in files['a.md']
        assert report['not_fully_compared'] == ['a.md', 'c.md', 'nested/b.md']
        view = IndexLinkView(conn, ['test'], roots={'test': str(tmp_path), 'child': str(tmp_path / 'nested')})
        visible = workspace_review(conn, 'test', cap=2, visibility=view.visibility('test'))
        assert not visible['not_fully_compared']
        visible_files = {f['path']: f['signals'] for group in visible['groups'] for f in group['files']}
        assert 'nested/b.md' not in visible_files
        assert visible_files['c.md']['copy']['path'] == 'a.md'
        delete_document(conn, 'test', 'nested/b.md')
        report = workspace_review(conn, 'test', cap=2)
        files = {file['path']: file['signals'] for group in report['groups'] for file in group['files']}
        assert files['c.md']['copy'] == {'path': 'a.md', 'share': 1., 'shared_units': 2}
        assert not report['not_fully_compared']
        assert 'nested/b.md' not in files


def test_line_preview_uses_build_eligibility_including_declared_lane(tmp_path):
    from types import SimpleNamespace

    from daecore.status.source_review import preview_ignore_lines
    from daecore.storage.index.hygiene_review import literal_ignore_line

    for name in ('special[1].md', 'special1.md', 'manual.md'):
        (tmp_path / name).write_bytes(b'authored content')
    policy = SimpleNamespace(ignore_patterns=(), discovery=SimpleNamespace(enabled=True), sources=[
        SimpleNamespace(name='manual', path='manual.md', files=(), parser_options={}),
    ])
    lines = [literal_ignore_line('special[1].md'), '/manual.md']
    result = preview_ignore_lines(tmp_path, policy, lines)
    assert result['excluded'] == ['special[1].md']
    assert result['kept'] == ['manual.md', 'special1.md']
    assert sorted(p.name for p in tmp_path.iterdir()) == ['manual.md', 'special1.md', 'special[1].md']


def test_copy_search_confirms_multisets_and_exact_date_and_version_boundaries(tmp_path):
    from contextlib import closing

    from daecore.documents.markdown_reader import read_markdown
    from daecore.storage.index import chunk_projection, connections, file_ledger
    from daecore.storage.index.document_writers import write_document
    from daecore.storage.index.hygiene_review import copy_matches
    from tests._helpers.hygiene import measured_markdown

    with closing(connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)) as conn:
        chunk_projection.init_schema(conn)
        for folder, overlap, old_version in [('five', 5, 1), ('six', 6, 1), ('eight', 8, 1),
                                              ('nine', 9, 1), ('conflict', 6, 3)]:
            shared = [f'{folder} shared'] * overlap
            for tag, version, extra, mtime in [('old', old_version, 10 - overlap, 10), ('new', 2, 10, 20)]:
                path = f'{folder}/guide-v{version}.md'
                body = '\n\n'.join(shared + [f'{tag} {folder} unit {i}' for i in range(extra)])
                result = read_markdown(body.encode(), path)
                write_document(conn, measured_markdown('ws', path, result))
                digest = result.document.input_digest.hex()
                file_ledger.write_files(conn, [file_ledger.LedgerFile(
                    'ws', path, 'discovered', stored_lane='discovered', stored_reader='markdown',
                    stored_fingerprint=digest, passage_count=1, verdict='indexed', reason='parsed',
                    verdict_reader='markdown', verdict_fingerprint=digest, verdict_mtime_ns=mtime,
                    verdict_at='2026-01-01T00:00:00Z', verdict_size=len(body.encode()))])
        incomplete, matches = copy_matches(conn, 'ws')
        flags = {(path, signal): facts['shared_units'] for path, signal, facts in matches}
        assert not list(incomplete)
        assert flags == {('six/guide-v1.md', 'older_version'): 6, ('eight/guide-v1.md', 'older_version'): 8,
                         ('nine/guide-v1.md', 'older_version'): 9, ('nine/guide-v1.md', 'copy'): 9,
                         ('conflict/guide-v3.md', 'copy'): 6}


def test_different_numbered_names_use_time_to_order_shared_text():
    from daecore.documents.hygiene import HygieneEvidence
    from daecore.documents.markdown_reader import read_markdown
    from daecore.storage.index.hygiene_review import preview_review

    files = []
    for path, mtime in [('summary-2026.md', 1), ('meeting-notes-12.md', 2)]:
        text = '\n\n'.join(['common'] * 6 + [path] * 4)
        result = read_markdown(text.encode(), path)
        files.append((path, None, result.document.input_digest, mtime, HygieneEvidence.from_reader(result)))
    report = preview_review(files)
    earlier, = [f for group in report['groups'] for f in group['files'] if f['path'] == 'summary-2026.md']
    assert earlier['signals']['older_version']['share'] == .6
    assert 'copy' not in earlier['signals']


@pytest.mark.parametrize('dates,flagged,signal', [
    ((1, 2), 0, 'older_version'), ((2, 1), 1, 'older_version'), ((1, 1), 1, 'copy')])
def test_mutual_copies_flag_only_the_older_file_in_either_path_order(dates, flagged, signal):
    from daecore.documents.hygiene import HygieneEvidence
    from daecore.documents.markdown_reader import read_markdown
    from daecore.storage.index.hygiene_review import preview_review

    paths = ('draft-a.md', 'draft-b.md')
    files = []
    for path, mtime in zip(paths, dates, strict=True):
        text = '\n\n'.join([*(f'shared paragraph {i}' for i in range(19)), path])
        result = read_markdown(text.encode(), path)
        files.append((path, None, result.document.input_digest, mtime, HygieneEvidence.from_reader(result)))
    matches = [(file['path'], reason, facts['path'], facts['shared_units'])
               for group in preview_review(files)['groups'] for file in group['files']
               for reason, facts in file['signals'].items() if reason in {'copy', 'older_version'}]
    assert matches == [(paths[flagged], signal, paths[1-flagged], 19)]


@pytest.mark.parametrize('order', ['hash', 'private_first'])
def test_many_shared_seeds_score_a_pair_once(tmp_path, order):
    from contextlib import closing
    from itertools import pairwise

    from daecore.documents.hygiene import unit_fingerprint
    from daecore.documents.markdown_reader import read_markdown
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.document_writers import write_document
    from daecore.storage.index.hygiene_review import copy_comparisons
    from tests._helpers.hygiene import measured_markdown

    work = []
    sizes = (160, 320, 640, 1280)
    for n in sizes:
        with closing(connections.open_db(tmp_path / f'{n}.db', encryption_key=b'x'*32)) as conn:
            chunk_projection.init_schema(conn)
            shared = 9*n//10
            words = [f'unit {i}' for i in range(n)]
            shared_words = words[:shared]
            if order == 'private_first':
                # Each seed follows the same long private prefix in the first file's postings index.
                shared_words = sorted(words, key=unit_fingerprint)[-shared:]
            other = [*(f'private {i}' for i in range(n-shared)), *shared_words]
            for path, paragraphs in [('a', words), ('b', other)]:
                text = '\n\n'.join(paragraphs)
                write_document(conn, measured_markdown('ws', path, read_markdown(text.encode(), path)))
            ticks = []
            conn.set_progress_handler(lambda ticks=ticks: ticks.append(1), 100)
            incomplete, pairs = copy_comparisons(conn, 'ws')
            assert not list(incomplete)
            assert list(map(tuple, pairs)) == [('a', n, None, 'b', n, None, shared)]
            conn.set_progress_handler(None, 0)
            work.append(100 * len(ticks))
    print('SQLite instructions', order, dict(zip(sizes, work, strict=True)))
    assert all(b < 2.5*a for a, b in pairwise(work)), work


def test_common_fingerprints_drive_indexed_probes(tmp_path):
    from contextlib import closing

    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.hygiene_review import copy_comparisons

    with closing(connections.open_db(tmp_path / 'index.db', encryption_key=b'x' * 32)) as conn:
        chunk_projection.init_schema(conn)
        statements = []
        conn.set_trace_callback(statements.append)
        incomplete, pairs = copy_comparisons(conn, 'ws')
        list(incomplete)
        list(pairs)
        conn.set_trace_callback(None)
        sql, = (s for s in statements if 'ORDER BY m.path' in s)
        plan = [r[3] for r in conn.execute('EXPLAIN QUERY PLAN ' + sql)]
        assert any('document_unit_files (workspace_id=? AND fingerprint=?)' in step for step in plan), plan
        assert any('INTEGER PRIMARY KEY (rowid=?)' in step for step in plan), plan


def test_one_large_file_against_many_single_unit_files_costs_linear_work(tmp_path):
    from contextlib import closing

    from daecore.documents.markdown_reader import read_markdown
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.document_writers import write_document
    from daecore.storage.index.hygiene_review import copy_comparisons
    from tests._helpers.hygiene import measured_markdown

    def instructions(count, large_first):
        with closing(connections.open_db(tmp_path / f'{count}-{large_first}.db', encryption_key=b'x'*32)) as conn:
            chunk_projection.init_schema(conn)
            words = [f'unit {i}' for i in range(count)]
            docs = [('large', '\n\n'.join(words)), *[(w, w) for w in words]]
            for path, text in docs if large_first else reversed(docs):
                write_document(conn, measured_markdown('ws', path, read_markdown(text.encode(), path)))
            ticks = []
            conn.set_progress_handler(lambda: ticks.append(1), 100)
            try:
                incomplete, pairs = copy_comparisons(conn, 'ws')
                assert list(incomplete) == []
                assert {tuple(sorted((a, b))) + (n,) for a, _, _, b, _, _, n in pairs} == {
                    tuple(sorted(('large', w))) + (1,) for w in words}
            finally:
                conn.set_progress_handler(None, 0)
            return len(ticks)

    for first in (True, False):
        smaller, larger = (instructions(n, first) for n in (64, 128))
        assert larger < 2.5 * smaller, (first, smaller, larger)


def test_common_posting_sort_holds_only_the_file_id_and_occurrences(tmp_path):
    from contextlib import closing

    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.hygiene_review import copy_comparisons

    with closing(connections.open_db(tmp_path / 'index.db', encryption_key=b'x'*32)) as conn:
        chunk_projection.init_schema(conn)
        statements = []
        conn.set_trace_callback(statements.append)
        incomplete, _ = copy_comparisons(conn, 'ws')
        list(incomplete)
        conn.set_trace_callback(None)
        sql, = (s for s in statements if 'ORDER BY m.path' in s)
        ops = list(conn.execute('EXPLAIN ' + sql))
        widths = [ops[i-1][3] for i, op in enumerate(ops) if op[1] == 'SorterInsert' and ops[i-1][1] == 'MakeRecord']
        assert widths and max(widths) <= 2, widths


def test_unspaced_letters_count_as_words_alongside_spaced_words():
    from daecore.documents.hygiene import text_features
    from daecore.storage.index.hygiene_review import content_signals

    line = '見直した文章'
    features = text_features('\n'.join([line] * 12))
    assert features['word_count'] == 12 * len(line)
    assert 'nearly_empty' not in content_signals(features)
    assert text_features('Latin日本ABC१२३')['word_count'] == 4


def test_csv_rows_exempt_the_header_and_multiline_cells_but_other_records_still_count():
    from daecore.documents.hygiene import HygieneEvidence
    from daecore.documents.readers import file_reader
    from daecore.storage.index.hygiene_review import content_signals

    for name, text, expected in [('sample.csv', 'region,value\n' + '"East\nzone",8\n' * 12, 0),
                                 ('sample.log', 'East,8\n' * 12, 12)]:
        read = file_reader(name, declared=True).read(text.encode(), name, {})
        features = HygieneEvidence.from_reader(read).features
        assert features['pattern_line_count'] == expected
        assert ('no_readable_sentences' in content_signals(features)) == bool(expected)
        assert ('looks_like_machine_output' in content_signals(features)) == bool(expected)


def test_nested_record_fingerprints_and_examples_use_the_readers_order(tmp_path):
    from contextlib import closing

    from daecore.documents.hygiene import HygieneEvidence, unit_fingerprint
    from daecore.documents.readers import file_reader
    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.document_writers import IndexedDocument, write_document
    from daecore.storage.index.hygiene_review import matching_examples

    data = b'[{"label":"one","nested":[{"label":"two"}]},{"label":"three"}]'
    with closing(connections.open_db(tmp_path / 'records.db', encryption_key=b'x'*32)) as conn:
        chunk_projection.init_schema(conn)
        for path in ('a.json', 'b.json'):
            result = file_reader(path, declared=True).read(data, path, {})
            ordinals = [unit.location.record_ordinal for unit in result.units]
            assert ordinals == [0, 2, 1]
            expected = [result.retained_units[i] for i in ordinals]
            evidence = HygieneEvidence.from_reader(result)
            write_document(conn, IndexedDocument('ws', path, 'live', result.document.input_digest.hex(), None,
                                                 record_units=result.retained_units, hygiene=evidence))
        examples = matching_examples(conn, 'ws', 'a.json', 'b.json')
        assert [(e['unit'], e['other_unit'], e['text']) for e in examples] == [
            (i, i, text) for i, text in enumerate(expected, 1)]
        assert evidence.units == tuple(map(unit_fingerprint, expected))
