"""group_logical_sections regroups `(part N/M)` fragments."""
from __future__ import annotations

from daecore.retrieval.build.source import group_logical_sections


def _c(source_path, section_path, content='x'):
    chunk = {'source_path': source_path, 'section_path': section_path, 'content': content}
    if 'part ' in (section_path or ''):
        chunk['metadata'] = {'classification_group': 'test-generated-section'}
    return chunk


def test_two_split_incident_records_under_one_heading_stay_independent(tmp_path):
    from daecore.parsers.builtin import parse_dated_incidents

    path = tmp_path / 'incidents.md'
    body_a = 'First record retains the rollback evidence. ' * 240
    body_b = 'Second record checks the deployment settings. ' * 240
    path.write_text(f'## 2026-10-19 Release\n- **Issue:** {body_a}\n- **Issue:** {body_b}\n', encoding='utf-8')
    chunks = parse_dated_incidents(path, 'docs', {}, tmp_path)
    starts = [i for i, c in enumerate(chunks) if '(part 1/' in (c.get('section_path') or '')]
    assert len(starts) == 2
    expected = [chunks[starts[0]:starts[1]], chunks[starts[1]:]]
    assert all(len(group) > 1 for group in expected)
    for ordering in (chunks, chunks[::-1]):
        groups = group_logical_sections(ordering)
        assert sorted([[c['content'] for c in group] for group in groups]) == sorted(
            [[c['content'] for c in group] for group in expected])


def test_split_record_identity_survives_edits_elsewhere_and_repeats_classify_once(tmp_path):
    from daecore.parsers.builtin import parse_dated_incidents
    from daecore.retrieval.build.facets import classify_and_stamp_facets
    from tests._helpers.classification import FakeClassifier

    path = tmp_path / 'incidents.md'
    body = 'This record retains the rollback evidence. ' * 240
    record = f'## 2026-10-19 Release\n- **Issue:** {body}\n'
    path.write_text(record, encoding='utf-8')

    def groups():
        return {(c.get('metadata') or {}).get('classification_group')
                for c in parse_dated_incidents(path, 'docs', {}, tmp_path)} - {None}

    before = groups()
    assert len(before) == 1
    path.write_text('## 2026-10-18 Earlier\n- **Issue:** Short note.\n' + record, encoding='utf-8')
    assert groups() == before  # an earlier insertion does not reclassify the record
    path.write_text(record + record, encoding='utf-8')
    repeated = parse_dated_incidents(path, 'docs', {}, tmp_path)
    assert groups() == before

    class Recording(FakeClassifier):
        version, tau_version = 'clf-test', 'tau-test'

        def classify_batch(self, texts, *, on_progress=None):
            return [self.classify(text) for text in texts]

    classifier = Recording()
    from daecore.config import Config, SourceConfig

    config = Config(repo_root=tmp_path, config_path=None, index_path=tmp_path / 'index.db',
                    embedder_model='test', reranker_model='test',
                    sources=(SourceConfig(name='docs', path='incidents.md'),))
    classify_and_stamp_facets(config, repeated, classifier=classifier, workspace_id='ws-a')
    single = '\n\n'.join(c['content'] for c in repeated[:len(repeated) // 2])
    assert classifier.calls == [single]  # identical records share one classifier input


def test_authored_part_labels_without_parser_identity_do_not_merge():
    chunks = [{'source_path': 'note.md', 'section_path': f'Heading (part {i}/2)', 'content': str(i)}
              for i in (1, 2)]
    assert group_logical_sections(chunks) == [[chunk] for chunk in chunks]


class GroupLogicalSectionsTests:
    def test_multi_part_heading_reassembles_to_one_group(self):
        chunks = [
            _c('docs/a.md', '## Overview (part 1/3)', 'p1'),
            _c('docs/a.md', '## Overview (part 2/3)', 'p2'),
            _c('docs/a.md', '## Overview (part 3/3)', 'p3'),
        ]
        groups = group_logical_sections(chunks)
        assert len(groups) == 1
        assert ([c['content'] for c in groups[0]]) == ['p1', 'p2', 'p3']

    def test_single_part_section_is_its_own_group(self):
        chunks = [_c('docs/a.md', '## A'), _c('docs/a.md', '## B')]
        groups = group_logical_sections(chunks)
        assert len(groups) == 2

    def test_named_records_with_the_same_heading_remain_independent(self):
        records = [_c('log.md', 'Release :: Issue', 'Keep rollback evidence.'),
                   _c('log.md', 'Release :: Issue', 'Run the deployment checks.')]
        for chunks in (records, records[::-1]):
            groups = group_logical_sections(chunks)
            assert groups == [[chunk] for chunk in chunks]

    def test_unsplit_heading_does_not_join_a_different_split_section(self):
        chunks = [_c('guide.md', '## Setup', 'An independent introduction.'),
                  _c('guide.md', '## Setup (part 2/2)', 'Second half.'),
                  _c('guide.md', '## Setup (part 1/2)', 'First half.')]
        groups = group_logical_sections(chunks)
        assert groups == [[chunks[0]], [chunks[2], chunks[1]]]

    def test_distinct_sections_not_merged_even_when_one_is_split(self):
        chunks = [
            _c('docs/a.md', '## Intro'),
            _c('docs/a.md', '## Body (part 1/2)', 'b1'),
            _c('docs/a.md', '## Body (part 2/2)', 'b2'),
        ]
        groups = group_logical_sections(chunks)
        assert len(groups) == 2
        assert len(groups[0]) == 1            # Intro alone
        assert ([c['content'] for c in groups[1]]) == ['b1', 'b2']

    def test_no_heading_split_preamble_fragments_merge(self):
        chunks = [_c('docs/a.md', 'part 1/2', 'pre1'), _c('docs/a.md', 'part 2/2', 'pre2')]
        groups = group_logical_sections(chunks)
        assert len(groups) == 1
        assert ([c['content'] for c in groups[0]]) == ['pre1', 'pre2']

    def test_none_section_chunks_stay_singletons(self):
        # dated_entries chunks emit no section_path — distinct bullets must NOT merge.
        chunks = [
            _c('docs/agents/logs/lessons.md', None, 'TRAP one'),
            _c('docs/agents/logs/lessons.md', None, 'PATTERN two'),
            _c('docs/agents/logs/lessons.md', None, 'TRAP three'),
        ]
        groups = group_logical_sections(chunks)
        assert len(groups) == 3
        assert all(len(g) == 1 for g in groups)

    def test_same_heading_different_files_not_merged(self):
        chunks = [
            _c('docs/a.md', '## Setup (part 1/2)', 'a1'),
            _c('docs/b.md', '## Setup (part 1/2)', 'b1'),
        ]
        groups = group_logical_sections(chunks)
        assert len(groups) == 2

    def test_first_encounter_order_preserved(self):
        chunks = [_c('docs/a.md', '## Z'), _c('docs/a.md', '## A'), _c('docs/a.md', '## M')]
        groups = group_logical_sections(chunks)
        assert ([g[0]['section_path'] for g in groups]) == ['## Z', '## A', '## M']

    def test_fragments_sorted_by_part_number_not_input_order(self):
        # Fed out of part order (part 3, 1, 2) — as `ORDER BY rowid` yields after
        # a partial-part delta re-insert — the group must reassemble in part
        # order so the section text is canonical regardless of input order.
        chunks = [
            _c('docs/a.md', '## Overview (part 3/3)', 'p3'),
            _c('docs/a.md', '## Overview (part 1/3)', 'p1'),
            _c('docs/a.md', '## Overview (part 2/3)', 'p2'),
        ]
        groups = group_logical_sections(chunks)
        assert len(groups) == 1
        assert ([c['content'] for c in groups[0]]) == ['p1', 'p2', 'p3']

    def test_in_order_fragments_unchanged_by_sort(self):
        # Parser order already equals part order — the sort is a no-op (this is
        # the full-rebuild path; its reassembly must not change).
        chunks = [
            _c('docs/a.md', '## Overview (part 1/3)', 'p1'),
            _c('docs/a.md', '## Overview (part 2/3)', 'p2'),
            _c('docs/a.md', '## Overview (part 3/3)', 'p3'),
        ]
        groups = group_logical_sections(chunks)
        assert ([c['content'] for c in groups[0]]) == ['p1', 'p2', 'p3']

    def test_bare_preamble_fragments_sorted_by_part_number(self):
        # No-heading split fragments (`part N/M`) fed reversed must also reorder.
        chunks = [
            _c('docs/a.md', 'part 2/2', 'pre2'),
            _c('docs/a.md', 'part 1/2', 'pre1'),
        ]
        groups = group_logical_sections(chunks)
        assert len(groups) == 1
        assert ([c['content'] for c in groups[0]]) == ['pre1', 'pre2']

    def test_empty_input(self):
        assert group_logical_sections([]) == []
