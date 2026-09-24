from __future__ import annotations

import math

from daecore.retrieval.evidence import (
    EVIDENCE_SCHEMA_VERSION,
    attach_evidence,
    content_hash,
    evidence_for_result,
    format_evidence_line,
)


class _Config:
    def index_signature(self) -> str:
        return 'idx-sig-1'


def _result(**overrides) -> dict:
    row = {
        'chunk_id': 'c1',
        'source': 'lessons',
        'source_path': 'docs/lessons.md',
        'section_path': 'A > B',
        'text': 'retrieved body',
        'score': 0.123456789,
    }
    row.update(overrides)
    return row


def test_content_hash_is_full_deterministic_sha256() -> None:
    assert len(content_hash('body')) == 64
    assert content_hash('body') == content_hash('body')
    assert content_hash(None) == content_hash('')


def test_evidence_stamps_schema_rank_pipeline_and_signature() -> None:
    evidence = evidence_for_result(
        _result(),
        index_signature=_Config().index_signature(),
        pipeline='hybrid',
        rank=3,
    )
    assert evidence['schema_version'] == EVIDENCE_SCHEMA_VERSION
    assert evidence['rank'] == 3
    assert evidence['retrieval_pipeline'] == 'hybrid'
    assert evidence['index_signature'] == 'idx-sig-1'
    assert evidence['scores']['similarity'] == 0.123457


def test_attach_copies_rows_and_assigns_one_based_rank() -> None:
    rows = [_result(), _result(chunk_id='c2')]
    enriched = attach_evidence(rows, object(), pipeline='hybrid')
    assert [row['evidence']['rank'] for row in enriched] == [1, 2]
    assert all('evidence' not in row for row in rows)


def test_every_row_uses_one_batch_signature():
    from unittest.mock import Mock

    config = Mock()
    config.index_signature.side_effect = ['first', 'second']
    enriched = attach_evidence([_result(), _result(chunk_id='c2')], config, pipeline='hybrid')
    assert [row['evidence']['index_signature'] for row in enriched] == ['first', 'first']
    config.index_signature.assert_called_once_with()
    assert attach_evidence([], config, pipeline='hybrid') == []
    config.index_signature.assert_called_once_with()

def test_coordinates_surface_attribution_and_only_finite_top_posteriors() -> None:
    evidence = evidence_for_result(
        _result(
            content_types=['decision', 'trap'],
            facet_posteriors={
                'decision': 0.82,
                'trap': 0.4,
                'mechanism': 0.1,
                'bad': math.inf,
            },
            origin='imported',
            origin_subtype='claude',
            governance='mirrored',
            attention='dormant',
            zone='api',
            valid_at='2026-01-01',
            invalid_at=None,
        ),
        index_signature=None,
        pipeline='hybrid',
    )
    coordinates = evidence['coordinates']
    assert coordinates['content_types'] == ['decision', 'trap']
    assert coordinates['origin'] == 'imported'
    assert coordinates['governance'] == 'mirrored'
    assert coordinates['attention'] == 'dormant'
    # Retired axes never surface: source zones and a copied validity interval.
    assert not {'zone', 'valid_interval'} & set(coordinates)
    assert coordinates['facet_posteriors'] == {
        'decision': 0.82,
        'trap': 0.4,
        'mechanism': 0.1,
    }


def test_evidence_line_contains_compact_provenance() -> None:
    [row] = attach_evidence(
        [_result(content_types=['decision'], origin='declared', corpus_state='live')],
        object(),
        pipeline='hybrid',
    )
    line = format_evidence_line(row)
    assert 'chunk_id=c1' in line
    assert 'pipeline=hybrid' in line
    assert 'content_types=decision' in line
    assert 'origin=declared' in line
    assert 'corpus_state=live' in line
    assert format_evidence_line({'chunk_id': 'x'}) == ''
