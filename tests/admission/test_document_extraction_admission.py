from __future__ import annotations

import pytest

from daecore.admission.cascade import classify_workspace
from daecore.admission.discovery import consider_discovery_file
from daecore.admission.prototypes import RELEASE_BANDS
from daecore.parsers import source_text_overrides
from daecore.parsers.auto import parse_auto_outcome
from tests._helpers import extracted_documents as fixtures
from tests.admission._support import _AbstainingStudent, _inject_stub_prototypes, _MarkerEmbedder

pytestmark = pytest.mark.ci


@pytest.mark.parametrize('suffix', ['pdf', 'docx', 'pptx'])
def test_extracted_documents_reach_admission_as_text_and_keep_the_frozen_bytes(tmp_path, monkeypatch, suffix):
    _inject_stub_prototypes(monkeypatch)
    factory = getattr(fixtures, suffix)
    path = factory(tmp_path / f'guide.{suffix}')
    embed = _MarkerEmbedder({'JUNKMARK': [0., 1.]}, [1., 0.])
    report = classify_workspace(tmp_path, embed_fn=embed, student_model=_AbstainingStudent(),
                                bands=RELEASE_BANDS, capture_content_snapshot=True)
    assert [item.rel_path for item in report.admitted] == [path.name]
    assert any(fixtures.TEXT in sample for batch in embed.calls for sample in batch)
    store = report.content_snapshot_store
    try:
        original = path.read_bytes()
        path.write_bytes(b'changed after admission')
        with source_text_overrides(store.source_mapping(tmp_path)):
            outcome = parse_auto_outcome(path, 'docs', {}, tmp_path)
        assert outcome.disposition == 'parsed'
        assert fixtures.TEXT in outcome.input_text
        import hashlib
        assert outcome.input_content_hash == hashlib.sha256(original).hexdigest()
    finally:
        store.close()


def test_unextractable_document_never_reaches_semantic_admission(tmp_path):
    import json

    from daecore.admission.report_codec import report_from_payload, report_to_payload

    fixtures.pdf(tmp_path / 'image-only.pdf', ('',))

    def reject_call(_texts):
        pytest.fail('No text is available for the admission model')

    report = classify_workspace(tmp_path, embed_fn=reject_call, bands=RELEASE_BANDS)
    assert len(report.rejected) == 1
    assert (report.rejected[0].stage, report.rejected[0].reason) == ('extraction', 'no_text_layer')
    payload = json.loads(json.dumps(report_to_payload(report)))
    restored = report_from_payload(payload, root=tmp_path)
    assert tuple(restored.rejected) == tuple(report.rejected)
    payload['rejected'][0]['stage'] = 'unknown-stage'
    with pytest.raises(ValueError, match='verdict metadata'):
        report_from_payload(payload, root=tmp_path)


def test_document_reports_obey_repository_ignore_rules(tmp_path):
    (tmp_path / '.git').mkdir()
    (tmp_path / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (tmp_path / '.gitignore').write_text('eval/private/\n', encoding='utf-8')
    report = tmp_path / 'eval' / 'reports' / 'findings.pdf'
    report.parent.mkdir(parents=True)
    fixtures.pdf(report)
    candidate, exclusion = consider_discovery_file(tmp_path, report)
    assert candidate is not None and exclusion is None
    private = tmp_path / 'eval' / 'private' / 'input.pdf'
    private.parent.mkdir(parents=True)
    fixtures.pdf(private)
    candidate, exclusion = consider_discovery_file(tmp_path, private)
    assert candidate is None
    assert exclusion is not None and 'ignore policy' in exclusion.reason
