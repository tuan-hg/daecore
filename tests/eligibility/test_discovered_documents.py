from __future__ import annotations

import pytest

from daecore.eligibility import DiscoveredFile, ExcludedPath, consider_discovered
from daecore.ignore_policy import WorkspaceIgnore
from tests._helpers import extracted_documents as fixtures

pytestmark = pytest.mark.ci


@pytest.mark.parametrize('suffix', ['pdf', 'docx', 'pptx'])
@pytest.mark.usefixtures('held_decoder')
def test_extracted_documents_keep_the_identity_of_the_original_bytes(tmp_path, suffix):
    import hashlib

    path = getattr(fixtures, suffix)(tmp_path / f'guide.{suffix}')
    decision = consider_discovered(tmp_path, path, ignore_rules=WorkspaceIgnore(tmp_path))
    assert isinstance(decision, DiscoveredFile) and decision.rel_path == path.name
    outcome = fixtures.decoded(path)
    assert outcome.disposition == 'parsed' and fixtures.TEXT in outcome.text
    assert outcome.result.document.input_digest == hashlib.sha256(path.read_bytes()).digest()


def test_document_reports_obey_repository_ignore_rules(tmp_path):
    (tmp_path / '.git').mkdir()
    (tmp_path / '.git' / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (tmp_path / '.gitignore').write_text('eval/private/\n', encoding='utf-8')
    report = tmp_path / 'eval' / 'reports' / 'findings.pdf'
    report.parent.mkdir(parents=True)
    fixtures.pdf(report)
    rules = WorkspaceIgnore(tmp_path)
    candidate = consider_discovered(tmp_path, report, ignore_rules=rules)
    assert isinstance(candidate, DiscoveredFile)
    private = tmp_path / 'eval' / 'private' / 'input.pdf'
    private.parent.mkdir(parents=True)
    fixtures.pdf(private)
    exclusion = consider_discovered(tmp_path, private, ignore_rules=rules)
    assert isinstance(exclusion, ExcludedPath) and 'ignore policy' in exclusion.reason
