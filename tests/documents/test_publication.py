"""Only unambiguous document metadata may remove current text from search."""
import pytest

from daecore.documents.publication import document_is_sealed


@pytest.mark.parametrize(('template', 'status'), [
    *[('Status: {status}\n\nBody.', status)
      for status in ('archived', 'sealed', 'superseded', 'retired', 'withdrawn', 'deprecated')],
    ('# Guide\n\n> **Status:** {status}\n> **Owner:** [Team](team.md)\n\n## Prior design\n\nBody.', 'archived'),
    ('# Guide\n\n**Status** : **{status}**\n\nBody.', 'archived'),
    ('---\ntitle: Guide\nstatus: "{status}" # publication\n---\n\n# Guide\n\nBody.', 'archived'),
    ("+++\nstatus = '{status}' # publication\n+++\n\n# Guide\n\nBody.", 'archived'),
])
def test_explicit_opening_status_survives_supported_header_forms(status, template):
    assert document_is_sealed(template.format(status=status), markdown=True)


@pytest.mark.parametrize('text', [
    '', '# Archived\n\nCurrent guide to archives.', 'ARCHIVED\n\nCurrent guide.',
    '# Guide\n\n```text\nStatus: Archived\n```\n',
    '# Guide\n\n    Status: Archived\n',
    '# Guide\n\nAn example follows.\n\nStatus: Archived',
    '# Guide\n\nExample:\n\n> Status: Archived',
    '# Guide\n\nHistory:\nStatus: Archived',
    '# Guide\n\n[Status: Archived](old.md)',
    '# Guide\n\n`Status: Archived`',
    '# Guide\n\nStatus: [Archived](old.md)',
    '# Guide\n\nCurrent design.\n\n> **Status:** Archived',
    '# Guide\n\n## Prior design\n\nStatus: Archived',
    '# Guide\n\n- Status: Archived', '# Guide\n\n>> Status: Archived',
    '<!--\nStatus: Archived\n-->\n# Guide',
    '---\nexample: |\n  status: archived\n---\n# Guide',
    '---\nstatus: |\n  archived\n---\n# Guide',
    '---\nstatus: [archived]\n---\n# Guide',
    '---\nstatus: archived\nstatus: current\n---\n# Guide',
    '---\nstatus: archived\nstatus: archived\n---\n# Guide',
    '---\nstatus: "archived\n---\n# Guide',
    '---\nstatus: "\\U00110000"\n---\n# Guide',
    '---\nstatus: "\\UFFFFFFFF"\n---\n# Guide',
    '---\nstatus: archived\n# Never closed',
    '+++\nstatus = "archived"\nstatus = "current"\n+++',
    '---\nstatus: current\n---\n# Guide\n\n> Status: Archived',
    'Status: Archived\nStatus: Current\n\nBody.',
    'Status: Archived\nStatus: Unknown\n\nBody.',
    'Status: Not archived\n\nBody.', 'Status: Promoted\n\nBody.',
    'Status: Promoted; not sealed as history\n\nBody.',
    'Status: Promoted; sealed as history only after approval\n\nBody.',
    '# Guide\n\nThe old design was promoted and sealed as history.',
    '\n' * 80 + 'Status: Archived',
    'Status: Archived' + ' ' * 8192,
    'Status: Archived\n' + 'Owner: Team\n' * 100,
])
def test_ambiguous_headers_and_examples_remain_searchable(text):
    assert not document_is_sealed(text, markdown=True)


@pytest.mark.parametrize('markdown', [True, False])
def test_opening_metadata_has_bounded_work_and_handles_windows_text(markdown):
    assert document_is_sealed('\ufeffStatus: ARCHIVED\r\n\r\nBody.', markdown=markdown)
    assert document_is_sealed('Status: Promoted; sealed as history\n\nBody.', markdown=markdown)
    assert document_is_sealed('Status: Archived\n\nBody.\n' + 'x' * 100_000, markdown=markdown)
    assert not document_is_sealed('Current body.\n\nStatus: Archived', markdown=markdown)


def test_plaintext_does_not_inherit_markdown_header_syntax():
    assert not document_is_sealed('# Guide\n\n> **Status:** Archived', markdown=False)
    assert not document_is_sealed('Example:\nStatus: Archived', markdown=False)


def test_captured_byte_prefix_cannot_masquerade_as_a_complete_short_document():
    header = 'Status: Archived\nOwner: ' + '🙂' * 100 + '\n'
    assert document_is_sealed(header, markdown=True)
    assert not document_is_sealed(header, markdown=True, complete_input=False)
    assert document_is_sealed(header + '\nBody.\n', markdown=True, complete_input=False)
