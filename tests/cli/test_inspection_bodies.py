"""The Markdown inspection shows the exact related bodies the caller requested."""
from daecore.cli.commands.retrieval.inspection import render_inspection_markdown
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.records import make_record


def test_markdown_inspection_prints_every_expanded_body_whole():
    root = make_record('The current wording.')
    prior = make_record('Earlier wording.\n\n    Indentation stays exact.\n' + 'large body\n' * 4000)
    successor = make_record('Successor wording.')

    payload = {
        'id': root.id, 'lane': 'owned_memory',
        'record': {**root.to_dict(), 'current': True, 'revision_identity': root.correction_revision_identity,
                   'governance': 'owned'},
        'expanded_bodies': {prior.id: prior.content, successor.id: successor.content},
    }
    result = render_inspection_markdown(payload)
    assert prior.content in result and successor.content in result
    assert 'Earlier wording.' in result and root.content in result
    assert prior.id[4:36] in result and successor.id[4:36] in result
    assert mem_ref('unrelated') not in result
