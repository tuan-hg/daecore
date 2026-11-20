"""The Markdown inspection shows the exact related bodies the caller requested."""
from daecore.cli.commands.retrieval.inspection import render_inspection_markdown
from tests._helpers.evidence_ids import mem_ref
from tests._helpers.memory_revisions import observation_fixture
from tests._helpers.records import make_record


def test_inspection_explains_pending_and_unavailable_labels_without_inventing_a_type():
    record = make_record('exact evidence')
    for state, reason in [('pending', 'pending'), ('unavailable', 'unavailable (no classifier is staged)'),
                          (None, 'unknown (labels could not be read)')]:
        payload = {'id': record.id, 'lane': 'owned_memory', 'record': {
            **record.to_dict(), 'current': True, 'revision_identity': record.correction_revision_identity,
            'memory_revision': observation_fixture(record).memory_revision,
            'governance': 'owned', 'classification': state, 'content_types': None,
        }}
        shown = render_inspection_markdown(payload)
        assert f'- classification: {reason}' in shown
        assert 'content_types' not in shown and record.content in shown


def test_markdown_inspection_prints_every_expanded_body_whole():
    root = make_record('The current wording.')
    prior = make_record('Earlier wording.\n\n    Indentation stays exact.\n' + 'large body\n' * 4000)
    successor = make_record('Successor wording.')

    payload = {
        'id': root.id, 'lane': 'owned_memory',
        'record': {**root.to_dict(), 'current': True, 'revision_identity': root.correction_revision_identity,
                   'memory_revision': observation_fixture(root).memory_revision,
                   'governance': 'owned'},
        'expanded_bodies': {prior.id: prior.content, successor.id: successor.content},
    }
    result = render_inspection_markdown(payload)
    assert prior.content in result and successor.content in result
    assert 'Earlier wording.' in result and root.content in result
    assert prior.id[4:36] in result and successor.id[4:36] in result
    assert mem_ref('unrelated') not in result


def test_markdown_inspection_says_why_an_imported_memory_has_no_history():
    from daecore.memory.evidence_inspection import OWNED_ONLY_NOTE
    from daecore.memory.records.coordinates import Origin

    record = make_record('An imported observation.', origin=Origin.IMPORTED, origin_subtype='codex')
    payload = {'id': record.id, 'lane': 'mirrored_memory', 'record': {
        **record.to_dict(), 'current': True, 'revision_identity': record.correction_revision_identity,
        'memory_revision': observation_fixture(record).memory_revision, 'governance': 'source'}}

    assert f'_{OWNED_ONLY_NOTE}_' in render_inspection_markdown(payload)


def test_missing_code_references_say_since_when_no_check_found_each_name():
    record = make_record('Use `old_name` and `other_name`.')
    payload = {
        'id': record.id, 'lane': 'owned_memory',
        'record': {**record.to_dict(), 'current': True, 'revision_identity': record.correction_revision_identity,
                   'memory_revision': observation_fixture(record).memory_revision, 'governance': 'owned'},
        'code_references': {'total': 2, 'published_at': '2026-11-04T09:00:00-05:00', 'items': [
            {'reference': name, 'kinds': ['identifier'], 'since': since, 'workspaces': [
                {'workspace': 'daecore', 'missing_since': since}]}
            for name, since in (('old_name', '2026-11-01T09:00:00-05:00'), ('other_name', '2026-11-03T09:00:00-05:00'))]},
    }
    shown = render_inspection_markdown(payload)
    assert '## Missing code references (2)' in shown and 'does not make the memory wrong' in shown
    assert 'As of the check published `2026-11-04T09:00:00-05:00`.' in shown
    assert '- `old_name`, not found since `2026-11-01T09:00:00-05:00`' in shown
    assert '- `other_name`, not found since `2026-11-03T09:00:00-05:00`' in shown
