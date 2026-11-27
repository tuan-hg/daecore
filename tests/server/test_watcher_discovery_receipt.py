"""An event accepted under one policy can only commit a file decision under the served policy."""
from hashlib import sha256

import pytest
from watchdog.events import FileModifiedEvent

from daecore.workspace.registry import load_registry
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry


@pytest.mark.parametrize('policy', ['ignored', 'new_owner'])
@pytest.mark.parametrize('watched_corpus', [60000], indirect=True)
def test_a_queued_edit_uses_the_policy_in_force_on_its_turn(watched_corpus, policy):
    harness = watched_corpus
    key = 'docs/anchor.md'
    path = harness.root / key
    sibling = harness.root / 'docs/keep.md'
    sibling.write_text('# Keep\n\nStill in the corpus.', encoding='utf-8')
    harness.serving.watchers.reconcile_documents('startup')
    assert harness.file('docs/keep.md').verdict == 'indexed'
    before = harness.file(key)
    assert before.source_name == 'docs' and before.verdict == 'indexed'
    path.write_bytes(b'# After\n\nNew contents after accepting the watch.')
    harness.emit(FileModifiedEvent(str(path)))
    assert harness.file(key).pending == 'read'
    stanza = docs_source_stanza('ws-test', name='new_owner', path='docs')
    if policy == 'ignored':
        stanza = docs_source_stanza('ws-test', files=('keep.md',))
        stanza += '\n[workspace."ws-test".discovery]\nenabled = false\n'
    sync_authority_with_registry({'ws-test': stanza})
    assert load_registry().get('ws-test').availability == 'available'
    assert harness.serving.watchers.apply_workspace_policy('ws-test')
    harness.serving.close()
    after = harness.file(key)
    if policy == 'ignored':
        assert after is None
    else:
        assert after.source_name == after.stored_source_name == 'new_owner'
        assert after.stored_fingerprint == sha256(path.read_bytes()).hexdigest()
