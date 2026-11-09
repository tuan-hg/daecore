"""Root spellings name only held documents in the selected workspaces."""
from contextlib import closing

import pytest

from daecore.documents.identity import document_id
from daecore.storage.index.connections import open_db
from daecore.workspace.registry import load_registry
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.server._link_fixture import OTHER, WS, _write
from tests.server._link_fixture import served as served


@pytest.mark.parametrize('spelling', ['guide.md', './docs\\guide.md', 'DOCS/GUIDE.MD', 'absolute'])
def test_root_paths_resolve_to_the_same_held_document(served, spelling):
    if spelling == 'absolute':
        root = next(entry.root_path for entry in load_registry().workspaces if entry.workspace_id == WS)
        spelling = root.replace('\\', '/') + '/docs/guide.md'
    result = served.tools['explore_link'](root=spelling, workspaces=['test'])
    packet = rendered(result)
    assert not result.is_error, packet
    assert packet['root'] == shown(document_id(WS, 'docs/guide.md'))


def test_ambiguous_filenames_name_paths_and_unheld_roots_point_to_name_search(served):
    with closing(open_db(served.base)) as conn:
        _write(conn, OTHER, 'other/guide.md', '# Other guide\n')
        conn.commit()
    result = served.tools['explore_link'](root='guide.md', workspaces='all')
    packet = rendered(result)
    assert result.is_error and packet['error']['code'] == 'ambiguous_root'
    assert 'docs/guide.md' in packet['error']['message'] and 'other/guide.md' in packet['error']['message']
    outside = served.tools['explore_link'](root='src/unheld.py', workspaces='all')
    refused = rendered(outside)
    assert outside.is_error and refused['error']['code'] == 'not_indexed'
    assert refused['outcome'] == 'refused'
    assert 'browse' in refused['error']['action'] and 'named_file' in refused['error']['action']
