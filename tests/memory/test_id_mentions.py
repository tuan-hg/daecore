"""Written evidence ids retain their exact spelling and text ownership."""
import dataclasses

import pytest

from daecore.documents.links import written_links
from daecore.memory.index_projection import memory_link_owners
from daecore.memory.records.coordinates import Origin
from tests._helpers.annotations import make_annotation
from tests._helpers.records import make_record


@pytest.mark.parametrize('kind', ['mem', 'imp', 'corp', 'doc'])
@pytest.mark.parametrize('width', range(8, 65))
def test_every_supported_lookup_width_is_a_mention(kind, width):
    target = f'{kind}_' + 'a' * width
    text = f'\ufeffé🙂\r\nSee {target} and `{target}`.'
    ((owner, _revision, links),) = memory_link_owners(make_record(text))
    assert owner == 'body'
    assert [(link.form, link.kind, link.target_kind, link.target) for link in links] == [
        ('mention', 'id', 'id', target), ('mention', 'id', 'id', target),
    ]
    for link in links:
        assert text.encode()[link.start:link.end].decode() == link.written == target


@pytest.mark.parametrize('text', [
    'mem_abcdef0', 'mem_' + 'a' * 65, 'mem_ABCDEF12', 'mem_abcdef12x', 'xmem_abcdef12',
    'mem_abcdef12_extra', 'folder/mem_abcdef12', 'mem_abcdef12.txt',
    'https://example.com/mem_abcdef12', '<!-- mem_abcdef12 -->',
    '```text\nmem_abcdef12\n```', '    mem_abcdef12\n',
    '---\nid: mem_abcdef12\n---\nBody.',
])
def test_nonreferences_and_excluded_markdown_stay_text(text):
    ((_, _, links),) = memory_link_owners(make_record(text))
    assert not [link for link in links if link.kind == 'id']


def test_ids_are_derived_only_from_owned_bodies_and_active_local_notes():
    text = 'See mem_abcdef12 and `doc_12345678`.'
    assert not written_links(text, markdown_text=True)
    imported = make_record(text, origin=Origin.IMPORTED)
    assert memory_link_owners(imported) == ()
    active = make_annotation(text)
    stale = make_annotation('See mem_deadbeef.')
    noted = dataclasses.replace(imported, metadata={**imported.metadata,
        'annotations': [active], 'annotations_stale': [stale]})
    ((owner, revision, links),) = memory_link_owners(noted)
    assert (owner, revision) == (active['event_id'], active['revision'])
    assert [link.target for link in links] == ['mem_abcdef12', 'doc_12345678']


@pytest.mark.parametrize('delimiters', ['_', '__', '___', '*', '**', '***'])
def test_markdown_emphasis_is_not_part_of_an_identifier(delimiters):
    target = 'mem_abcdef12345678'
    text = f'See {delimiters}{target}{delimiters}. Keep {target}_extra as text.'
    ((_, _, links),) = memory_link_owners(make_record(text))
    assert len(links) == 1
    assert links[0].written == links[0].target == target
    assert text.encode()[links[0].start:links[0].end] == target.encode()
