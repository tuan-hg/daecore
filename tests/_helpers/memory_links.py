"""Whole-fixture link snapshots assembled through the production page readers."""
from daecore.memory.index_projection import current_memory_link_owners, current_memory_link_page
from daecore.storage.index.document_state import read_memory_links


def current_memory_links(conn, record):
    links = {owner: [] if ready else None for owner, ready in current_memory_link_owners(conn, record).items()}
    after = None
    while True:
        page, following = current_memory_link_page(conn, record, after=after, limit=2)
        for _position, owner, link in page:
            if link is not None:
                links[owner].append(link)
        if following is None:
            return {owner: tuple(found) if found is not None else None for owner, found in links.items()}
        assert following != after, 'link pagination did not advance'
        after = following


def stored_memory_links(conn, memory_id):
    result = {}
    for owner, revision in conn.execute('SELECT owner, revision FROM memory_link_owners WHERE memory_id = ?', (memory_id,)):
        links, after = [], -1
        while page := read_memory_links(conn, memory_id, owner, after=after, limit=2):
            links.extend(page)
            after = page[-1].ordinal
        result[owner] = revision, tuple(links)
    return result
