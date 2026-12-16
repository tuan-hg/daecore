"""Name checks retire only unreferenced listings, in short writer turns."""

from datetime import UTC, datetime

import pytest

from tests._helpers.name_rounds import publish_round

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
START = datetime(2026, 10, 20, tzinfo=UTC).timestamp()


def test_cleanup_skips_the_contents_of_a_live_listing(store):
    listed = tuple((f'link/{i:04}', f'/workspace/{i:04}') for i in range(3000))
    assert publish_round(store, START, aliases={'workspace': listed}).published
    conn = store.database._connection()
    steps = 0

    def progress():
        nonlocal steps
        steps += 100
        return 0

    conn.set_progress_handler(progress, 100)
    try:
        assert store.database.retire_name_rounds(4) == 0
    finally:
        conn.set_progress_handler(None, 0)
    # Even one instruction per file would exceed this. Leave room for other
    # round tables, transaction overhead and SQLite query plan differences.
    assert steps < len(listed)


def test_cleanup_stays_bounded_across_live_and_abandoned_listings(store):
    listed = (('path.py', '/workspace/path.py'),)
    assert publish_round(store, START, workspaces=('a', 'b'), aliases={'a': listed, 'b': listed}).published
    rid = store.database.name_published_round()
    live = {project.alias_map for project in store.database.name_round_projects(rid).values()}
    # Each project owns its listing, so a change to one never reaches another with the same files.
    assert len(live) == 2

    def kept():
        return {alias_map for alias_map in live if list(map(tuple, store.database.name_alias_pairs(alias_map)))
                == list(listed)}

    conn = store.database._connection()
    with conn:
        conn.executemany('INSERT INTO name_alias_maps VALUES(?,?,?)',
                         ((key, str(i), '/unused') for key in ('0' * 64, 'f' * 64) for i in range(5)))
    removed = []
    while count := store.database.retire_name_rounds(3):
        assert 1 <= count <= 3
        assert kept() == live
        removed.append(count)
    assert sum(removed) == 10
    assert kept() == live
    assert publish_round(store, START + 2, workspaces=('b',), aliases={'b': listed}).published
    remaining = store.database.name_round_projects(store.database.name_published_round())['b'].alias_map
    assert kept() == {remaining}
    assert publish_round(store, START + 4, workspaces=()).published
    assert not kept()
