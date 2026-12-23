"""A name check changes only the files that differ in a project's stored listing."""
from __future__ import annotations

import random
from contextlib import closing
from datetime import UTC, datetime
from itertools import batched

import pytest

from daecore.memory.code_references import limits
from daecore.memory.code_references.listings import AliasListing, ListingChange
from daecore.storage.database import DB_ERRORS
from tests._helpers.name_rounds import publish_round

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
START = datetime(2026, 12, 1, tzinfo=UTC).timestamp()


def _files(*names):
    return tuple((name, f'/workspace/{name}') for name in names)


TREE = _files(*(f'src/{index:03}.py' for index in range(100)))


def _publish(store, at, listed, **options):
    return publish_round(store, START + at, aliases={'workspace': listed}, **options)


def _listing(store):
    """The name and the files of the listing the published check left."""
    project = store.database.name_round_projects(store.database.name_published_round())['workspace']
    return project.alias_map, _rows(store, project.alias_map)


def _rows(store, alias_map):
    return tuple(tuple(pair) for pair in store.database.name_alias_pairs(alias_map))


@pytest.fixture
def written(store):
    """Each row of a stored listing that was inserted, changed or deleted, in order."""
    conn = store.database._connection()
    conn.execute('CREATE TEMP TABLE listing_writes (action TEXT, alias_map TEXT, logical TEXT)')
    for action, row in (('INSERT', 'NEW'), ('UPDATE', 'NEW'), ('DELETE', 'OLD')):
        conn.execute(f"CREATE TEMP TRIGGER listing_{action} AFTER {action} ON main.name_alias_maps BEGIN "
                     f"INSERT INTO listing_writes VALUES('{action}',{row}.alias_map,{row}.logical); END")

    def taken():
        rows = [tuple(row) for row in conn.execute('SELECT action,alias_map,logical FROM listing_writes')]
        with conn:
            conn.execute('DELETE FROM listing_writes')
        return rows

    return taken


def _named_by_content(store):
    """Leave the published listing as an earlier version wrote it, named by the files it holds."""
    alias_map, _files = _listing(store)
    identity = store.database.name_listing_identity(alias_map)
    conn = store.database._connection()
    with conn:
        conn.execute('UPDATE name_alias_maps SET alias_map=? WHERE alias_map=?', (identity, alias_map))
        conn.execute('UPDATE name_round_projects SET alias_map=? WHERE alias_map=?', (identity, alias_map))
    return identity


def test_a_changed_project_rewrites_only_the_files_that_differ(store, written):
    assert _publish(store, 0, TREE).published
    alias_map, files = _listing(store)
    assert files == TREE and len(written()) == len(TREE)

    moved = ('src/050.py', '/elsewhere/050.py')
    changed = tuple(sorted((*TREE[1:50], moved, *TREE[51:], *_files('a.py', 'z.py'))))
    assert _publish(store, 10, changed).published
    assert _listing(store) == (alias_map, changed)
    assert sorted(written()) == [('DELETE', alias_map, 'src/000.py'), ('INSERT', alias_map, 'a.py'),
                                 ('INSERT', alias_map, 'z.py'), ('UPDATE', alias_map, 'src/050.py')]


def test_an_unchanged_project_writes_no_file(store, written):
    assert _publish(store, 0, TREE).published
    before = _listing(store)
    written()
    assert _publish(store, 10, TREE).published
    assert _listing(store) == before and written() == []


@pytest.mark.parametrize('differing, in_place', [(5, True), (6, False)])
def test_a_large_change_writes_a_new_listing_outside_the_publishing_transaction(store, monkeypatch, differing,
                                                                                in_place):
    monkeypatch.setattr(limits, 'LISTING_CHANGE_FILES', 5)
    assert _publish(store, 0, TREE).published
    alias_map, _rows_before = _listing(store)
    # Files that went count against the limit as much as files that came.
    changed = (*TREE[differing - 2:], *_files('y.py', 'z.py'))
    assert _publish(store, 10, changed).published
    name, files = _listing(store)
    assert files == changed and (name == alias_map) is in_place
    if not in_place:
        assert not _rows(store, alias_map)


def test_a_listing_that_returns_to_its_first_files_is_written_anew(store, monkeypatch):
    """The stored copy still carries the name its first files gave it, so a new copy of them needs another."""
    monkeypatch.setattr(limits, 'LISTING_CHANGE_FILES', 5)
    for at, listed in enumerate((TREE, TREE[5:], TREE[10:])):
        assert _publish(store, at * 10, listed).published
    alias_map, _rows_before = _listing(store)
    assert _publish(store, 30, TREE).published
    name, files = _listing(store)
    assert files == TREE and name != alias_map


def test_a_project_whose_files_all_went_is_left_with_an_empty_listing(store):
    assert _publish(store, 0, TREE).published
    alias_map, _rows_before = _listing(store)
    assert _publish(store, 10, ()).published
    assert _listing(store) == (alias_map, ())
    assert _publish(store, 20, TREE).published
    assert _listing(store) == (alias_map, TREE)


def test_a_capture_that_tracks_nothing_reads_and_stores_no_file(store):
    """With no name to look for, a check captures no file, whatever its scan would list if it were read again."""
    def never(_size):
        raise AssertionError('the scan was read again')
        yield

    listing = AliasListing.capture((), never)
    assert list(listing.verified_pages()) == []
    assert ListingChange.between('map', iter(TREE[:3]), listing, limit=3) == ListingChange(
        'map', tuple(logical for logical, _physical in TREE[:3]), ())


def test_a_listing_an_earlier_version_wrote_is_replaced_rather_than_changed(store, written):
    """An earlier version takes a listing named by its content for a whole one, so its files never change."""
    assert _publish(store, 0, TREE).published
    identity = _named_by_content(store)
    written()
    assert _publish(store, 10, TREE).published
    assert _listing(store) == (identity, TREE) and written() == []

    retire = store._retire_name_rounds
    store._retire_name_rounds = lambda _cancelled: None
    try:
        assert _publish(store, 20, TREE[1:]).published
    finally:
        store._retire_name_rounds = retire
    name, files = _listing(store)
    assert name != identity and files == TREE[1:]
    assert store.database.name_listing_identity(identity) == identity


@pytest.mark.parametrize('refusal', ['out of date', 'an erasure', 'a failed write'])
def test_a_round_that_does_not_publish_leaves_the_listing_as_it_was(store, monkeypatch, refusal):
    assert _publish(store, 0, TREE).published
    round_id, before = store.database.name_published_round(), _listing(store)
    changed = (*TREE[1:], *_files('z.py'))
    if refusal == 'out of date':
        assert not _publish(store, 10, changed, still_valid=lambda: False).published
    elif refusal == 'an erasure':
        publish = store.database.publish_name_round
        with monkeypatch.context() as patched:
            patched.setattr(store.database, 'publish_name_round',
                            lambda number, predecessor, removals, **options: publish(
                                number, predecessor, removals + 1, **options))
            assert not _publish(store, 10, changed).published
    else:
        conn = store.database._connection()
        conn.execute("CREATE TEMP TRIGGER refuse BEFORE UPDATE ON main.name_rounds WHEN NEW.state='published' "
                     "BEGIN SELECT RAISE(ABORT, 'refused'); END")
        with pytest.raises(DB_ERRORS, match='refused'):
            _publish(store, 10, changed)
        conn.execute('DROP TRIGGER refuse')
    assert store.database.name_published_round() == round_id and _listing(store) == before
    assert _publish(store, 20, changed).published
    assert _listing(store) == (before[0], changed)


def test_a_reader_keeps_the_files_of_the_round_it_opened(store):
    assert _publish(store, 0, TREE).published
    round_id, (alias_map, _files_before) = store.database.name_published_round(), _listing(store)
    with store._observation_snapshot() as reader:
        assert reader.name_published_round() == round_id
        assert _publish(store, 10, TREE[1:]).published
        assert reader.name_published_round() == round_id
        with closing(reader.name_alias_pairs(alias_map)) as pairs:
            assert tuple(map(tuple, pairs)) == TREE
    assert _listing(store) == (alias_map, TREE[1:])


@pytest.mark.parametrize('damage', [
    "DELETE FROM name_alias_maps WHERE logical='src/010.py'",
    "UPDATE name_alias_maps SET physical='/wrong' WHERE logical='src/010.py'",
    "INSERT INTO name_alias_maps SELECT alias_map,'src/extra.py','/wrong' FROM name_alias_maps LIMIT 1"])
def test_a_damaged_listing_is_repaired_by_the_next_check(store, damage):
    assert _publish(store, 0, TREE).published
    alias_map, _files_before = _listing(store)
    conn = store.database._connection()
    with conn:
        conn.execute(damage)
    assert _listing(store)[1] != TREE
    assert _publish(store, 10, TREE).published
    assert _listing(store) == (alias_map, TREE)


@pytest.mark.parametrize('changed', [TREE, TREE[1:]])
def test_a_listing_damaged_while_the_round_runs_refuses_it(store, monkeypatch, changed):
    assert _publish(store, 0, TREE).published
    round_id = store.database.name_published_round()
    projects = store.database.write_name_projects

    def damaged_after_comparing(*args):
        with store.database._connection() as conn:
            conn.execute("UPDATE name_alias_maps SET physical='/wrong' WHERE logical='src/010.py'")
        return projects(*args)

    with monkeypatch.context() as patched:
        patched.setattr(store.database, 'write_name_projects', damaged_after_comparing)
        report = _publish(store, 10, changed)
    assert not report.published and report.missing == 1
    assert store.database.name_published_round() == round_id
    assert _publish(store, 20, changed).published
    assert _listing(store)[1] == changed


def test_a_change_always_yields_the_captured_listing():
    chance = random.Random(20261216)
    for _ in range(500):
        stored, wanted = ({f'{number}é.py': f'/{chance.randrange(2)}' for number in chance.sample(range(40), size)}
                          for size in (chance.randrange(13), chance.randrange(13)))
        before, after = (tuple(sorted(files.items())) for files in (stored, wanted))
        listing = AliasListing.capture(after, lambda size, after=after: (page for page in batched(after, size)))
        differing = (len(stored.keys() - wanted.keys())
                     + sum(stored.get(logical) != physical for logical, physical in wanted.items()))
        change = ListingChange.between('map', iter(before), listing, limit=differing)
        assert tuple(change.applied(iter(before))) == after
        assert len(change.gone) + len(change.written) == differing
        if differing:
            assert ListingChange.between('map', iter(before), listing, limit=differing - 1) is None
