"""The identities stored with code reference checks. A store, and the acknowledgments in it, rest on these exact values."""
from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from daecore.memory.code_references.listings import AliasListing, ordered_path_digest
from daecore.memory.code_references.results import disappearance_id
from daecore.memory.code_references.rows import NameHistory, RoundRow
from daecore.memory.code_references.targets import NameTarget, assertion_basis
from daecore.memory.records.contracts import MemoryEventType
from daecore.name_coverage import NameCoverage
from daecore.named_references import NamedReference

WRITTEN = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)
PAIRS = (('src/a.py', 'C:/repo/src/a.py'), ('src/ü.py', 'C:/repo/src/ü.py'))


def _event(event_id, event_type, hour):
    return SimpleNamespace(event_id=event_id, event_type=event_type, created_at=WRITTEN.replace(hour=hour), reason=None,
                           metadata={}, is_duplicate_arrival=False, source=None, provenance=None)


def _basis(*events):
    record = SimpleNamespace(id='mem_1', incarnation_id='inc_1', content='See `src/a.py`.', origin='declared',
                             created_at=WRITTEN, metadata={})
    return assertion_basis(record, list(events), SimpleNamespace(assertions=lambda _events: frozenset()))


def test_a_text_keeps_its_identity():
    created = _event('evt_created', MemoryEventType.CREATED, 10)
    first = _basis(created)
    released = _basis(created, _event('evt_released', MemoryEventType.HOLD_RELEASED, 11))
    assert (first.identity, first.content_digest, first.release) == (
        '34ac95bb8d4fda1c8dc4ee0c95bb81760a2ba0345168aa7f269296e18964b287',
        'd6e8125744bdce3cca0100a42d1c8b0c136cc894e557ac8838e44c4cb28c693c', None)
    assert (released.identity, released.release) == (first.identity, 'evt_released')


def test_a_written_name_keeps_its_key():
    keys = [NameTarget('mem_1', 'inc_1', 'a' * 64, 1.0, 'b' * 64, NamedReference(value, frozenset(kinds))).key
            for value, kinds in (('src/ü.py', {'path'}), ('a.toml', {'filename', 'path'}))]
    assert keys == [
        '0d1d60acd30628c1fcf6dc9430ba47e6d14db97c42706714c3de6c035ea273b9',
        '6fd74f953558af65da446d024ac86e8ac02f41b266b438182e2595619a68ad0c',
    ]


def test_a_disappearance_keeps_the_identity_an_acknowledgment_echoes():
    def row(sighting_round):
        history = NameHistory('ws', 'absent', None, 100.25, 200.5, 300.0, 299.0, 300.0, 'scan', 'boot')
        return RoundRow(history, 'concluded', sighting_round=sighting_round)

    target = ('mem_1', 'a' * 64, 'c' * 64)
    # A loss from before checks had rounds is named by the time of its last sighting.
    assert [disappearance_id(target, row(7)), disappearance_id(target, row(None))] == ['ac1b7486f488f7a7', '56214ea502fdadf4']


def test_a_file_listing_keeps_its_identity_and_the_name_of_its_copy():
    listing = AliasListing.capture(PAIRS, reread=None)
    assert listing.identity == ordered_path_digest(PAIRS)
    assert listing.identity == 'ca08cf729e0a1438baf9d862dee12763195ef4b24ab76a49ca27f7d3e97df36c'
    assert listing.stored_as('ws', 7) == 'da3bb29b27ab4cae556d34b2b178b2d1ab7c0e63e04b96febbf288402ddb9698'
    assert ordered_path_digest(['C:/repo/src/a.py']) == '87c6a9aab180e01808f7db137696f21ee50c011cc0ef980bb3c60643a0090531'


def test_what_a_check_could_see_keeps_its_identity_also_from_before_2026_12_22():
    # Until then the second value named the rules for reading words in code.
    scopes = [NameCoverage('root', recipe, True, (), (('', ()),), (('out', 'outside'),), (('a', 'a', 'file'),))
              for recipe in ('', '6d4210a2')]
    assert [scope.digest for scope in scopes] == [
        'e072f60351291d06a53869dde8a7a202db7ba90bc27df21ffd6b1c986d315d14',
        'efdd01d1184495beb34cb5908654a0c444f5ebea442ae0d47f6db4fdb2a56530',
    ]
    assert [NameCoverage.decode(scope.encode(), scope.digest) for scope in scopes] == scopes
