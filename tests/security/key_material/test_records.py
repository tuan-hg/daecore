"""Both custody records publish atomically or not at all.

A half-written home identity or provider record is worse than a missing one:
the reader refuses a damaged record, so a truncated publication would lock the
installation out of its own store until someone restored the file by hand.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from daecore.security.key_material._records import (
    HomeIdentityError,
    ProviderRecordError,
    RecordPublicationError,
    home_id_path,
    load_home_id,
    provider_record_path,
    read_provider_record,
    write_provider_record,
)
from tests._helpers import renames


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)
    return tmp_path


def test_nonambient_custody_is_staged_only_inside_its_explicit_home(tmp_path, monkeypatch):
    owner = tmp_path / 'relocation-target'
    observed = []
    publish = os.rename if os.name == 'nt' else os.link

    def inspect_publication(source, destination, **directories):
        if renames.lands_in(destination, owner / '.keystore', **directories):
            staged = renames.source_path(source, **directories).resolve()
            assert staged.is_relative_to(owner.resolve()), 'custody bytes left their explicit home'
            assert staged.parent != (owner / '.keystore').resolve(), 'work must not pollute the keystore inventory'
            observed.append(renames.source_bytes(source, **directories))
        return publish(source, destination, **directories)

    monkeypatch.setattr(os, 'rename' if os.name == 'nt' else 'link', inspect_publication)
    identifier = load_home_id(home=owner, create=True)
    assert observed and json.loads(observed[0])['home_id'] == identifier
    assert list((owner / '.keystore').iterdir()) == [home_id_path(owner)]


class TestHomeIdentity:
    def test_get_only_never_creates_the_file(self):
        assert load_home_id(create=False) is None
        assert not home_id_path().exists()

    def test_create_mints_a_valid_identity_and_reuses_it(self):
        first = load_home_id(create=True)
        second = load_home_id(create=True)

        assert re.fullmatch(r'[0-9a-f]{32}', first)
        assert second == first
        payload = json.loads(home_id_path().read_text(encoding='utf-8'))
        assert payload['version'] == 1
        assert payload['home_id'] == first
        assert payload['created_at'].endswith('Z')

    def test_created_payload_has_a_trailing_newline(self):
        load_home_id(create=True)

        assert home_id_path().read_bytes().endswith(b'\n')

    def test_a_malformed_identity_raises_and_leaves_the_file_byte_identical(self):
        path = home_id_path()
        path.parent.mkdir(parents=True)
        malformed = b'{"version":1,"home_id":"not-a-uuid"}\n'
        path.write_bytes(malformed)

        with pytest.raises(HomeIdentityError, match=re.escape(str(path))):
            load_home_id(create=True)

        assert path.read_bytes() == malformed

    def test_a_write_failure_leaves_no_poisoned_final(self, monkeypatch):
        """Damage must stay confined to the disposable temp file.

        An implementation that opened the final directly with
        ``O_CREAT|O_EXCL`` leaves a 0-byte final behind on this injection, and
        every later read of it raises permanently.
        """
        path = home_id_path()
        real_fdopen = os.fdopen

        def failing_fdopen(fd, mode, **kwargs):
            stream = real_fdopen(fd, mode, **kwargs)

            def failing_write(_data):
                raise OSError('simulated write failure')

            stream.write = failing_write
            return stream

        with monkeypatch.context() as ctx:
            ctx.setattr(os, 'fdopen', failing_fdopen)
            # The failure reaches callers as custody-unavailable, not as a
            # bare OSError: every designed-failure boundary catches the
            # former, and a caller that saw the latter would crash instead of
            # locking down.
            with pytest.raises(
                RecordPublicationError, match='simulated write failure',
            ):
                load_home_id(create=True)

        assert not path.exists()
        assert list(path.parent.iterdir()) == []

        recovered = load_home_id(create=True)
        assert re.fullmatch(r'[0-9a-f]{32}', recovered)

    def test_a_failed_atomic_publication_leaves_no_final(self, monkeypatch):
        path = home_id_path()
        monkeypatch.setattr(
            os, 'link',
            lambda *_names, **_directories: (_ for _ in ()).throw(OSError('hard links unsupported')),
        )
        monkeypatch.setattr(
            os, 'rename',
            lambda *_names, **_directories: (_ for _ in ()).throw(OSError('simulated publish failure')),
        )

        # The message is platform-specific -- POSIX refuses the filesystem
        # outright, Windows reports the failed rename -- so the type and the
        # absence of a final file are what this pins.
        with pytest.raises(RecordPublicationError):
            load_home_id(create=True)

        assert not path.exists()
        assert list(path.parent.iterdir()) == []

    @pytest.mark.skipif(os.name != 'nt', reason='Windows no-replace rename semantics')
    def test_the_rename_fallback_publishes_a_fully_formed_final(self, monkeypatch):
        path = home_id_path()
        real_rename = os.rename
        observed = []

        monkeypatch.setattr(
            os, 'link',
            lambda _s, _d: (_ for _ in ()).throw(OSError('unsupported')),
        )

        def observe(src, dst):
            observed.append((Path(src).read_bytes(), Path(dst).exists()))
            real_rename(src, dst)

        monkeypatch.setattr(os, 'rename', observe)

        home_id = load_home_id(create=True)

        assert observed and observed[0][1] is False
        assert json.loads(observed[0][0])['home_id'] == home_id
        assert json.loads(path.read_text(encoding='utf-8'))['home_id'] == home_id

    def test_a_concurrent_creator_wins_and_the_loser_adopts_its_id(self, monkeypatch):
        """Identity must stay immutable even when two callers race."""
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from daecore import _atomic_file

        path = home_id_path()
        barrier = threading.Barrier(8)
        publish = _atomic_file.publish_bytes
        outcomes = []
        winners = []

        def simultaneous(destination, body, **kwargs):
            if destination == path:
                barrier.wait(timeout=5)
            created = publish(destination, body, **kwargs)
            outcomes.append(created)
            if created:
                winners.append(body)
            return created

        monkeypatch.setattr(_atomic_file, 'publish_bytes', simultaneous)
        with ThreadPoolExecutor(max_workers=8) as callers:
            values = list(callers.map(lambda _: load_home_id(create=True), range(8)))
        assert len(set(values)) == 1
        assert json.loads(path.read_bytes())['home_id'] == values[0]
        assert outcomes.count(True) == 1 and outcomes.count(False) == 7
        assert path.read_bytes() == winners[0]
        assert list(path.parent.iterdir()) == [path]


class TestProviderRecord:
    def test_absent_reads_as_none(self):
        assert read_provider_record() is None

    def test_write_then_read_round_trips(self):
        home_id = load_home_id(create=True)

        assert write_provider_record('os-keychain', home_id) is True

        assert read_provider_record() == {
            'provider': 'os-keychain', 'home_id': home_id,
        }

    def test_a_second_write_never_replaces_the_first(self):
        home_id = load_home_id(create=True)
        write_provider_record('os-keychain', home_id)

        assert write_provider_record('windows-dpapi', home_id) is False

        assert read_provider_record()['provider'] == 'os-keychain'

    @pytest.mark.parametrize('body', [
        '{not json',
        '{}',
        '{"version": 2, "provider": "os-keychain", "home_id": "' + 'a' * 32 + '"}',
        '{"version": 1, "provider": "", "home_id": "' + 'a' * 32 + '"}',
        '{"version": 1, "provider": "os-keychain", "home_id": "short"}',
    ])
    def test_a_damaged_record_raises_rather_than_reading_as_absent(self, body):
        path = provider_record_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding='utf-8')

        with pytest.raises(ProviderRecordError):
            read_provider_record()

    def test_a_failed_publication_leaves_no_record(self, monkeypatch):
        home_id = load_home_id(create=True)
        monkeypatch.setattr(
            os, 'link',
            lambda *_names, **_directories: (_ for _ in ()).throw(OSError('hard links unsupported')),
        )
        monkeypatch.setattr(
            os, 'rename',
            lambda *_names, **_directories: (_ for _ in ()).throw(OSError('simulated publish failure')),
        )

        with pytest.raises(RecordPublicationError):
            write_provider_record('os-keychain', home_id)

        assert not provider_record_path().exists()
