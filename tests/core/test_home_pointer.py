"""The record of where Daecore's home is: written by setup and relocation, reported by status and Doctor."""
from __future__ import annotations

from pathlib import Path

import pytest

from daecore import home_pointer
from daecore.relay_support import home_location


def test_recording_a_folder_makes_every_later_resolution_find_it(tmp_path):
    home_pointer.record_home(tmp_path / 'chosen')
    assert home_location.daecore_home() == tmp_path / 'chosen'

    home_pointer.record_home(tmp_path / 'moved', journal='0' * 32)
    assert home_location.daecore_home() == tmp_path / 'moved'


def test_the_default_location_needs_no_record(tmp_path):
    home_pointer.record_home(tmp_path / 'chosen')

    home_pointer.record_home(Path.home() / '.daecore')

    assert not home_location.home_pointer_path().exists()
    assert home_location.daecore_home() == Path.home() / '.daecore'
    home_pointer.record_home(Path.home() / '.daecore')  # nothing to remove is not an error


def test_a_relative_folder_is_never_recorded():
    with pytest.raises(ValueError):
        home_pointer.record_home(Path('relative/home'))
    assert not home_location.home_pointer_path().exists()


def test_a_set_variable_is_recorded_and_an_unset_one_changes_nothing(tmp_path, monkeypatch):
    assert home_pointer.record_override() is None
    assert not home_location.home_pointer_path().exists()

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'chosen'))
    assert home_pointer.record_override() == (tmp_path / 'chosen').resolve()

    monkeypatch.delenv('DAECORE_HOME')
    assert home_location.daecore_home() == (tmp_path / 'chosen').resolve()


def test_a_variable_without_a_record_contradicts_nothing(tmp_path, monkeypatch):
    """Tests, development and a one-off setup set the variable on purpose."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'scratch'))
    location = home_pointer.inspect_location()
    assert location.damaged is None and location.disagreeing == ()
    assert location.recorded == Path.home() / '.daecore'


def test_a_variable_naming_another_folder_than_the_record_is_reported_with_both(tmp_path, monkeypatch):
    home_pointer.record_home(tmp_path / 'recorded')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'recorded'))
    assert home_pointer.inspect_location().disagreeing == ()

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'other'))
    location = home_pointer.inspect_location()

    assert location.disagreeing == (('process', tmp_path / 'other'),)
    [detail] = location.details()
    assert str(tmp_path / 'other') in detail and str(tmp_path / 'recorded') in detail


def test_a_saved_variable_is_reported_even_against_the_default(tmp_path, monkeypatch):
    """A saved value outranks the record in every program, so it is never just a temporary override."""
    monkeypatch.setattr(home_pointer, 'saved_variable', lambda _name: str(tmp_path / 'saved'))
    assert home_pointer.inspect_location().disagreeing == (('saved', tmp_path / 'saved'),)

    home_pointer.record_home(tmp_path / 'saved')
    assert home_pointer.inspect_location().disagreeing == ()


def test_a_damaged_record_is_reported_and_left_alone(tmp_path, monkeypatch):
    pointer = home_location.home_pointer_path()
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(b'damaged')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))

    location = home_pointer.inspect_location()

    assert location.recorded is None and str(pointer) in location.damaged
    assert pointer.read_bytes() == b'damaged'


@pytest.mark.parametrize('damage', [b'', b'damaged', b'x' * 70000], ids=['empty', 'not a record', 'oversized'])
def test_recording_a_set_variable_replaces_a_damaged_record(tmp_path, monkeypatch, damage):
    """The repair a damaged record names: the variable bypasses the record, and setup writes it again."""
    pointer = home_location.home_pointer_path()
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(damage)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))

    assert home_pointer.record_override() == (tmp_path / 'home').resolve()

    monkeypatch.delenv('DAECORE_HOME')
    assert home_location.daecore_home() == (tmp_path / 'home').resolve()


def test_a_folder_where_the_record_belongs_is_never_removed(tmp_path, monkeypatch):
    pointer = home_location.home_pointer_path()
    pointer.mkdir(parents=True)
    (pointer / 'someone-elses-file').write_bytes(b'keep')
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))

    with pytest.raises(OSError, match='home.json'):
        home_pointer.record_override()

    assert (pointer / 'someone-elses-file').read_bytes() == b'keep'


def test_a_purged_home_is_forgotten_and_another_installations_record_is_kept(tmp_path):
    home_pointer.record_home(tmp_path / 'home')

    assert home_pointer.forget_home(tmp_path / 'scratch') is False
    assert home_location.read_home_pointer() == tmp_path / 'home'

    assert home_pointer.forget_home(tmp_path / 'home') is True
    assert home_location.read_home_pointer() is None
    assert home_pointer.forget_home(tmp_path / 'home') is False


def test_a_move_is_known_to_have_committed_only_by_the_record_it_wrote(tmp_path):
    """Recovery finishes a move forward exactly when the record names its target under its journal id."""
    journal = '2' * 32
    assert home_pointer.moved_by(journal) is None

    home_pointer.record_home(tmp_path / 'target', journal=journal)
    assert home_pointer.moved_by(journal) == tmp_path / 'target'
    assert home_pointer.moved_by('3' * 32) is None

    # Setup recording the same folder later is another writer: the move no longer owns the record.
    home_pointer.record_home(tmp_path / 'target')
    assert home_pointer.moved_by(journal) is None


def test_a_move_to_the_default_folder_still_writes_the_record_that_commits_it():
    """The default folder is found without a record, but only a record can say which move put Daecore there."""
    journal, default = '4' * 32, Path.home() / '.daecore'
    try:
        home_pointer.record_home(default, journal=journal)
        assert home_pointer.moved_by(journal) == default
        assert home_location.daecore_home() == default
    finally:
        home_pointer.record_home(default)
    assert not home_location.home_pointer_path().exists()


def test_a_damaged_record_never_reads_as_a_committed_move(tmp_path):
    pointer = home_location.home_pointer_path()
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(b'damaged')

    with pytest.raises(ValueError):
        home_pointer.moved_by('2' * 32)
