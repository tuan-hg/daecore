"""The launcher waiting outside the home renames it when the runtime hands the move over."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

import _daecore_entry as entry
from daecore import home_pointer
from daecore.daemon.relocation import coordinator
from daecore.relay_support import environment, home_location, identity
from tests._helpers.runtime_targets import make_runtime_target

pytestmark = pytest.mark.skipif(sys.platform != 'win32', reason='only the Windows launcher waits for the runtime')


def _handed_over(tmp_path, monkeypatch):
    """A home whose runtime prepared a same-drive move and handed it to the launcher."""
    source = tmp_path / 'source-home'
    runtime = make_runtime_target(source, 'daecore-1.0.0')
    with (runtime / 'pyvenv.cfg').open('a') as settings:
        settings.write('relocatable = true\n')
    (runtime.parent / 'current').write_text(str(runtime))
    home_pointer.record_home(source)
    target = tmp_path / 'moved' / 'daecore'
    monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: False)
    with monkeypatch.context() as inside:
        inside.setattr(sys, 'prefix', str(runtime))
        inside.setattr(environment, 'handoff_value',
                       lambda name, *, consume=False: '1' if name == environment.LAUNCHER_RENAMES else None)
        with pytest.raises(coordinator.HandedToLauncher) as handed:
            coordinator.relocate_home(coordinator.plan_relocate_home(source, target))
    return source, target, handed.value.journal_id


def test_the_launcher_renames_the_home_and_starts_the_runtime_again_to_report(tmp_path, monkeypatch):
    source, target, journal = _handed_over(tmp_path, monkeypatch)
    runs = []

    def run(argv, **options):
        runs.append((argv, options.get('env', {})))
        return SimpleNamespace(returncode=entry.RENAME_HOME_EXIT if len(runs) == 1 else 0)

    monkeypatch.setattr(entry, 'runtime_run', run)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'relocate', str(target), '--yes'])

    with pytest.raises(SystemExit) as finished:
        entry.main()

    assert finished.value.code == 0
    assert not source.exists() and target.is_dir()
    assert home_pointer.moved_by(journal) == target
    # The second run starts from the runtime at the new name, although its selector still names the old one.
    (first, _), (second, environment_after) = runs
    assert first[0].startswith(str(source)) and second[0].startswith(str(target))
    assert second[-3:] == ['relocate', str(target), '--yes']
    assert json.loads(environment_after['DAECORE_RENAME_OUTCOME']) == {'journal': journal, 'renamed': True,
                                                                        'reason': None}
    assert 'started' in json.loads(environment_after['DAECORE_SCREEN'])


def test_a_rename_the_launcher_refuses_starts_the_runtime_again_at_the_old_home(tmp_path, monkeypatch):
    source, target, journal = _handed_over(tmp_path, monkeypatch)
    target.mkdir()  # Something took the new name while Daecore was stopping.
    runs = []

    def run(argv, **options):
        runs.append((argv, options.get('env', {})))
        return SimpleNamespace(returncode=entry.RENAME_HOME_EXIT if len(runs) == 1 else 0)

    monkeypatch.setattr(entry, 'runtime_run', run)
    monkeypatch.setattr(sys, 'argv', ['daecore', 'relocate', str(target), '--yes'])

    with pytest.raises(SystemExit):
        entry.main()

    assert source.is_dir() and home_location.read_home_pointer() == source
    outcome = json.loads(runs[1][1]['DAECORE_RENAME_OUTCOME'])
    assert (outcome['journal'], outcome['renamed']) == (journal, False) and 'already exists' in outcome['reason']
    assert runs[1][0][0].startswith(str(source))
