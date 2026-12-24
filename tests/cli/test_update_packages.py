"""Whether the runtime that serves now already holds the packages an update installs."""
from pathlib import Path
from unittest import mock

import pytest

from daecore import package_build
from daecore.cli.commands.update import installed_runtime
from daecore.cli.commands.update.packages import planned_packages
from daecore.cli.commands.update.plan import UpdatePlan
from daecore.daemon.update import state as update_state

_RUNTIME = Path('C:/rt/daecore-1.2.3')


def _plan(**fields):
    return UpdatePlan(**{'venv_root': Path('C:/rt/built'), 'source': None, 'current_version': '1.2.2',
                         'version': '1.2.3', 'runtime_name': '1.2.3', **fields})


class PublishedReleaseTests:
    @pytest.mark.parametrize('active, installs', [('1.2.2', '1.2.3'), (None, '1.2.3'), ('1.3.0', '1.3.0')])
    def test_an_installation_newer_than_the_index_keeps_its_own_version(self, active, installs):
        packages = planned_packages(_plan(), active)
        assert (packages.version, packages.requirement) == (installs, installs)
        assert packages.offer == ('the package index offers only v1.2.3' if active == '1.3.0' else None)

    @pytest.mark.parametrize('runtime', [_RUNTIME, _RUNTIME.with_name('daecore-1.2.3+cuda')])
    def test_a_runtime_that_reports_the_version_holds_it_whatever_its_folder_is_called(self, runtime):
        packages = planned_packages(_plan(), '1.2.2')
        with mock.patch.object(installed_runtime, 'installed_version', return_value='1.2.3'):
            assert packages.installed_in(runtime)

    def test_another_version_is_not_installed(self):
        packages = planned_packages(_plan(), '1.2.2')
        with mock.patch.object(installed_runtime, 'installed_version', return_value='1.2.2'):
            assert not packages.installed_in(_RUNTIME)

    def test_without_a_managed_runtime_nothing_is_installed(self):
        packages = planned_packages(_plan(), '1.2.2')
        with mock.patch.object(installed_runtime, 'installed_version') as asked:
            assert not packages.installed_in(None)
        asked.assert_not_called()

    @pytest.mark.parametrize('recorded, kept', [
        ({}, True), ({'installed_version': '1.2.2'}, False), ({'runtime_target': 'C:/rt/another'}, False), (None, False),
    ], ids=['this-install', 'another-version', 'another-runtime', 'no-record'])
    def test_a_repair_in_place_keeps_the_record_of_what_it_repairs(self, recorded, kept):
        prior = None if recorded is None else update_state.UpdateState(**{
            'source_kind': 'local', 'installed_version': '1.2.3', 'runtime_target': str(_RUNTIME),
            'source_path': 'C:/source', 'source_hash': 'HASH', **recorded})
        packages = planned_packages(_plan(), '1.2.2')
        with mock.patch.object(update_state, 'read_update_state', return_value=prior):
            assert (packages.receipt(_RUNTIME, replaces=_RUNTIME).source_hash == 'HASH') is kept
            # Another folder holds a new installation, so it starts a record of its own.
            assert packages.receipt(_RUNTIME.with_name('daecore-2'), replaces=_RUNTIME).source_kind == 'published'


class LocalTreeTests:
    @pytest.fixture
    def tree(self, monkeypatch):
        monkeypatch.setattr(package_build, 'source_tree_hash', lambda _path: 'HASH')
        return planned_packages(_plan(source='C:/source'), '1.2.2')

    def _installed(self, tree, runtime=_RUNTIME, **record):
        values = {
            'source_kind': 'local',
            'installed_version': '1.2.3',
            'runtime_target': str(_RUNTIME),
            'source_path': 'C:/source',
            'source_hash': 'HASH',
            **record,
        }
        with mock.patch.object(update_state, 'read_update_state', return_value=update_state.UpdateState(**values)):
            return tree.installed_in(runtime)

    def test_the_record_names_these_bytes_and_this_runtime(self, tree):
        assert self._installed(tree)

    def test_other_bytes_are_not_installed(self, tree):
        assert not self._installed(tree, source_hash='OTHER')

    def test_a_record_of_another_runtime_does_not_count(self, tree):
        assert not self._installed(tree, runtime_target=str(Path('C:/some/other/runtime')))

    def test_a_published_release_of_the_same_version_does_not_count(self, tree):
        assert not self._installed(tree, source_kind='published', source_path=None, source_hash=None)

    @pytest.mark.parametrize('record', [None, update_state.UpdateStateError('the record is damaged')])
    def test_a_missing_or_unreadable_record_installs_the_tree_again(self, tree, record):
        answer = {'side_effect': record} if isinstance(record, Exception) else {'return_value': record}
        with mock.patch.object(update_state, 'read_update_state', **answer):
            assert not tree.installed_in(_RUNTIME)

    def test_the_question_is_about_packages_only_and_never_about_agent_files(self, tree):
        # Stale agent files or stored data converge through their own steps. Counting them as missing
        # packages made every run reinstall identical code without fixing what was stale.
        with mock.patch.object(installed_runtime, 'connections_current') as asked:
            assert self._installed(tree)
        asked.assert_not_called()
