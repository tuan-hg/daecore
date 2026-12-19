"""Managed-runtime update currency contracts."""
from pathlib import Path
from unittest import mock

from daecore.cli.commands.update import currency as update_currency
from daecore.daemon.update import state as update_state


class CodeCurrencyTests:
    def _marker(self, current_rt, **over):
        values = {
            'source_kind': 'local',
            'installed_version': '1.2.3',
            'runtime_target': str(current_rt),
            'source_path': 'C:/source',
            'source_hash': 'HASH',
        }
        values.update(over)
        return update_state.UpdateState(**values)

    def test_published_spec_never_current(self):
        assert not update_currency.code_current(None, Path('C:/rt/daecore-1'))

    def test_matching_managed_published_runtime_is_current(self):
        rt = Path('C:/rt/daecore-1.2.3')
        with mock.patch.object(update_currency, 'installed_version', return_value='1.2.3'):
            assert update_currency.published_code_current('1.2.3', rt)

    def test_published_currency_requires_a_managed_runtime(self):
        with mock.patch.object(update_currency, 'installed_version') as installed:
            assert not update_currency.published_code_current('1.2.3', None)
        installed.assert_not_called()

    def test_published_currency_rejects_version_mismatch(self):
        with mock.patch.object(update_currency, 'installed_version', return_value='1.2.2'):
            assert not update_currency.published_code_current('1.2.3', Path('C:/rt/daecore-1.2.3'))

    def test_published_currency_accepts_a_flavored_runtime_directory(self):
        with mock.patch.object(update_currency, 'installed_version', return_value='1.2.3'):
            assert update_currency.published_code_current('1.2.3', Path('C:/rt/daecore-1.2.3+cuda'))

    def test_hash_mismatch_not_current(self):
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(
            update_state, 'read_update_state',
            return_value=self._marker(rt, source_hash='OTHER'),
        ):
            assert not update_currency.code_current('HASH', rt)

    def test_marker_from_other_runtime_not_current(self):
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(
            update_state, 'read_update_state',
            return_value=self._marker(Path('C:/some/other/runtime')),
        ):
            assert not update_currency.code_current('HASH', rt)

    def test_matching_marker_is_current(self):
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(update_state, 'read_update_state', return_value=self._marker(rt)):
            assert update_currency.code_current('HASH', rt)

    def test_currency_is_code_only_and_never_probes_templates(self):
        # Stale templates / pending reconciles are not code staleness — each
        # converges through its own verb in cmd_update. Folding them into
        # currency made every run reinstall identical code without fixing what
        # was actually stale (the perpetual-reinstall loop).
        rt = Path('C:/rt/daecore-1')
        with mock.patch.object(update_state, 'read_update_state', return_value=self._marker(rt)), \
             mock.patch.object(update_currency, 'templates_current') as probe:
            assert update_currency.code_current('HASH', rt)
        probe.assert_not_called()
