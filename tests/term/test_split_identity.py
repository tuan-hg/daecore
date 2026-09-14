"""Object-identity contracts of the term facade over its submodules.

The facade re-exports the live-region singletons and hosts the rebound
log-bridge binding. These tests pin the wiring a module split could silently
break: a facade holding stale singleton copies, a bridge rebound outside the
package dict, and a cross-module result line that bypasses a patched
``term.step``.
"""
import io
import logging
import unittest
from unittest import mock

from daecore import term
from daecore.term import live_region, progress


class RegistryIdentityTests(unittest.TestCase):
    def test_facade_registries_are_the_owning_module_objects(self):
        self.assertIs(term._LIVE_STREAMS, live_region._LIVE_STREAMS)
        self.assertIs(term._LIVE_RENDERERS, live_region._LIVE_RENDERERS)
        self.assertIs(
            term._ACTIVE_LIFECYCLE_RAILS, live_region._ACTIVE_LIFECYCLE_RAILS
        )


class LogBridgeRebindTests(unittest.TestCase):
    """The bridge binding must live in the package dict, not a module global.

    A rebind through a submodule-local global would leave ``term._LOG_BRIDGE``
    permanently stale — attach would appear to do nothing and detach would
    appear to leak the handler.
    """

    def setUp(self):
        live_region._detach_log_bridge()
        self._root = logging.getLogger()
        self._had = list(self._root.handlers)
        # Attach no-ops when an application logging stack exists; run bare.
        for handler in self._had:
            self._root.removeHandler(handler)
        self.addCleanup(self._restore)

    def _restore(self):
        live_region._detach_log_bridge()
        for handler in self._had:
            self._root.addHandler(handler)

    def test_attach_and_detach_rebind_through_the_package(self):
        self.assertIsNone(term._LOG_BRIDGE)
        live_region._attach_log_bridge()
        self.assertIsNotNone(term._LOG_BRIDGE)
        self.assertIn(term._LOG_BRIDGE, self._root.handlers)
        live_region._detach_log_bridge()
        self.assertIsNone(term._LOG_BRIDGE)
        self.assertFalse(
            [h for h in self._root.handlers if isinstance(h, term._LiveLogBridge)]
        )


class StepSeamTests(unittest.TestCase):
    def test_task_result_line_routes_through_patched_package_step(self):
        out = io.StringIO()  # not a TTY: plain announce tier, no spinner
        calls = []
        with mock.patch.object(
            term, 'step', side_effect=lambda *a, **k: calls.append((a, k))
        ):
            with progress.task('probe work', stream=out):
                pass
        self.assertEqual(len(calls), 1)
        args, _kwargs = calls[0]
        self.assertEqual(args[0], 'ok')
        self.assertEqual(args[1], 'probe work')


if __name__ == '__main__':
    unittest.main()
