"""Tests for daecore._branding — BCS-005 (A1.12).

Verifies every exported string constant is a non-empty str and that the
PackageNotFoundError / KeyError fallback path resolves to "daecore".
"""
import importlib
import types
import unittest
from importlib.metadata import PackageNotFoundError
from unittest.mock import patch


class BrandingTests(unittest.TestCase):
    """Pin all exported constants in _branding and the fallback path."""

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _fresh_branding(self, dist_name: str | None = None) -> types.ModuleType:
        """Re-import _branding with importlib.metadata.distribution stubbed.

        If *dist_name* is None the stub raises PackageNotFoundError so the
        fallback path is exercised.  Otherwise it returns a tiny fake
        Distribution whose metadata["Name"] is *dist_name*.
        """

        class _FakeMeta(dict):
            pass

        class _FakeDist:
            def __init__(self, name: str) -> None:
                self.metadata = _FakeMeta({"Name": name})

        if dist_name is None:
            side_effect = PackageNotFoundError("daecore")
        else:
            side_effect = None

        def _fake_distribution(pkg: str) -> _FakeDist:
            if dist_name is None:
                raise PackageNotFoundError(pkg)
            return _FakeDist(dist_name)

        with patch("importlib.metadata.distribution", side_effect=_fake_distribution):
            import sys
            # Remove cached module so re-import re-executes module-level code.
            sys.modules.pop("daecore._branding", None)
            mod = importlib.import_module("daecore._branding")
            sys.modules.pop("daecore._branding", None)  # leave cache clean

        return mod

    # ------------------------------------------------------------------
    # Normal import (whatever the installed package metadata says)
    # ------------------------------------------------------------------

    def test_package_name_is_nonempty_str(self) -> None:
        from daecore._branding import PACKAGE_NAME
        self.assertIsInstance(PACKAGE_NAME, str)
        self.assertTrue(len(PACKAGE_NAME) > 0, "PACKAGE_NAME must not be empty")

    def test_display_name_is_nonempty_str(self) -> None:
        from daecore._branding import DISPLAY_NAME
        self.assertIsInstance(DISPLAY_NAME, str)
        self.assertTrue(len(DISPLAY_NAME) > 0, "DISPLAY_NAME must not be empty")

    def test_env_prefix_is_nonempty_str(self) -> None:
        from daecore._branding import ENV_PREFIX
        self.assertIsInstance(ENV_PREFIX, str)
        self.assertTrue(len(ENV_PREFIX) > 0, "ENV_PREFIX must not be empty")

    def test_hook_prefix_is_nonempty_str(self) -> None:
        from daecore._branding import HOOK_PREFIX
        self.assertIsInstance(HOOK_PREFIX, str)
        self.assertTrue(len(HOOK_PREFIX) > 0, "HOOK_PREFIX must not be empty")

    def test_runtime_dir_name_is_nonempty_str(self) -> None:
        from daecore._branding import RUNTIME_DIR_NAME
        self.assertIsInstance(RUNTIME_DIR_NAME, str)
        self.assertTrue(len(RUNTIME_DIR_NAME) > 0, "RUNTIME_DIR_NAME must not be empty")

    def test_sentinel_field_is_nonempty_str(self) -> None:
        from daecore._branding import SENTINEL_FIELD
        self.assertIsInstance(SENTINEL_FIELD, str)
        self.assertTrue(len(SENTINEL_FIELD) > 0, "SENTINEL_FIELD must not be empty")

    def test_sentinel_value_is_nonempty_str(self) -> None:
        from daecore._branding import SENTINEL_VALUE
        self.assertIsInstance(SENTINEL_VALUE, str)
        self.assertTrue(len(SENTINEL_VALUE) > 0, "SENTINEL_VALUE must not be empty")

    def test_mcp_server_name_is_nonempty_str(self) -> None:
        from daecore._branding import MCP_SERVER_NAME
        self.assertIsInstance(MCP_SERVER_NAME, str)
        self.assertTrue(len(MCP_SERVER_NAME) > 0, "MCP_SERVER_NAME must not be empty")

    def test_all_exports_present(self) -> None:
        """__all__ lists exactly the documented constants."""
        from daecore import _branding
        expected = {
            "PACKAGE_NAME",
            "DISPLAY_NAME",
            "ENV_PREFIX",
            "HOOK_PREFIX",
            "RUNTIME_DIR_NAME",
            "SENTINEL_FIELD",
            "SENTINEL_VALUE",
            "MCP_SERVER_NAME",
        }
        self.assertEqual(set(_branding.__all__), expected)

    # ------------------------------------------------------------------
    # Relationships between constants (derived values)
    # ------------------------------------------------------------------

    def test_env_prefix_ends_with_underscore(self) -> None:
        from daecore._branding import ENV_PREFIX
        self.assertTrue(
            ENV_PREFIX.endswith("_"),
            f"ENV_PREFIX should end with '_', got {ENV_PREFIX!r}",
        )

    def test_runtime_dir_name_starts_with_dot(self) -> None:
        from daecore._branding import RUNTIME_DIR_NAME
        self.assertTrue(
            RUNTIME_DIR_NAME.startswith("."),
            f"RUNTIME_DIR_NAME should start with '.', got {RUNTIME_DIR_NAME!r}",
        )

    def test_display_name_is_capitalised_package_name(self) -> None:
        from daecore._branding import DISPLAY_NAME, PACKAGE_NAME
        self.assertEqual(DISPLAY_NAME, PACKAGE_NAME.capitalize())

    def test_env_prefix_is_upper_package_name_plus_underscore(self) -> None:
        from daecore._branding import ENV_PREFIX, PACKAGE_NAME
        self.assertEqual(ENV_PREFIX, PACKAGE_NAME.upper() + "_")

    # ------------------------------------------------------------------
    # Fallback path — PackageNotFoundError triggers _PKG = "daecore"
    # ------------------------------------------------------------------

    def test_fallback_package_name_is_daecore(self) -> None:
        """When distribution() raises PackageNotFoundError, _PKG = 'daecore'."""
        mod = self._fresh_branding(dist_name=None)
        self.assertEqual(mod.PACKAGE_NAME, "daecore")

    def test_fallback_display_name_is_daecore_capitalised(self) -> None:
        mod = self._fresh_branding(dist_name=None)
        self.assertEqual(mod.DISPLAY_NAME, "Daecore")

    def test_fallback_env_prefix(self) -> None:
        mod = self._fresh_branding(dist_name=None)
        self.assertEqual(mod.ENV_PREFIX, "DAECORE_")

    def test_fallback_hook_prefix(self) -> None:
        mod = self._fresh_branding(dist_name=None)
        self.assertEqual(mod.HOOK_PREFIX, "daecore")

    def test_fallback_runtime_dir_name(self) -> None:
        mod = self._fresh_branding(dist_name=None)
        self.assertEqual(mod.RUNTIME_DIR_NAME, ".daecore")

    def test_fallback_sentinel_field(self) -> None:
        mod = self._fresh_branding(dist_name=None)
        self.assertEqual(mod.SENTINEL_FIELD, "_daecore_owned")

    def test_fallback_sentinel_value(self) -> None:
        mod = self._fresh_branding(dist_name=None)
        self.assertEqual(mod.SENTINEL_VALUE, "claude.mcp.daecore@1")

    def test_fallback_mcp_server_name(self) -> None:
        mod = self._fresh_branding(dist_name=None)
        self.assertEqual(mod.MCP_SERVER_NAME, "daecore")

    # ------------------------------------------------------------------
    # KeyError path (metadata["Name"] missing) — same fallback
    # ------------------------------------------------------------------

    def test_keyerror_fallback_package_name_is_daecore(self) -> None:
        """When metadata['Name'] is absent (KeyError), _PKG = 'daecore'."""

        class _FakeMetaMissingName(dict):
            pass

        class _FakeDistNoName:
            def __init__(self) -> None:
                self.metadata = _FakeMetaMissingName()  # no "Name" key

        def _fake_distribution_no_name(pkg: str):  # noqa: ANN202
            return _FakeDistNoName()

        import sys

        with patch(
            "importlib.metadata.distribution",
            side_effect=_fake_distribution_no_name,
        ):
            sys.modules.pop("daecore._branding", None)
            mod = importlib.import_module("daecore._branding")
            sys.modules.pop("daecore._branding", None)

        self.assertEqual(mod.PACKAGE_NAME, "daecore")


if __name__ == "__main__":
    unittest.main()
