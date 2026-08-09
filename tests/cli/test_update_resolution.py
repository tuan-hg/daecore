"""Update runtime, source, reconciliation, and currency-input contracts."""

import contextlib
import io
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli import update_commands as up

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")


class VenvDetectionTests(unittest.TestCase):
    def test_pipx_layout_detected(self):
        root = (
            Path("C:/Users/u/pipx/venvs/daecore")
            if up.os.name == "nt"
            else Path("/home/u/.local/pipx/venvs/daecore")
        )
        self.assertTrue(up._is_pipx_venv(root))

    def test_plain_venv_rejected(self):
        self.assertFalse(up._is_pipx_venv(Path("C:/Users/u/.venvs/daecore")))

    def test_venv_root_is_grandparent_of_executable(self):
        exe = Path("C:/x/pipx/venvs/daecore/Scripts/python.exe")
        self.assertEqual(up._venv_root(exe), Path("C:/x/pipx/venvs/daecore"))


class HostConfigRefreshTests(unittest.TestCase):
    def test_refresh_host_configs_uses_forced_owned_block_convergence(self):
        with mock.patch.object(up, "_run", return_value=7) as run:
            result = up._refresh_host_configs("C:/runtime/daecore.exe")

        self.assertEqual(result, 7)
        run.assert_called_once_with(
            [
                "C:/runtime/daecore.exe",
                "setup",
                "--refresh-templates",
                "--yes",
                "--force",
            ],
            check=False,
            quiet=True,
        )


class UvResolutionTests(unittest.TestCase):
    """Resolve uv from PATH first, then the managed runtime."""

    def test_path_uv_wins_over_venv(self):
        with mock.patch("shutil.which", return_value="/usr/bin/uv"):
            self.assertEqual(up._uv_exe(Path("C:/nope/venv")), "/usr/bin/uv")

    def test_venv_local_uv_found_when_path_has_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            venv = Path(tmp)
            uv_path = up._exe(venv, "uv")
            uv_path.parent.mkdir(parents=True, exist_ok=True)
            uv_path.write_text("", encoding="utf-8")
            with mock.patch("shutil.which", return_value=None):
                self.assertEqual(up._uv_exe(venv), str(uv_path))

    def test_none_when_no_uv_on_path_or_in_venv(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("shutil.which", return_value=None):
                self.assertIsNone(up._uv_exe(Path(tmp)))


class ResolveSourceTests(unittest.TestCase):
    def test_default_is_published_package(self):
        with mock.patch.object(up, "_read_update_marker", return_value={}):
            self.assertEqual(up.resolve_source(None), "daecore")

    def test_local_tree_with_pyproject_resolves_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
            self.assertEqual(up.resolve_source(tmp), str(Path(tmp).resolve()))

    def test_pinned_published_spec_is_explicit_override(self):
        self.assertEqual(up.resolve_source("daecore==2.0.0"), "daecore==2.0.0")

    def test_local_tree_without_pyproject_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                up.resolve_source(tmp)

    def test_no_source_reuses_recorded_local_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
            with mock.patch.object(up, "_read_update_marker", return_value={"source": tmp}):
                self.assertEqual(up.resolve_source(None), str(Path(tmp).resolve()))

    def test_no_source_ignores_stale_recorded_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(up, "_read_update_marker", return_value={"source": tmp}):
                self.assertEqual(up.resolve_source(None), "daecore")


class ReconcilePendingConfigThreadingTests(unittest.TestCase):
    """Use one resolved config for every reconciliation fingerprint leg."""

    def test_resolved_config_is_threaded_to_every_fingerprint_leg(self):
        sentinel_config = object()
        rules = ("rule-a", "rule-b")
        seen: dict = {}

        def _fake_eligible(config):
            seen["eligible"] = config
            return rules

        def _fake_stored_for(config):
            seen["stored"] = config
            return {"embedder_model": "stored"}

        def _fake_package(rules_arg, config=None):
            seen["package_rules"] = rules_arg
            seen["package_config"] = config
            return {"embedder_model": "package"}

        def _fake_plan(stored, package, *, rules):
            return ("rule-a",)

        with (
            mock.patch("daecore.cli.common._load_config", return_value=sentinel_config),
            mock.patch("daecore.cli.drift_commands._eligible_rules", _fake_eligible),
            mock.patch("daecore.cli.drift_commands._stored_fingerprints_for", _fake_stored_for),
            mock.patch("daecore.cli.drift_commands._package_fingerprints", _fake_package),
            mock.patch("daecore.cli.drift_planner.plan_reconciliations", _fake_plan),
        ):
            result = up._reconcile_pending(Namespace(config=None))

        self.assertTrue(result)
        self.assertIs(seen["eligible"], sentinel_config)
        self.assertIs(seen["stored"], sentinel_config)
        self.assertIs(seen["package_config"], sentinel_config)
        self.assertEqual(seen["package_rules"], rules)


class CwdWorkspaceLabelTests(unittest.TestCase):
    def test_probe_failure_returns_none_and_diagnoses_on_stderr(self):
        err = io.StringIO()
        with (
            mock.patch(
                "daecore.workspace.identity.identify_workspace",
                side_effect=OSError("registry unreadable"),
            ),
            contextlib.redirect_stderr(err),
        ):
            self.assertIsNone(up._cwd_workspace_label())
        self.assertIn("workspace probe failed", err.getvalue())
        self.assertIn("daecore doctor", err.getvalue())


class SourceHashAndMarkerTests(unittest.TestCase):
    def test_source_hash_none_for_published_spec(self):
        self.assertIsNone(up.source_tree_hash("daecore"))

    def test_source_hash_stable_then_content_and_rename_sensitive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "src" / "daecore").mkdir(parents=True)
            leaf = root / "src" / "daecore" / "a.py"
            leaf.write_text("x = 1\n", encoding="utf-8")
            (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
            h1 = up.source_tree_hash(str(root))
            self.assertEqual(h1, up.source_tree_hash(str(root)))
            leaf.write_text("x = 2\n", encoding="utf-8")
            self.assertNotEqual(h1, up.source_tree_hash(str(root)))
            leaf.write_text("x = 1\n", encoding="utf-8")
            restored = up.source_tree_hash(str(root))
            self.assertEqual(h1, restored)
            leaf.rename(root / "src" / "daecore" / "b.py")
            self.assertNotEqual(restored, up.source_tree_hash(str(root)))

    def test_marker_round_trip_and_none_never_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = Path(tmp) / "update-state.json"
            with mock.patch.object(up, "_update_marker_path", return_value=marker):
                up._write_update_marker("abc123", "0.2.0", "C:/v/daecore-0.2.0")
                self.assertEqual(
                    up._read_update_marker(),
                    {
                        "source_hash": "abc123",
                        "version": "0.2.0",
                        "runtime_target": "C:/v/daecore-0.2.0",
                    },
                )
                marker.unlink()
                up._write_update_marker(None, "0.3.0", "C:/v/daecore-0.2.0")
                self.assertFalse(marker.exists())
                self.assertEqual(up._read_update_marker(), {})

    def test_source_hash_covers_non_python_package_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            templates = root / "src" / "daecore" / "setup" / "templates"
            templates.mkdir(parents=True)
            (root / "src" / "daecore" / "__init__.py").write_text(
                "x = 1\n",
                encoding="utf-8",
            )
            template = templates / "AGENTS.md"
            template.write_text("v1\n", encoding="utf-8")
            (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
            before = up.source_tree_hash(str(root))
            template.write_text("v2\n", encoding="utf-8")
            self.assertNotEqual(before, up.source_tree_hash(str(root)))
