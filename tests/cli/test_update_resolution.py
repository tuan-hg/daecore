"""Update runtime, source, reconciliation, and currency-input contracts."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pytest

from daecore.cli import update_commands as up
from daecore.daemon import update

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
    def test_local_tree_with_pyproject_resolves_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
            self.assertEqual(up.resolve_source(tmp), str(Path(tmp).resolve()))

    def test_published_version_pin_is_not_a_source_tree(self):
        with self.assertRaisesRegex(ValueError, "local source tree"):
            up.resolve_source("daecore==2.0.0")

    def test_local_tree_without_pyproject_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                up.resolve_source(tmp)

    def test_no_source_reuses_recorded_local_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
            state = update.UpdateState(
                source_kind="local",
                installed_version="1.0.0",
                runtime_target="C:/runtime",
                source_path=tmp,
                source_hash="a" * 64,
            )
            with mock.patch.object(update, "read_update_state", return_value=state):
                self.assertEqual(up.resolve_source(None), str(Path(tmp).resolve()))

    def test_no_source_refuses_a_missing_recorded_local_tree(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = update.UpdateState(
                source_kind="local",
                installed_version="1.0.0",
                runtime_target="C:/runtime",
                source_path=str(Path(tmp) / "missing"),
                source_hash="a" * 64,
            )
            with mock.patch.object(update, "read_update_state", return_value=state):
                with self.assertRaisesRegex(ValueError, "recorded local update source"):
                    up.resolve_source(None)


class ReconcilePlanProbeTests(unittest.TestCase):
    """The active runtime owns one global, plan-only fingerprint decision."""

    def test_exact_runtime_probe_threads_cwd(self):
        completed = mock.Mock(
            returncode=3,
            stdout=(
                '{"ok":true,"schema_version":2,"runtime_version":"9.9.9",'
                '"drift":true,"planned":'
                '[{"name":"schema","command":["refresh","--all"]}]}'
            ),
        )
        with mock.patch.object(up.subprocess, 'run', return_value=completed) as run:
            result = up._remaining_reconcile_rules(
                'C:/runtime/daecore.exe',
                'C:/unregistered-cwd',
                expected_version='9.9.9',
            )

        self.assertEqual(result, [up._ReconcileAction('schema', ('refresh', '--all'))])
        run.assert_called_once()
        command, = run.call_args.args
        kwargs = run.call_args.kwargs
        env = kwargs.pop('env')
        self.assertEqual(command, ['C:/runtime/daecore.exe', '_drift-plan'])
        self.assertEqual(kwargs, {
            'capture_output': True,
            'text': True,
            'encoding': 'utf-8',
            'errors': 'replace',
            'cwd': 'C:/unregistered-cwd',
            'timeout': up._DRIFT_PLAN_TIMEOUT_SEC,
        })
        self.assertNotIn('PYTHONPATH', env)
        self.assertNotIn('PYTHONHOME', env)
        self.assertEqual(env['DAECORE_UPDATE_CONVERGENCE'], '1')

    def _probe(self, *, returncode=3, stdout=None, expected_version='9.9.9'):
        completed = mock.Mock(
            returncode=returncode,
            stdout=stdout if stdout is not None else (
                '{"ok":true,"schema_version":2,"runtime_version":"9.9.9",'
                '"drift":true,"planned":'
                '[{"name":"schema","command":["refresh","--all"]}]}'
            ),
        )
        with mock.patch.object(up.subprocess, 'run', return_value=completed):
            return up._remaining_reconcile_rules(
                'C:/runtime/daecore.exe', 'C:/cwd',
                expected_version=expected_version,
            )

    def test_probe_fails_closed_on_a_wrong_runtime_answer(self):
        self.assertIsNone(self._probe(expected_version='1.0.0'))

    def test_probe_fails_closed_when_expected_runtime_identity_is_unreadable(self):
        with mock.patch.object(up.subprocess, 'run') as run:
            self.assertIsNone(up._remaining_reconcile_rules(
                'C:/runtime/daecore.exe', 'C:/cwd', expected_version=None,
            ))
        run.assert_not_called()

    def test_probe_accepts_pep440_equivalent_version_spellings(self):
        # importlib.metadata reports the normalized form while __version__ is
        # the raw release literal; `0.3.0-rc1` and `0.3.0rc1` are the same
        # PEP 440 version and must not fail the runtime-identity gate.
        result = self._probe(
            stdout=(
                '{"ok":true,"schema_version":2,"runtime_version":"0.3.0rc1",'
                '"drift":true,"planned":'
                '[{"name":"schema","command":["refresh","--all"]}]}'
            ),
            expected_version='0.3.0-rc1',
        )
        self.assertEqual(
            result, [up._ReconcileAction('schema', ('refresh', '--all'))],
        )

    def test_probe_fails_closed_on_unparseable_version_strings(self):
        self.assertIsNone(self._probe(
            stdout=(
                '{"ok":true,"schema_version":2,"runtime_version":"not-a-version",'
                '"drift":false,"planned":[]}'
            ),
            expected_version='also!bad',
        ))

    def test_probe_fails_closed_on_an_unexpected_protocol_version(self):
        self.assertIsNone(self._probe(stdout=(
            '{"ok":true,"schema_version":1,"runtime_version":"9.9.9",'
            '"drift":false,"planned":[]}'
        )))

    def test_probe_fails_closed_on_a_nonzero_non_drift_exit(self):
        self.assertIsNone(self._probe(returncode=1))

    def test_probe_fails_closed_on_noisy_stdout(self):
        self.assertIsNone(self._probe(stdout=(
            'warming up...\n'
            '{"ok":true,"schema_version":2,"runtime_version":"9.9.9",'
            '"drift":false,"planned":[]}'
        )))

    def test_probe_fails_closed_on_an_unknown_planned_command(self):
        self.assertIsNone(self._probe(stdout=(
            '{"ok":true,"schema_version":2,"runtime_version":"9.9.9",'
            '"drift":true,'
            '"planned":[{"name":"schema","command":["rm","-rf"]}]}'
        )))

    def test_probe_fails_closed_when_exit_and_payload_disagree(self):
        self.assertIsNone(self._probe(returncode=0))

    def test_probe_fails_closed_when_drift_and_plan_disagree(self):
        self.assertIsNone(self._probe(stdout=(
            '{"ok":true,"schema_version":2,"runtime_version":"9.9.9",'
            '"drift":false,'
            '"planned":[{"name":"schema","command":["refresh","--all"]}]}'
        )))

    def test_probe_accepts_a_consistent_clean_answer(self):
        self.assertEqual(self._probe(returncode=0, stdout=(
            '{"ok":true,"schema_version":2,"runtime_version":"9.9.9",'
            '"drift":false,"planned":[]}'
        )), [])

    def test_probe_fails_closed_on_timeout(self):
        with mock.patch.object(
            up.subprocess, 'run',
            side_effect=up.subprocess.TimeoutExpired(cmd='x', timeout=1),
        ):
            self.assertIsNone(up._remaining_reconcile_rules(
                'C:/runtime/daecore.exe', 'C:/cwd', expected_version='9.9.9',
            ))


class CwdWorkspaceLabelTests(unittest.TestCase):
    def test_probe_failure_returns_none_and_diagnoses_on_stderr(self):
        err = io.StringIO()
        with (
            mock.patch(
                "daecore.workspace.scope.current_process_scope",
                side_effect=OSError("registry unreadable"),
            ),
            contextlib.redirect_stderr(err),
        ):
            self.assertIsNone(up._cwd_workspace_label())
        self.assertIn("workspace probe failed", err.getvalue())
        self.assertIn("daecore doctor", err.getvalue())


class SourceHashTests(unittest.TestCase):
    def test_source_hash_none_for_published_spec(self):
        self.assertIsNone(up.source_tree_hash("daecore"))

    def test_native_source_changes_invalidate_update_without_build_noise(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'src/daecore').mkdir(parents=True)
            (root / 'pyproject.toml').write_text('[project]\n')
            native = root / 'native'
            (native / 'src').mkdir(parents=True)
            code = native / 'src/lib.rs'
            code.write_text('pub fn value() -> u8 { 1 }')
            before = up.source_tree_hash(str(root))
            code.write_text('pub fn value() -> u8 { 2 }')
            changed = up.source_tree_hash(str(root))
            self.assertNotEqual(before, changed)
            (native / 'target').mkdir()
            (native / 'target/build-output').write_bytes(b'generated bytes')
            (native / '__pycache__').mkdir()
            (native / '__pycache__/backend.pyc').write_bytes(b'bytecode')
            self.assertEqual(changed, up.source_tree_hash(str(root)))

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
