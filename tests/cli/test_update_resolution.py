"""Update runtime, source, reconciliation, and currency-input contracts."""

import json
from argparse import Namespace
from unittest import mock

import pytest

from daecore import package_build
from daecore.cli.commands.update import command as up
from daecore.cli.commands.update import currency as update_currency
from daecore.cli.commands.update import stored_data as update_reconcile
from daecore.daemon.update import ownership as update_ownership
from daecore.subprocesses import no_window_kwargs

pytestmark = pytest.mark.usefixtures("runtime_replacement_authority")


class VenvDetectionTests:
    def test_venv_root_is_grandparent_of_executable(self, tmp_path):
        # An absolute path in the running system's own form: "C:/x" is a relative path elsewhere.
        venv = tmp_path / "pipx" / "venvs" / "daecore"
        assert update_currency.venv_root_of(venv / "Scripts" / "python.exe") == venv


class HandoverPlanTests:
    def test_a_plan_says_what_the_handover_built(self, tmp_path):
        path = tmp_path / 'plan.json'
        path.write_text(json.dumps({
            'schema': 1, 'version': '2.0.0', 'runtime_name': '2.0.0+src1', 'source': 'C:/tree', 'wheels': ['a.whl'],
            'core_identity': 'f' * 64, 'events': [{'kind': 'update.core_reuse', 'disposition': 'cached'}],
        }), encoding='utf-8')
        plan = update_currency.build_plan(Namespace(handover=str(path)))
        assert (plan.version, plan.runtime_name, plan.source) == ('2.0.0', '2.0.0+src1', 'C:/tree')
        assert plan.wheels == ('a.whl',) and plan.core_identity == 'f' * 64
        assert plan.events == ({'kind': 'update.core_reuse', 'disposition': 'cached'},)

    def test_a_published_plan_names_no_source(self, tmp_path):
        path = tmp_path / 'plan.json'
        path.write_text(json.dumps({'schema': 1, 'version': '2.0.0', 'runtime_name': '2.0.0', 'source': None}),
                        encoding='utf-8')
        assert update_currency.build_plan(Namespace(handover=str(path))).source is None

    def test_a_later_field_is_ignored(self, tmp_path):
        path = tmp_path / 'plan.json'
        path.write_text(json.dumps({'schema': 9, 'version': '2.0.0', 'runtime_name': '2.0.0', 'source': None,
                                    'added_later': True}), encoding='utf-8')
        assert update_currency.build_plan(Namespace(handover=str(path))).version == '2.0.0'

    def test_no_plan_points_at_the_command(self):
        with pytest.raises(ValueError, match='run `daecore update`'):
            update_currency.build_plan(Namespace(handover=None))

    def test_an_unreadable_plan_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match='could not be read'):
            update_currency.build_plan(Namespace(handover=str(tmp_path / 'missing.json')))
        (tmp_path / 'partial.json').write_text('{}', encoding='utf-8')
        with pytest.raises(ValueError, match='could not be read'):
            update_currency.build_plan(Namespace(handover=str(tmp_path / 'partial.json')))


class ReconcilePlanProbeTests:
    """The active runtime owns one global, plan-only fingerprint decision."""

    def test_exact_runtime_probe_threads_cwd(self, monkeypatch):
        proof = {update_ownership.UPDATE_CONVERGENCE_ENV_VAR: "validated-owner"}
        monkeypatch.setattr(update_ownership, "update_convergence_environment", lambda: proof)
        completed = mock.Mock(
            returncode=3,
            stdout=(
                '{"ok":true,"schema_version":2,"runtime_version":"9.9.9",'
                '"drift":true,"planned":'
                '[{"name":"schema","command":["refresh","--all"]}]}'
            ),
        )
        with mock.patch.object(up.subprocess, 'run', return_value=completed) as run:
            result = update_reconcile.remaining_reconcile_rules(
                'C:/runtime/daecore.exe',
                'C:/unregistered-cwd',
                expected_version='9.9.9',
            )

        assert result == [update_reconcile.ReconcileAction('schema', ('refresh', '--all'))]
        run.assert_called_once()
        command, = run.call_args.args
        kwargs = run.call_args.kwargs
        env = kwargs.pop('env')
        assert command == ['C:/runtime/daecore.exe', '_drift-plan']
        assert kwargs == {
            'capture_output': True, 'text': True, 'encoding': 'utf-8', 'errors': 'replace',
            'cwd': 'C:/unregistered-cwd', 'timeout': update_reconcile._DRIFT_PLAN_TIMEOUT_SEC, **no_window_kwargs(),
        }
        assert 'PYTHONPATH' not in env
        assert 'PYTHONHOME' not in env
        assert env['DAECORE_UPDATE_CONVERGENCE'] == proof[update_ownership.UPDATE_CONVERGENCE_ENV_VAR]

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
            return update_reconcile.remaining_reconcile_rules(
                'C:/runtime/daecore.exe', 'C:/cwd',
                expected_version=expected_version,
            )

    def test_probe_fails_closed_on_a_wrong_runtime_answer(self):
        assert self._probe(expected_version='1.0.0') is None

    def test_probe_fails_closed_when_expected_runtime_identity_is_unreadable(self):
        with mock.patch.object(up.subprocess, 'run') as run:
            assert update_reconcile.remaining_reconcile_rules('C:/runtime/daecore.exe', 'C:/cwd', expected_version=None) is None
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
        assert result == [update_reconcile.ReconcileAction('schema', ('refresh', '--all'))]

    def test_probe_fails_closed_on_unparseable_version_strings(self):
        assert self._probe(stdout='{"ok":true,"schema_version":2,"runtime_version":"not-a-version",' '"drift":false,"planned":[]}', expected_version='also!bad') is None

    def test_probe_fails_closed_on_an_unexpected_protocol_version(self):
        assert self._probe(stdout='{"ok":true,"schema_version":1,"runtime_version":"9.9.9",' '"drift":false,"planned":[]}') is None

    def test_probe_fails_closed_on_a_nonzero_non_drift_exit(self):
        assert self._probe(returncode=1) is None

    def test_probe_fails_closed_on_noisy_stdout(self):
        assert self._probe(stdout='warming up...\n' '{"ok":true,"schema_version":2,"runtime_version":"9.9.9",' '"drift":false,"planned":[]}') is None

    def test_probe_fails_closed_on_an_unknown_planned_command(self):
        assert self._probe(stdout='{"ok":true,"schema_version":2,"runtime_version":"9.9.9",' '"drift":true,' '"planned":[{"name":"schema","command":["rm","-rf"]}]}') is None

    def test_probe_fails_closed_when_exit_and_payload_disagree(self):
        assert self._probe(returncode=0) is None

    def test_probe_fails_closed_when_drift_and_plan_disagree(self):
        assert self._probe(stdout='{"ok":true,"schema_version":2,"runtime_version":"9.9.9",' '"drift":false,' '"planned":[{"name":"schema","command":["refresh","--all"]}]}') is None

    def test_probe_accepts_a_consistent_clean_answer(self):
        assert self._probe(returncode=0, stdout='{"ok":true,"schema_version":2,"runtime_version":"9.9.9",' '"drift":false,"planned":[]}') == []

    def test_probe_fails_closed_on_timeout(self):
        with mock.patch.object(
            up.subprocess, 'run',
            side_effect=up.subprocess.TimeoutExpired(cmd='x', timeout=1),
        ):
            assert update_reconcile.remaining_reconcile_rules('C:/runtime/daecore.exe', 'C:/cwd', expected_version='9.9.9') is None


class SourceHashTests:
    def test_source_hash_none_for_published_spec(self):
        assert package_build.source_tree_hash("daecore") is None

    def test_source_hash_of_fixed_inputs_is_pinned(self, tmp_path):
        # The fingerprint names installed runtime directories and update
        # receipts; a change to the walk or digest must not move it.
        from tests._helpers.fingerprint_tree import SOURCE_TREE_HASH, write_fingerprint_tree

        root = write_fingerprint_tree(tmp_path / 'tree')
        assert package_build.source_tree_hash(str(root)) == SOURCE_TREE_HASH

    def test_native_source_changes_invalidate_update_without_build_noise(self, tmp_path):
        root = tmp_path
        (root / 'src/daecore').mkdir(parents=True)
        (root / 'pyproject.toml').write_text('[project]\n')
        native = root / 'core'
        (native / 'src').mkdir(parents=True)
        code = native / 'src/lib.rs'
        code.write_text('pub fn value() -> u8 { 1 }')
        before = package_build.source_tree_hash(str(root))
        code.write_text('pub fn value() -> u8 { 2 }')
        changed = package_build.source_tree_hash(str(root))
        assert before != changed
        (native / 'target').mkdir()
        (native / 'target/build-output').write_bytes(b'generated bytes')
        (native / '__pycache__').mkdir()
        (native / '__pycache__/database.pyc').write_bytes(b'bytecode')
        assert changed == package_build.source_tree_hash(str(root))

    def test_source_hash_stable_then_content_and_rename_sensitive(self, tmp_path):
        root = tmp_path
        (root / "src" / "daecore").mkdir(parents=True)
        leaf = root / "src" / "daecore" / "a.py"
        leaf.write_text("x = 1\n", encoding="utf-8")
        (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        h1 = package_build.source_tree_hash(str(root))
        assert h1 == package_build.source_tree_hash(str(root))
        leaf.write_text("x = 2\n", encoding="utf-8")
        assert h1 != package_build.source_tree_hash(str(root))
        leaf.write_text("x = 1\n", encoding="utf-8")
        restored = package_build.source_tree_hash(str(root))
        assert h1 == restored
        leaf.rename(root / "src" / "daecore" / "b.py")
        assert restored != package_build.source_tree_hash(str(root))

    def test_source_hash_covers_non_python_package_data(self, tmp_path):
        root = tmp_path
        templates = root / "src" / "daecore" / "setup" / "templates"
        templates.mkdir(parents=True)
        (root / "src" / "daecore" / "__init__.py").write_text(
            "x = 1\n",
            encoding="utf-8",
        )
        template = templates / "AGENTS.md"
        template.write_text("v1\n", encoding="utf-8")
        (root / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
        before = package_build.source_tree_hash(str(root))
        template.write_text("v2\n", encoding="utf-8")
        assert before != package_build.source_tree_hash(str(root))
