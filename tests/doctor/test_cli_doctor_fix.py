"""cmd_doctor --fix orchestrator tests.

Validates the wiring layer that sits between the doctor checks and the
remediation dispatcher.  Skips end-to-end argparse round-tripping —
those would couple this suite to every cmd_doctor dependency; the
relevant invariants are observable at the function-level surface.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import run_fix as _doctor_run_fix  # noqa: E402
from daecore.doctor.signals import DoctorFinding  # noqa: E402


class DoctorFixOrchestratorTests:
    def test_all_ok_returns_zero(self, capsys, tmp_path):
        checks = [
            DoctorFinding('python', 'OK', '3.12.5'),
            DoctorFinding('schema', 'OK', 'v8 (4250 chunks)'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            project_root=tmp_path,
            yes=False,
            dry_run=True,
            emit_json=False,
        )
        assert rc == 0
        captured = capsys.readouterr()
        assert 'all fixable findings resolved' in captured.out

    def test_warn_with_auto_tier_fix_succeeds_in_dry_run(self, capsys, tmp_path):
        checks = [
            DoctorFinding('setup-split-scope', 'WARN', 'stale ref in stop-chain.js'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            project_root=tmp_path,
            yes=False,
            dry_run=True,
            emit_json=False,
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert 'setup-split-scope' in out
        assert 'fixed' in out
        assert 'dry-run' in out

    def test_warn_with_prompt_tier_without_yes_marks_unresolved(self, capsys, tmp_path):
        checks = [
            DoctorFinding('reranker', 'WARN', 'HF cache miss'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            project_root=tmp_path,
            yes=False,
            dry_run=True,
            emit_json=False,
        )
        assert rc == 1
        out = capsys.readouterr().out
        assert 'prompt-required' in out
        assert '--yes' in out

    def test_warn_with_unfixable_tier_marks_unresolved(self, capsys, tmp_path):
        checks = [
            DoctorFinding('live-reindex', 'WARN', 'watchdog not installed'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            project_root=tmp_path,
            yes=False,
            dry_run=True,
            emit_json=False,
        )
        assert rc == 1
        out = capsys.readouterr().out
        assert 'skipped' in out

    def test_json_mode_emits_structured_report(self, capsys, tmp_path):
        checks = [
            DoctorFinding('setup-split-scope', 'WARN', 'stale'),
            DoctorFinding('python', 'OK', '3.12'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            project_root=tmp_path,
            yes=False,
            dry_run=True,
            emit_json=True,
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload['mode'] == 'fix'
        assert payload['dry_run'] is True
        rows = payload['rows']
        # Both rows present, each with tier + remediation fields.
        names = {r['name'] for r in rows}
        assert {'setup-split-scope', 'python'} <= names
        for r in rows:
            assert 'tier' in r
            assert 'remediation' in r

    def test_mixed_findings_returns_one_when_any_unresolved(self, capsys, tmp_path):
        checks = [
            DoctorFinding('setup-split-scope', 'WARN', 'stale'),
            DoctorFinding('reranker', 'WARN', 'HF cache miss'),
        ]
        rc = _doctor_run_fix(
            checks=checks,
            memory_stats={},
            config=None,
            project_root=tmp_path,
            yes=False,
            dry_run=True,
            emit_json=False,
        )
        # Auto tier (split-scope) fixes; PROMPT tier (reranker) without --yes is unresolved.
        assert rc == 1
