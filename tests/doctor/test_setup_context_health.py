"""Setup context-receipt and template-drift health contracts."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.agent_use.binding import (
    FINGERPRINT_VERSION,
    POLICY_ID,
    RECEIPT_SCHEMA_VERSION,
    ConversationContextReceipt,
)
from daecore.doctor.checks import (
    WorkspaceTarget,
    _check_store_schema,
)
from daecore.doctor.checks.setup_drift import (
    _context_binding_finding,
    _template_drift_scan,
)


class _Cfg:
    pass


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    return home


class ContextBindingTests:
    @staticmethod
    def _install_hook(fake_home: Path, adapter: str = 'claude-code') -> None:
        if adapter == 'claude-code':
            target = (
                fake_home / '.claude' / 'hooks' / 'session'
                / 'session-daecore-first-banner.js'
            )
        elif adapter == 'codex-cli':
            target = fake_home / '.codex' / 'hooks' / 'daecore-context-bind.js'
        else:
            target = fake_home / '.cursor' / 'hooks' / 'daecore-context-bind.js'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("spawnSync(command, ['_context-bind']);\n", encoding='utf-8')

    @staticmethod
    def _write_receipt(
        fake_home: Path,
        adapter: str = 'claude-code',
        *,
        degraded: bool = False,
        age_days: float = 0.0,
        append: bool = False,
    ) -> None:
        from datetime import UTC, datetime, timedelta

        timestamp = (
            datetime.now(UTC) - timedelta(days=age_days)
        ).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
        receipt = ConversationContextReceipt(
            receipt_schema_version=RECEIPT_SCHEMA_VERSION,
            policy_id=POLICY_ID,
            receipt_id=f'receipt-{adapter}',
            host_adapter_id=adapter,
            host_version='1.0.0',
            adapter_contract_version='agent-use.v3.2',
            fingerprint_version=FINGERPRINT_VERSION,
            session_fingerprint='a' * 64,
            workspace_ref='workspace-1',
            served_generation=1,
            generation_token='generation-1',
            orientation_refs=(),
            orientation_digest='b' * 64,
            delivery_mode='additional_context',
            status='degraded' if degraded else 'fresh',
            degradation_codes=('orientation-unavailable',) if degraded else (),
            snapshot_captured_at=timestamp,
            handoff_attempt_count=1,
            handed_off_count=1,
            last_handoff_status='handed_off',
            last_handoff_at=timestamp,
            created_at=timestamp,
            refreshed_at=None,
            last_seen_at=timestamp,
        )
        target = fake_home / '.daecore' / 'conversation-receipts.jsonl'
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(receipt.as_mapping()) + '\n'
        if append and target.exists():
            target.write_text(
                target.read_text(encoding='utf-8') + line, encoding='utf-8',
            )
        else:
            target.write_text(line, encoding='utf-8')

    def test_skip_without_installed_v3_hook(self, fake_home):
        finding = _context_binding_finding()
        assert finding.name == 'host-runtime'
        assert finding.status == 'SKIP'

    def test_warn_when_installed_hook_has_no_receipt(self, fake_home):
        self._install_hook(fake_home)
        finding = _context_binding_finding()
        assert finding.status == 'WARN'
        assert 'no validated receipts' in finding.message

    def test_explicit_unregistered_target_is_scanned_for_project_hooks(
        self, fake_home, tmp_path,
    ):
        from daecore.doctor.checks.setup_drift import _check_host_runtime

        project = tmp_path / 'unregistered-project'
        project.mkdir()
        self._install_hook(project)

        finding = _check_host_runtime([WorkspaceTarget(root=project)])

        assert finding.status == 'WARN'
        assert 'no validated receipts' in finding.message

    def test_codex_runtime_receives_explicit_targets(
        self, fake_home, tmp_path, monkeypatch,
    ):
        from daecore.doctor.checks import mcp_surface
        from daecore.doctor.checks.setup_drift import _check_host_runtime
        from daecore.doctor.signals import DoctorFinding

        project = tmp_path / 'unregistered-project'
        project.mkdir()
        observed: list[Path] = []

        def _codex(roots):
            observed.extend(roots)
            return DoctorFinding('host-runtime', 'WARN', 'Codex wiring is stale')

        monkeypatch.setattr(mcp_surface, '_codex_runtime_finding', _codex)

        finding = _check_host_runtime([WorkspaceTarget(root=project)])

        assert observed == [project]
        assert finding.status == 'WARN'

    def test_warn_when_installed_hook_is_not_v3(self, fake_home):
        target = (
            fake_home / '.claude' / 'hooks' / 'session'
            / 'session-daecore-first-banner.js'
        )
        target.parent.mkdir(parents=True)
        target.write_text("console.log('old banner');\n", encoding='utf-8')
        finding = _context_binding_finding()
        assert finding.status == 'WARN'
        assert 'does not invoke' in finding.message

    def test_ok_after_validated_handoff(self, fake_home):
        self._install_hook(fake_home)
        self._write_receipt(fake_home)
        finding = _context_binding_finding()
        assert finding.status == 'OK'
        assert 'validated: claude-code' in finding.message

    def test_warn_when_latest_receipt_is_recently_degraded(self, fake_home):
        self._install_hook(fake_home)
        self._write_receipt(fake_home, degraded=True)
        finding = _context_binding_finding()
        assert finding.status == 'WARN'
        assert 'degraded: orientation-unavailable' in finding.message
        # The remediation names the actual cause, never a template refresh.
        assert 'refresh-templates' not in finding.message

    def test_stale_degraded_receipt_reads_as_dormant_not_actionable(
        self, fake_home,
    ):
        # Only a NEW session in a host can supersede its latest receipt.
        # Without the attention window, one degraded receipt from a host the
        # operator stopped using kept the whole install amber forever.
        self._install_hook(fake_home)
        self._write_receipt(fake_home, degraded=True, age_days=30)
        finding = _context_binding_finding()
        assert finding.status == 'OK'
        assert 'dormant: claude-code' in finding.message

    def test_never_used_host_does_not_warn(self, fake_home):
        # An installed host with no receipts at all is unused, not broken —
        # warning would nag until the operator adopts a host they may never
        # want.
        self._install_hook(fake_home)
        self._install_hook(fake_home, adapter='codex-cli')
        self._write_receipt(fake_home)
        finding = _context_binding_finding()
        assert finding.status == 'OK'
        assert 'validated: claude-code' in finding.message
        assert 'unused: codex-cli' in finding.message

    def test_one_degraded_host_does_not_taint_a_healthy_one(self, fake_home):
        self._install_hook(fake_home)
        self._install_hook(fake_home, adapter='codex-cli')
        self._write_receipt(fake_home)
        self._write_receipt(
            fake_home, adapter='codex-cli', degraded=True, append=True,
        )
        finding = _context_binding_finding()
        assert finding.status == 'WARN'
        assert 'codex-cli' in finding.message
        assert 'claude-code' not in finding.message.split('—')[0]


class SchemaVersionTests:
    """Encrypted-store schema drift (WARN/OK/get-only) is pinned in
    tests/doctor/test_encstore_signals.py::SetupSchemaVersionECSTests; the
    retired plaintext-JSONL read path has no coverage because it no longer
    exists."""

    def test_skip_when_store_absent(self, fake_home):
        finding = _check_store_schema(_Cfg())
        assert finding.name == 'store-schema'
        assert finding.status == 'SKIP'


class SetupTemplateDriftExemptionTests:
    """~/.claude.json is Claude-owned and continuously rewritten, so a
    CUSTOMIZED (hash-only) drift there is cosmetic and exempt; a genuinely
    missing/older entry still surfaces, and other hosts are unaffected."""

    @staticmethod
    def _patch_plan(monkeypatch, plans):
        from types import SimpleNamespace

        from daecore.setup.cli import HOST_NAMES
        monkeypatch.setattr(
            'daecore.setup.config.load_setup_config',
            lambda *a, **k: SimpleNamespace(
                daemon_port=7424, daemon_bind_host='127.0.0.1', codex_approval_mode='approve',
            ),
        )
        monkeypatch.setattr(
            'daecore.setup.detection.detect_all',
            lambda *a, **k: {h: SimpleNamespace(detected=True) for h in HOST_NAMES},
        )
        monkeypatch.setattr('daecore.setup.render.build_render_params', lambda **k: object())
        monkeypatch.setattr('daecore.setup.plan.build_plan', lambda **k: plans)

    @staticmethod
    def _plan(host, name, action):
        from types import SimpleNamespace
        target = Path.home() / name
        return SimpleNamespace(
            host=host, enabled=True,
            items=[SimpleNamespace(target_path=target,
                                   merge_plan=SimpleNamespace(action=action))],
        )

    def test_claude_json_customized_drift_is_exempt(self, monkeypatch, tmp_path):
        from daecore.setup.merge import MergeAction
        self._patch_plan(monkeypatch, [
            self._plan('claude', '.claude.json', MergeAction.CUSTOMIZED),
            self._plan('codex', '.codex/config.toml', MergeAction.CUSTOMIZED),
        ])
        scan = _template_drift_scan(tmp_path)
        assert scan.error is None
        # Operator hand-edits partition into the customized set (INFO+ack
        # semantics downstream), never the stale set; ~/.claude.json's
        # hash-only churn stays fully exempt.
        assert scan.user_stale == ()
        assert any('config.toml' in label for label in scan.user_customized)
        assert not any(
            '.claude.json' in label
            for label in scan.user_customized + scan.user_stale
        )

    def test_claude_json_missing_entry_still_flags(self, monkeypatch, tmp_path):
        from daecore.setup.merge import MergeAction
        self._patch_plan(monkeypatch, [
            SimpleNamespace(
                host='claude',
                enabled=True,
                items=[
                    SimpleNamespace(
                        target_path=Path.home() / '.claude.json',
                        merge_plan=SimpleNamespace(action=MergeAction.MERGE_KEYS),
                    ),
                    SimpleNamespace(
                        target_path=Path.home() / '.claude/CLAUDE.md',
                        merge_plan=SimpleNamespace(action=MergeAction.NOOP),
                    ),
                ],
            ),
        ])
        scan = _template_drift_scan(tmp_path)
        # A MISSING daecore entry (MERGE_KEYS, not CUSTOMIZED) is real → not exempt.
        assert any('.claude.json' in label for label in scan.user_stale)

    def test_detected_but_unowned_host_is_out_of_scope(
        self, monkeypatch, tmp_path,
    ):
        """Detection proves availability, not consent or Daecore ownership."""
        from daecore.setup.merge import MergeAction

        self._patch_plan(monkeypatch, [
            self._plan('cursor', '.cursor/rules/daecore.mdc', MergeAction.CREATE),
        ])

        scan = _template_drift_scan(tmp_path)

        assert scan.error is None
        assert scan.user_stale == ()
        assert scan.project_stale == ()
