"""Unit coverage for the 4 setup-layer doctor checks.

Each check is read-only and returns `(name, status, message)`. The tests
construct realistic on-disk + memory-store scenarios in `tmp_path` and
verify the right status is emitted for each. Companion to
`test_setup_merge.py`; same fixture style.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import (  # noqa: E402,I001
    _check_setup_context_binding as _doctor_check_setup_context_binding,
    _check_setup_schema_version as _doctor_check_setup_schema_version,
    _check_setup_sentinel_orphans as _doctor_check_setup_sentinel_orphans,
    _check_setup_split_scope as _doctor_check_setup_split_scope,
    _check_setup_template_drift as _doctor_check_setup_template_drift,
)
from daecore.memory.schema import MEMORY_SCHEMA_VERSION  # noqa: E402
from daecore.setup.merge import WholeFileSentinelEngine  # noqa: E402
from daecore.agent_use.binding import (  # noqa: E402
    FINGERPRINT_VERSION,
    POLICY_ID,
    RECEIPT_SCHEMA_VERSION,
    ConversationContextReceipt,
)


class _Cfg:
    """Stub config with the surface `_doctor_check_setup_schema_version` reads.

    The schema check only reaches into config indirectly via the
    `~/.daecore/memory/records.jsonl` path (resolved from `Path.home()`),
    so the stub is intentionally minimal.
    """


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    """Redirect `Path.home()` so each test starts with an empty fake home."""
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    return home


class SplitScopeTests:
    def test_ok_when_no_chain_dispatcher(self, fake_home, tmp_path):
        project = tmp_path / 'project'
        project.mkdir()
        # User-scope hooks but no chain dispatcher → not a split-scope risk.
        (fake_home / '.claude' / 'hooks' / 'stop').mkdir(parents=True)
        (fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').write_text(
            '// _daecore_owned: claude.hooks.stop-write-nudge@1\n',
            encoding='utf-8',
        )
        _finding_1 = _doctor_check_setup_split_scope(project)
        name, status, _msg = _finding_1.name, _finding_1.status, _finding_1.message
        assert name == 'setup-split-scope'
        assert status == 'OK'

    def test_warn_when_dispatcher_references_daecore_hook(self, fake_home, tmp_path):
        project = tmp_path / 'project'
        (project / '.claude' / 'hooks' / 'chains').mkdir(parents=True)
        # Dispatcher entry names a daecore hook by stem — same pattern the
        # operator's stop-chain.js used pre-migrate.
        (project / '.claude' / 'hooks' / 'chains' / 'stop-chain.js').write_text(
            "const HOOKS = [\n"
            "  ['stop-daecore-write-nudge', '../stop/stop-daecore-write-nudge'],\n"
            "];\n",
            encoding='utf-8',
        )
        (fake_home / '.claude' / 'hooks' / 'stop').mkdir(parents=True)
        (fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').write_text(
            '// _daecore_owned: claude.hooks.stop-write-nudge@1\n',
            encoding='utf-8',
        )
        _finding_2 = _doctor_check_setup_split_scope(project)
        _name, status, msg = _finding_2.name, _finding_2.status, _finding_2.message
        assert status == 'WARN'
        assert 'stop-chain.js' in msg
        assert 'stop-daecore-write-nudge' in msg
        assert 'daecore setup --scope project' in msg
        assert '--migrate' not in msg

    def test_ok_when_dispatcher_has_no_daecore_refs(self, fake_home, tmp_path):
        """Post-migrate state: dispatcher exists but no daecore stems remain.

        Closes the predicate gap surfaced 2026-05-18 when an operator scrubs
        every daecore-targeted entry from the chain dispatcher — the WARN
        previously fired anyway because the check was structural.
        """
        project = tmp_path / 'project'
        (project / '.claude' / 'hooks' / 'chains').mkdir(parents=True)
        (project / '.claude' / 'hooks' / 'chains' / 'stop-chain.js').write_text(
            "const HOOKS = [\n"
            "  ['stop-verify-changed', '../stop/stop-verify-changed'],\n"
            "  ['stop-cost-tracker', '../stop/stop-cost-tracker'],\n"
            "];\n",
            encoding='utf-8',
        )
        (fake_home / '.claude' / 'hooks' / 'stop').mkdir(parents=True)
        (fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js').write_text(
            '// _daecore_owned: claude.hooks.stop-write-nudge@1\n',
            encoding='utf-8',
        )
        _finding_3 = _doctor_check_setup_split_scope(project)
        _name, status, msg = _finding_3.name, _finding_3.status, _finding_3.message
        assert status == 'OK'
        assert 'no scope mismatch detected' in msg

    def test_ok_when_user_hooks_absent(self, fake_home, tmp_path):
        """Project-scope-only install: no user-scope hooks exist → not split."""
        project = tmp_path / 'project'
        (project / '.claude' / 'hooks' / 'chains').mkdir(parents=True)
        (project / '.claude' / 'hooks' / 'chains' / 'stop-chain.js').write_text(
            "['stop-daecore-write-nudge', '../stop/stop-daecore-write-nudge']\n",
            encoding='utf-8',
        )
        # No user-scope hook files created.
        _finding_4 = _doctor_check_setup_split_scope(project)
        _name, status, _msg = _finding_4.name, _finding_4.status, _finding_4.message
        assert status == 'OK'


class SentinelOrphanTests:
    def test_ok_when_no_install_present(self, fake_home, tmp_path):
        project = tmp_path / 'project'
        project.mkdir()
        _finding_5 = _doctor_check_setup_sentinel_orphans(project)
        _name, status, _msg = _finding_5.name, _finding_5.status, _finding_5.message
        assert status == 'OK'

    def test_warn_when_hook_exists_without_sentinel(self, fake_home, tmp_path):
        """The 2026-05-14 silent-fail class — pre-marker install lingering."""
        project = tmp_path / 'project'
        project.mkdir()
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        stop_hook.write_text(
            "#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n",
            encoding='utf-8',
        )
        _finding_6 = _doctor_check_setup_sentinel_orphans(project)
        _name, status, msg = _finding_6.name, _finding_6.status, _finding_6.message
        assert status == 'WARN'
        assert 'stop-daecore-write-nudge.js' in msg
        assert 'daecore setup' in msg

    def test_warn_when_retired_hook_still_carries_valid_old_sentinel(
        self, fake_home, tmp_path,
    ):
        from daecore.sentinel import SentinelKey, render_owned_block

        project = tmp_path / 'project'
        project.mkdir()
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        assert key is not None
        stop_hook.write_text(
            render_owned_block(
                key,
                '1',
                "'use strict';\nconsole.log('ok');\n",
                comment_prefix='//',
            ),
            encoding='utf-8',
        )
        _finding_7 = _doctor_check_setup_sentinel_orphans(project)
        _name, status, msg = _finding_7.name, _finding_7.status, _finding_7.message
        assert status == 'WARN'
        assert 'retired sentinel' in msg

    def test_ok_when_hook_was_written_by_whole_file_setup_engine(self, fake_home, tmp_path):
        project = tmp_path / 'project'
        project.mkdir()
        session_hook = (
            fake_home / '.claude' / 'hooks' / 'session' / 'session-daecore-first-banner.js'
        )
        session_hook.parent.mkdir(parents=True)
        template = (
            '#!/usr/bin/env node\n'
            '// daecore-setup-template: v{{daecore_version}} sha:{{template_hash}} '
            'content_hash:{{installed_hash}}\n'
            '// _daecore_owned: claude.hooks.session-start-banner@1\n'
            "console.log('ok');\n"
        )
        plan = WholeFileSentinelEngine('.js').plan(
            None,
            template,
            '0.1.0',
            template_hash='1234abcd',
        )
        assert plan.payload is not None
        session_hook.write_text(plan.payload, encoding='utf-8')

        _finding_8 = _doctor_check_setup_sentinel_orphans(project)
        _name, status, _msg = _finding_8.name, _finding_8.status, _finding_8.message
        assert status == 'OK'

    def test_warn_when_hook_carries_ownership_without_marker(self, fake_home, tmp_path):
        project = tmp_path / 'project'
        project.mkdir()
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        stop_hook.write_text(
            '// _daecore_owned: claude.hooks.stop-write-nudge@1\n'
            "'use strict';\nconsole.log('partial');\n",
            encoding='utf-8',
        )
        _finding_9 = _doctor_check_setup_sentinel_orphans(project)
        _name, status, msg = _finding_9.name, _finding_9.status, _finding_9.message
        assert status == 'WARN'
        assert 'ownership_without_marker' in msg

    def test_warn_when_hook_carries_wrong_sentinel_key(self, fake_home, tmp_path):
        project = tmp_path / 'project'
        project.mkdir()
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        stop_hook.write_text(
            '// _daecore_owned: claude.hooks.session-start-banner@1\n'
            "'use strict';\nconsole.log('wrong owner');\n",
            encoding='utf-8',
        )
        _finding_10 = _doctor_check_setup_sentinel_orphans(project)
        _name, status, msg = _finding_10.name, _finding_10.status, _finding_10.message
        assert status == 'WARN'
        assert 'expected claude.hooks.stop-write-nudge' in msg

    def test_warn_when_hook_carries_malformed_sentinel(self, fake_home, tmp_path):
        project = tmp_path / 'project'
        project.mkdir()
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        stop_hook.write_text(
            '// _daecore_owned: bad@key@1\n'
            "'use strict';\nconsole.log('malformed');\n",
            encoding='utf-8',
        )
        _finding_11 = _doctor_check_setup_sentinel_orphans(project)
        _name, status, msg = _finding_11.name, _finding_11.status, _finding_11.message
        assert status == 'WARN'
        assert 'stop-daecore-write-nudge.js' in msg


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
    ) -> None:
        timestamp = '2026-07-22T12:00:00.000000Z'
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
        target.write_text(json.dumps(receipt.as_mapping()) + '\n', encoding='utf-8')

    def test_skip_without_installed_v3_hook(self, fake_home, tmp_path):
        finding = _doctor_check_setup_context_binding(tmp_path)
        assert finding.status == 'SKIP'

    def test_warn_when_installed_hook_has_no_receipt(self, fake_home, tmp_path):
        self._install_hook(fake_home)
        finding = _doctor_check_setup_context_binding(tmp_path)
        assert finding.status == 'WARN'
        assert 'no validated receipts' in finding.message

    def test_warn_when_installed_hook_is_not_v3(self, fake_home, tmp_path):
        target = (
            fake_home / '.claude' / 'hooks' / 'session'
            / 'session-daecore-first-banner.js'
        )
        target.parent.mkdir(parents=True)
        target.write_text("console.log('old banner');\n", encoding='utf-8')
        finding = _doctor_check_setup_context_binding(tmp_path)
        assert finding.status == 'WARN'
        assert 'does not invoke' in finding.message

    def test_ok_after_validated_handoff(self, fake_home, tmp_path):
        self._install_hook(fake_home)
        self._write_receipt(fake_home)
        finding = _doctor_check_setup_context_binding(tmp_path)
        assert finding.status == 'OK'
        assert 'latest handoff succeeded' in finding.message

    def test_warn_when_latest_receipt_is_degraded(self, fake_home, tmp_path):
        self._install_hook(fake_home)
        self._write_receipt(fake_home, degraded=True)
        finding = _doctor_check_setup_context_binding(tmp_path)
        assert finding.status == 'WARN'
        assert 'latest receipt degraded' in finding.message


class SchemaVersionTests:
    def test_skip_when_store_absent(self, fake_home):
        _finding_y1 = _doctor_check_setup_schema_version(_Cfg())
        _name, status, _msg = _finding_y1.name, _finding_y1.status, _finding_y1.message
        assert status == 'SKIP'

    def test_ok_on_current_schema(self, fake_home):
        records = fake_home / '.daecore' / 'memory' / 'records.jsonl'
        records.parent.mkdir(parents=True)
        records.write_text(
            json.dumps({'id': 'x', 'content': 'y', 'schema_version': MEMORY_SCHEMA_VERSION}) + '\n',
            encoding='utf-8',
        )
        _finding_y2 = _doctor_check_setup_schema_version(_Cfg())
        _name, status, msg = _finding_y2.name, _finding_y2.status, _finding_y2.message
        assert status == 'OK'
        assert f'schema_version={MEMORY_SCHEMA_VERSION}' in msg

    def test_fail_on_newer_schema(self, fake_home):
        """Refuse — runtime cannot read a store from a newer Daecore version."""
        records = fake_home / '.daecore' / 'memory' / 'records.jsonl'
        records.parent.mkdir(parents=True)
        future_version = MEMORY_SCHEMA_VERSION + 1
        records.write_text(
            json.dumps({'id': 'x', 'content': 'y', 'schema_version': future_version}) + '\n',
            encoding='utf-8',
        )
        _finding_y3 = _doctor_check_setup_schema_version(_Cfg())
        _name, status, msg = _finding_y3.name, _finding_y3.status, _finding_y3.message
        assert status == 'FAIL'
        assert 'newer than this runtime supports' in msg

    def test_warn_on_missing_schema_field(self, fake_home):
        records = fake_home / '.daecore' / 'memory' / 'records.jsonl'
        records.parent.mkdir(parents=True)
        records.write_text(
            json.dumps({'id': 'x', 'content': 'y'}) + '\n',
            encoding='utf-8',
        )
        _finding_y4 = _doctor_check_setup_schema_version(_Cfg())
        _name, status, msg = _finding_y4.name, _finding_y4.status, _finding_y4.message
        assert status == 'WARN'
        assert 'no schema_version field' in msg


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
        finding = _doctor_check_setup_template_drift(tmp_path)
        assert finding.status == 'WARN'
        assert 'config.toml' in finding.message
        assert '.claude.json' not in finding.message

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
        finding = _doctor_check_setup_template_drift(tmp_path)
        # A MISSING daecore entry (MERGE_KEYS, not CUSTOMIZED) is real → not exempt.
        assert finding.status == 'WARN'
        assert '.claude.json' in finding.message

    def test_detected_but_unowned_host_is_out_of_scope(
        self, monkeypatch, tmp_path,
    ):
        """Detection proves availability, not consent or Daecore ownership."""
        from daecore.setup.merge import MergeAction

        self._patch_plan(monkeypatch, [
            self._plan('cursor', '.cursor/rules/daecore.mdc', MergeAction.CREATE),
        ])

        finding = _doctor_check_setup_template_drift(tmp_path)

        assert finding.status == 'OK'
        assert 'all installed host templates are current' in finding.message
