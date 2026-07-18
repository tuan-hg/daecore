"""Coverage for the ACTIVATION-tier doctor checks.

  - ``_check_salience_relay``       — configured-but-unwired UserPromptSubmit relay
  - ``_check_reconciler_readback``  — reads reconciler_state.json, maps BREACH/DRIFT
  - ``_check_mcp_json_template_hash`` — host configured, no .mcp.json is a
    healthy user-scope-wired state, NOT an activation gap (regression
    coverage for the retired false-positive)
  - ``_check_content_rekey_pending`` — store on a stale legacy memory id (unmigrated)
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

from daecore.doctor.checks import (  # noqa: E402
    _check_content_rekey_integrity,
    _check_content_rekey_pending,
    _check_mcp_json_template_hash,
    _check_reconciler_readback,
    _check_salience_relay,
)
from daecore.doctor.three_state import partition_findings  # noqa: E402

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


def _salience_cfg(enabled: bool = True) -> SimpleNamespace:
    return SimpleNamespace(salience=SimpleNamespace(enabled=enabled))


class TestSalienceRelay:
    # The project host is the doctor-resolved project_root passed to the check,
    # not the process cwd — so these pass it explicitly rather than chdir'ing.
    def test_skip_when_salience_disabled(self, tmp_path):
        finding = _check_salience_relay(_salience_cfg(enabled=False), tmp_path)
        assert finding.name == 'salience-relay'
        assert finding.status == 'SKIP'

    def test_skip_when_no_host_configured(self, monkeypatch, tmp_path):
        # Both host roots point at dirs with no .claude -> no relay target.
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path / 'home'))
        finding = _check_salience_relay(_salience_cfg(), tmp_path)
        assert finding.status == 'SKIP'
        assert 'no Claude-Code host' in finding.message

    def test_activation_when_host_configured_but_relay_absent(self, monkeypatch, tmp_path):
        host = tmp_path / 'home'
        (host / '.claude').mkdir(parents=True)
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))
        # project root has no .claude
        finding = _check_salience_relay(_salience_cfg(), tmp_path)
        assert finding.status == 'ACTIVATION'
        assert 'relay' in finding.message.lower()
        assert 'daecore setup' in finding.message
        assert '--refresh-templates' in finding.message

    def test_ok_when_relay_wired(self, monkeypatch, tmp_path):
        host = tmp_path / 'home'
        self._wire_relay(host / '.claude')
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))
        finding = _check_salience_relay(_salience_cfg(), tmp_path)
        assert finding.status == 'OK'

    def _wire_relay(self, claude: Path, *, owned: bool = True) -> None:
        (claude / 'hooks' / 'prompt').mkdir(parents=True)
        relay = claude / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
        relay.write_text('x', encoding='utf-8')
        entry = {
            'hooks': [{
                'type': 'command',
                'command': f'node "{relay}"',
                'timeout': 5,
            }],
        }
        if owned:
            entry['_daecore_owned'] = 'claude.hooks.user-prompt-salience@1'
        (claude / 'settings.json').write_text(
            json.dumps({'hooks': {'UserPromptSubmit': [entry]}}),
            encoding='utf-8',
        )

    def test_ok_when_relay_command_is_wired_without_ownership_metadata(
        self, monkeypatch, tmp_path,
    ):
        """Missing setup metadata is drift, not evidence that the hook is dead."""
        host = tmp_path / 'home'
        self._wire_relay(host / '.claude', owned=False)
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))

        finding = _check_salience_relay(_salience_cfg(), tmp_path)

        assert finding.status == 'OK', finding.message

    def test_activation_when_ownership_marker_has_no_relay_command(
        self, monkeypatch, tmp_path,
    ):
        """Ownership metadata alone cannot make UserPromptSubmit executable."""
        host = tmp_path / 'home'
        claude = host / '.claude'
        (claude / 'hooks' / 'prompt').mkdir(parents=True)
        (claude / 'hooks' / 'prompt' / 'prompt-salience-relay.js').write_text(
            'x', encoding='utf-8',
        )
        (claude / 'settings.json').write_text(
            json.dumps({'hooks': {'UserPromptSubmit': [{
                '_daecore_owned': 'claude.hooks.user-prompt-salience@1',
                'hooks': [{'type': 'command', 'command': 'node unrelated.js'}],
            }]}}),
            encoding='utf-8',
        )
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))

        finding = _check_salience_relay(_salience_cfg(), tmp_path)

        assert finding.status == 'ACTIVATION'

    def test_ok_when_project_registration_uses_template_variable(
        self, monkeypatch, tmp_path,
    ):
        host = tmp_path / 'home'
        project = tmp_path / 'proj'
        claude = project / '.claude'
        (claude / 'hooks' / 'prompt').mkdir(parents=True)
        (claude / 'hooks' / 'prompt' / 'prompt-salience-relay.js').write_text(
            'x', encoding='utf-8',
        )
        (claude / 'settings.json').write_text(
            json.dumps({'hooks': {'UserPromptSubmit': [{
                'hooks': [{
                    'type': 'command',
                    'command': (
                        'node "${CLAUDE_PROJECT_DIR}/.claude/hooks/prompt/'
                        'prompt-salience-relay.js"'
                    ),
                }],
            }]}}),
            encoding='utf-8',
        )
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))

        finding = _check_salience_relay(_salience_cfg(), project)

        assert finding.status == 'OK', finding.message

    @pytest.mark.parametrize('separator', ['=', ',', ';'])
    def test_ok_when_command_uses_shell_argument_separator(
        self, monkeypatch, tmp_path, separator,
    ):
        host = tmp_path / 'home'
        claude = host / '.claude'
        relay = claude / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
        relay.parent.mkdir(parents=True)
        relay.write_text('x', encoding='utf-8')
        (claude / 'settings.json').write_text(
            json.dumps({'hooks': {'UserPromptSubmit': [{
                'hooks': [{
                    'type': 'command',
                    'command': f'node --script{separator}{relay}',
                }],
            }]}}),
            encoding='utf-8',
        )
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))

        finding = _check_salience_relay(_salience_cfg(), tmp_path)

        assert finding.status == 'OK', finding.message

    def test_ok_when_user_registration_uses_home_relative_path(
        self, monkeypatch, tmp_path,
    ):
        host = tmp_path / 'home'
        claude = host / '.claude'
        relay = claude / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
        relay.parent.mkdir(parents=True)
        relay.write_text('x', encoding='utf-8')
        (claude / 'settings.json').write_text(
            json.dumps({'hooks': {'UserPromptSubmit': [{
                'hooks': [{
                    'type': 'command',
                    'command': 'node ~/.claude/hooks/prompt/prompt-salience-relay.js',
                }],
            }]}}),
            encoding='utf-8',
        )
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))

        finding = _check_salience_relay(_salience_cfg(), tmp_path)

        assert finding.status == 'OK', finding.message

    def test_activation_when_command_targets_backup_lookalike(
        self, monkeypatch, tmp_path,
    ):
        host = tmp_path / 'home'
        claude = host / '.claude'
        relay = claude / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
        relay.parent.mkdir(parents=True)
        relay.write_text('x', encoding='utf-8')
        (claude / 'settings.json').write_text(
            json.dumps({'hooks': {'UserPromptSubmit': [{
                'hooks': [{
                    'type': 'command',
                    'command': f'node {relay}.bak',
                }],
            }]}}),
            encoding='utf-8',
        )
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))

        finding = _check_salience_relay(_salience_cfg(), tmp_path)

        assert finding.status == 'ACTIVATION'

    def test_ok_when_both_hosts_present_but_only_user_wired(self, monkeypatch, tmp_path):
        # Realistic single-scope install: ~/.claude AND <project>/.claude both
        # exist (the common developer-machine layout), but install wires exactly
        # one host scope. A relay wired into at least one host reaches this
        # session, so the check must read OK (NOT ACTIVATION).
        host = tmp_path / 'home'
        self._wire_relay(host / '.claude')
        project = tmp_path / 'proj'
        (project / '.claude').mkdir(parents=True)  # project host present, unwired
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))
        finding = _check_salience_relay(_salience_cfg(), project)
        assert finding.status == 'OK', finding.message

    def test_ok_when_both_hosts_present_but_only_project_wired(self, monkeypatch, tmp_path):
        # Mirror image: only the project host carries the relay.
        host = tmp_path / 'home'
        (host / '.claude').mkdir(parents=True)  # user host present, unwired
        project = tmp_path / 'proj'
        self._wire_relay(project / '.claude')
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))
        finding = _check_salience_relay(_salience_cfg(), project)
        assert finding.status == 'OK', finding.message

    def test_activation_when_both_hosts_present_and_neither_wired(self, monkeypatch, tmp_path):
        # Only when EVERY configured host is unwired is firing genuinely dead.
        host = tmp_path / 'home'
        (host / '.claude').mkdir(parents=True)
        project = tmp_path / 'proj'
        (project / '.claude').mkdir(parents=True)
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))
        finding = _check_salience_relay(_salience_cfg(), project)
        assert finding.status == 'ACTIVATION'

    def test_activation_when_script_present_but_unregistered(self, monkeypatch, tmp_path):
        # Script on disk but no settings.json registration -> still inactive.
        host = tmp_path / 'home'
        claude = host / '.claude'
        (claude / 'hooks' / 'prompt').mkdir(parents=True)
        (claude / 'hooks' / 'prompt' / 'prompt-salience-relay.js').write_text('x', encoding='utf-8')
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))
        finding = _check_salience_relay(_salience_cfg(), tmp_path)
        assert finding.status == 'ACTIVATION'

    def test_verdict_follows_project_root_not_cwd(self, monkeypatch, tmp_path):
        # Regression: the check reads the doctor-resolved project_root, not the
        # process cwd, so the verdict is stable across runs from different
        # directories. Here cwd carries a wired relay but the resolved
        # project_root (and ~/.claude) do not -> SKIP must win regardless of cwd.
        host = tmp_path / 'home'  # user host absent
        cwd_with_relay = tmp_path / 'cwd'
        self._wire_relay(cwd_with_relay / '.claude')
        monkeypatch.setattr(Path, 'home', classmethod(lambda cls: host))
        monkeypatch.chdir(cwd_with_relay)  # cwd HAS a wired .claude...
        project_root = tmp_path / 'elsewhere'  # ...but the resolved root does not
        finding = _check_salience_relay(_salience_cfg(), project_root)
        assert finding.status == 'SKIP'


class TestReconcilerReadback:
    def _cfg(self, home: Path) -> SimpleNamespace:
        return SimpleNamespace(memory_root=home / 'memory')

    def _write_snapshot(self, home: Path, reconcilers: dict) -> None:
        archon = home / '.archon'
        archon.mkdir(parents=True, exist_ok=True)
        (archon / 'reconciler_state.json').write_text(
            json.dumps({'snapshot_at': 'now', 'reconcilers': reconcilers}),
            encoding='utf-8',
        )

    def test_skip_when_no_snapshot(self, tmp_path):
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.name == 'reconciler-readback'
        assert finding.status == 'SKIP'

    def test_ok_when_all_in_sync(self, tmp_path):
        self._write_snapshot(tmp_path, {
            'ChainIntegrityReconciler': {'state': 'IN_SYNC'},
            'DoctorSignalReconciler': {'state': 'IN_SYNC'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'OK'

    def test_warn_on_drift(self, tmp_path):
        # DRIFT_DETECTED is advisory (WARN), NOT exit-1 ACTIVATION.
        self._write_snapshot(tmp_path, {
            'SomeReconciler': {'state': 'DRIFT_DETECTED'},
            'Other': {'state': 'IN_SYNC'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'WARN'
        assert 'DRIFT_DETECTED' in finding.message
        assert 'SomeReconciler' in finding.message

    def test_activation_on_breach(self, tmp_path):
        # BREACH_SIGNAL is loud (ACTIVATION) and outranks drift.
        self._write_snapshot(tmp_path, {
            'ChainIntegrityReconciler': {'state': 'BREACH_SIGNAL'},
            'SomeReconciler': {'state': 'DRIFT_DETECTED'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'ACTIVATION'
        assert 'BREACH_SIGNAL' in finding.message
        assert 'ChainIntegrityReconciler' in finding.message

    def test_activation_on_repair_blocked_external(self, tmp_path):
        # REPAIR_BLOCKED_EXTERNAL is in _DOCTOR_VISIBLE_STATES alongside
        # BREACH_SIGNAL: a self-repair blocked on an external dependency needs
        # operator action and must surface loud (ACTIVATION), never read as a
        # green IN_SYNC line. Driven off _DOCTOR_VISIBLE_STATES so a future
        # doctor-visible state cannot regress to OK.
        self._write_snapshot(tmp_path, {
            'EncryptionReconciler': {'state': 'REPAIR_BLOCKED_EXTERNAL'},
            'Other': {'state': 'IN_SYNC'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'ACTIVATION'
        assert 'EncryptionReconciler' in finding.message

    def test_warn_on_malformed_snapshot(self, tmp_path):
        archon = tmp_path / '.archon'
        archon.mkdir(parents=True)
        (archon / 'reconciler_state.json').write_text('{not json', encoding='utf-8')
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'WARN'

    def test_activation_when_applicable_reconciler_not_observing(self, tmp_path):
        # An applicable-or-unknown expected monitor with no observation is a loud
        # ACTIVATION — it must NEVER read as a green IN_SYNC. This is the
        # green-without-observation regression NOT_OBSERVING exists to kill.
        # ChainIntegrityReconciler is applicable (not a stub, and wired in the
        # daemon), so its NOT_OBSERVING stays loud — unlike the unwired
        # Encryption / EventSchema monitors, whose NOT_OBSERVING routes to SKIP.
        self._write_snapshot(tmp_path, {
            'ChainIntegrityReconciler': {'state': 'NOT_OBSERVING'},
            'DoctorSignalReconciler': {'state': 'IN_SYNC'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'ACTIVATION'
        assert 'not observing' in finding.message.lower()
        assert 'ChainIntegrityReconciler' in finding.message

    def test_skip_when_all_reconcilers_not_observing_and_inapplicable(self, tmp_path):
        # The two stub reconcilers await their native phases: their NOT_OBSERVING
        # is positive typed inapplicability, so with nothing else registered the
        # whole reconciler surface is SKIP (not applicable), never a loud gate.
        self._write_snapshot(tmp_path, {
            'AnchorFreshnessReconciler': {'state': 'NOT_OBSERVING'},
            'FeedbackConsumptionReconciler': {'state': 'NOT_OBSERVING'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'SKIP'

    def test_ok_when_inapplicable_not_observing_alongside_in_sync(self, tmp_path):
        # A not-yet-applicable stub NOT_OBSERVING alongside a healthy applicable
        # reconciler reads OK (the applicable one is IN_SYNC); the message notes
        # the inapplicable one rather than hiding it.
        self._write_snapshot(tmp_path, {
            'AnchorFreshnessReconciler': {'state': 'NOT_OBSERVING'},
            'ChainIntegrityReconciler': {'state': 'IN_SYNC'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'OK'
        assert 'not observing' in finding.message.lower()


class TestMcpWiringActivation:
    def test_ok_when_host_configured_but_no_mcp_json(self, tmp_path):
        # A .claude/ host with no project .mcp.json is the NORMAL
        # user-scope-wired state (daecore setup wires the Claude MCP server
        # at USER scope by default; a project .mcp.json only exists under
        # --scope project), not an activation gap. This was previously a
        # false-positive ACTIVATION finding.
        (tmp_path / '.claude').mkdir()
        finding = _check_mcp_json_template_hash(tmp_path)
        assert finding.name == 'mcp-json-template-hash'
        assert finding.status == 'OK'
        assert 'user scope' in finding.message

    def test_ok_when_no_host_and_no_mcp_json(self, tmp_path):
        # Bare directory, no .claude host -> nothing to activate -> OK.
        finding = _check_mcp_json_template_hash(tmp_path)
        assert finding.status == 'OK'
        assert 'no .mcp.json' in finding.message


class TestContentRekeyPending:
    """``_check_content_rekey_pending`` detects an unmigrated (legacy-id) store.

    The check reuses the migration dry-run census, so the fixtures seed records
    via the backend directly (``remember`` would write content-only ids and
    never reproduce the stranded-legacy-id state). Fixture/tmp stores only;
    JsonlBackend, no ONNX classifier path.
    """

    def _record_with_id(self, store, content, rid, idx=0):
        from datetime import UTC, datetime, timedelta

        from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
        created = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
        rec = MemoryRecord(
            id=rid,
            content=content,
            tier=MemoryTier.LONG,
            state=MemoryState.ACTIVE,
            source='test',
            types=['trap'],
            created_at=created,
            updated_at=created,
            observed_at=created,
            last_activated_at=created,
            content_type='trap',
            epistemic_class='agent_authored',
            validation_status='unverified',
        )
        return rec

    def _seed(self, store, records):
        with store._locked():
            existing = store._backend._read_records()
            for r in records:
                existing[r.id] = r
            store._backend._write_records(existing)

    def test_activation_when_store_has_legacy_ids(self, tmp_path):
        # A record written under a stale legacy id (rid != content-only id) is an
        # unmigrated record: the check must surface ACTIVATION and the exact
        # remediation command, and route to the loud exit-1 activation band.
        from daecore.memory import MemoryStore
        store_dir = tmp_path / 'store'
        store = MemoryStore(store_dir)
        rec = self._record_with_id(store, 'a legacy-keyed insight body', 'mem_legacy_0001')
        self._seed(store, [rec])

        finding = _check_content_rekey_pending(store_dir)
        assert finding.name == 'content-rekey-pending'
        assert finding.status == 'ACTIVATION'
        assert 'daecore store rekey' in finding.message
        # Exit-gate fidelity: ACTIVATION findings land in the activation band,
        # which drives the doctor non-zero exit across all render paths.
        view = partition_findings([finding])
        assert len(view.activation) == 1
        assert not view.is_silent

    def test_ok_when_store_is_content_uniform(self, tmp_path):
        # A record whose on-disk id IS its content-only id is migrated -> OK.
        from daecore.memory import MemoryStore
        from daecore.memory.schema import memory_id
        store_dir = tmp_path / 'store'
        store = MemoryStore(store_dir)
        content = 'a content-uniform insight body'
        rec = self._record_with_id(store, content, memory_id(content))
        self._seed(store, [rec])

        finding = _check_content_rekey_pending(store_dir)
        assert finding.status == 'OK'
        assert partition_findings([finding]).is_silent

    def test_skip_when_store_missing(self, tmp_path):
        # No store on disk -> nothing to migrate -> SKIP (not OK, not crash).
        finding = _check_content_rekey_pending(tmp_path / 'absent')
        assert finding.name == 'content-rekey-pending'
        assert finding.status == 'SKIP'


class TestContentRekeyIntegrity:
    """``_check_content_rekey_integrity`` detects a store left mid-migration by a
    crashed content-rekey via the leftover crash-recovery journal -- the only
    reliable partial-migration signal. It deliberately does NOT scan for dangling
    record-id FKs: ``execute_due_forgets`` keeps a forgotten record's events
    (append-only audit trail), so dangling event FKs are a HEALTHY state. Fixture/
    tmp stores only; JsonlBackend."""

    def _record_with_id(self, content, rid, idx=0):
        from datetime import UTC, datetime, timedelta

        from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
        created = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC) + timedelta(minutes=idx)
        return MemoryRecord(
            id=rid,
            content=content,
            tier=MemoryTier.LONG,
            state=MemoryState.ACTIVE,
            source='test',
            types=['trap'],
            created_at=created,
            updated_at=created,
            observed_at=created,
            last_activated_at=created,
            content_type='trap',
            epistemic_class='agent_authored',
            validation_status='unverified',
        )

    def _seed(self, store, records):
        with store._locked():
            existing = store._backend._read_records()
            for r in records:
                existing[r.id] = r
            store._backend._write_records(existing)

    def test_activation_on_leftover_journal(self, tmp_path):
        # A leftover crash-recovery journal means a JSONL rekey was interrupted
        # between the multi-file replaces -- the partial-migration state the
        # pending census is BLIND to (records already content-uniform).
        from daecore.memory import MemoryStore
        from daecore.memory.schema import memory_id
        store_dir = tmp_path / 'store'
        store = MemoryStore(store_dir)
        content = 'journal-present body'
        rec = self._record_with_id(content, memory_id(content))
        self._seed(store, [rec])
        store._backend.rekey_journal_path.write_text('{}', encoding='utf-8')

        cfg = SimpleNamespace(memory_root=store.memory_dir)
        # The pending census reads OK (records are content-uniform) ...
        assert _check_content_rekey_pending(cfg).status == 'OK'
        # ... but integrity catches the interrupted migration loud.
        finding = _check_content_rekey_integrity(cfg)
        assert finding.name == 'content-rekey-integrity'
        assert finding.status == 'ACTIVATION'
        assert 'journal' in finding.message
        view = partition_findings([finding])
        assert len(view.activation) == 1
        assert not view.is_silent

    def test_ok_after_forget_leaves_dangling_event_fk(self, tmp_path):
        # The false-positive guard: a store built through NORMAL ops then forgets
        # a record. execute_due_forgets removes the record + its edges but KEEPS
        # its events (append-only audit trail), so an event now points at a gone
        # record id. That is a HEALTHY state -- the integrity check must read OK,
        # NOT flag a "partial content-rekey / restore backup" false alarm.
        from datetime import UTC, datetime

        from daecore.memory import MemoryStore
        from daecore.memory.forget import (
            ForgetSelector,
            execute_due_forgets,
            required_confirmation_phrase,
            schedule_forget,
        )
        store_dir = tmp_path / 'store'
        cfg = SimpleNamespace(
            memory_root=store_dir / 'home' / 'memory',
            repo_root=store_dir / 'project',
        )
        store = MemoryStore(cfg)
        now = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
        import daecore.workspace.registry as reg
        from daecore.workspace.registry import WorkspaceEntry, register_workspace
        _orig = reg.resolve_active_workspace
        reg.resolve_active_workspace = lambda: None
        try:
            register_workspace(WorkspaceEntry(
                workspace_id='ws-drop',
                display_name='drop-repo',
                root_path=str(tmp_path / 'drop-repo'),
            ))
            keep = _remember_typed(store, 'keeper insight body', ['trap'], now=now)
            drop = _remember_typed(
                store, 'to-be-forgotten insight body', ['trap'],
                workspace_id='ws-drop', now=now,
            )
        finally:
            reg.resolve_active_workspace = _orig
        # Coactivate so the keeper's events reference the dropped id too.
        from daecore.memory.schema import MemoryEvent, MemoryEventType
        with store._locked():
            store._backend._append_event_unlocked(MemoryEvent(
                record_id=keep.id,
                event_type=MemoryEventType.RECALLED,
                created_at=datetime(2026, 5, 1, 15, 0, 0, tzinfo=UTC),
                reason='coactivation event',
                coactivated_ids=[drop.id],
            ))

        # Schedule + execute an immediate forget of the dropped record.
        schedule_forget(
            cfg,
            ForgetSelector(workspace='ws-drop'),
            confirmation=required_confirmation_phrase(1),
            now=now,
            delay_hours=0,
        )
        execute_due_forgets(cfg, now=datetime(2030, 1, 1, tzinfo=UTC))

        # Dangling event FK now exists (forget kept the events) -- assert it.
        live_ids = {r.id for r in store.list_records(include_inactive=True)}
        assert drop.id not in live_ids
        ev_record_ids = {e.record_id for e in store.list_events()}
        ev_coact = {c for e in store.list_events() for c in e.coactivated_ids}
        assert drop.id in (ev_record_ids | ev_coact)  # the healthy dangler

        # The integrity check must NOT false-positive on this healthy store.
        finding = _check_content_rekey_integrity(cfg)
        assert finding.status == 'OK', finding.message
        assert partition_findings([finding]).is_silent

    def test_ok_when_store_is_intact(self, tmp_path):
        from daecore.memory import MemoryStore
        from daecore.memory.schema import memory_id
        store_dir = tmp_path / 'store'
        store = MemoryStore(store_dir)
        content = 'intact body'
        self._seed(store, [self._record_with_id(content, memory_id(content))])

        cfg = SimpleNamespace(memory_root=store.memory_dir)
        finding = _check_content_rekey_integrity(cfg)
        assert finding.status == 'OK'
        assert partition_findings([finding]).is_silent

    def test_skip_when_store_missing(self, tmp_path):
        finding = _check_content_rekey_integrity(
            SimpleNamespace(memory_root=tmp_path / 'absent' / 'memory')
        )
        assert finding.name == 'content-rekey-integrity'
        assert finding.status == 'SKIP'


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Run every test in this module under the registered doctor-fix
    capability; direct check/remediation calls reach guarded writers that
    refuse without an admitted operation."""
    yield
