"""Coverage for the ACTIVATION-tier doctor checks.

  - ``_check_salience_relay``       — configured-but-unwired UserPromptSubmit relay
  - ``_check_reconciler_readback``  — reads reconciler_state.json, maps BREACH/DRIFT
  - ``_check_mcp_json_template_hash`` — host configured, no .mcp.json is a
    healthy user-scope-wired state, NOT an activation gap (regression
    coverage for the retired false-positive)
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
    _check_mcp_json_template_hash,
    _check_reconciler_readback,
    _check_salience_relay,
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
        # DRIFT_DETECTED is advisory (WARN), NOT exit-1 ACTIVATION. The id
        # must be a REGISTERED reconciler: rows from ids the registry no
        # longer holds are stale bookkeeping and are excluded entirely.
        self._write_snapshot(tmp_path, {
            'EventSchemaReconciler': {'state': 'DRIFT_DETECTED'},
            'DoctorSignalReconciler': {'state': 'IN_SYNC'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'WARN'
        assert 'DRIFT_DETECTED' in finding.message
        assert 'EventSchemaReconciler' in finding.message

    def test_retired_id_in_a_pre_upgrade_snapshot_is_not_an_activation(self, tmp_path):
        # A snapshot written by a previous build can carry a reconciler this
        # build no longer registers (e.g. the retired feedback-consumption
        # stub). Its NOT_OBSERVING must not become an exit-1 ACTIVATION
        # naming a component `report inspect reconcilers` cannot explain —
        # the next daemon iteration rewrites the snapshot without it.
        self._write_snapshot(tmp_path, {
            'EventSchemaReconciler': {'state': 'IN_SYNC'},
            'EncryptionReconciler': {'state': 'IN_SYNC'},
            'BiTemporalSkewReconciler': {'state': 'IN_SYNC'},
            'DoctorSignalReconciler': {'state': 'IN_SYNC'},
            'ChainIntegrityReconciler': {'state': 'IN_SYNC'},
            'AnchorFreshnessReconciler': {'state': 'NOT_OBSERVING'},
            'FeedbackConsumptionReconciler': {'state': 'NOT_OBSERVING'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'OK'
        assert 'FeedbackConsumptionReconciler' not in finding.message
        assert '5 reconciler(s) IN_SYNC' in finding.message

    def test_retired_id_drift_is_stale_bookkeeping_not_a_warn(self, tmp_path):
        self._write_snapshot(tmp_path, {
            'FeedbackConsumptionReconciler': {'state': 'DRIFT_DETECTED'},
            'ChainIntegrityReconciler': {'state': 'IN_SYNC'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'OK'

    def test_retired_id_breach_still_surfaces_loud(self, tmp_path):
        # A persisted breach claim does not stop mattering because its
        # reporter was retired or renamed between builds.
        self._write_snapshot(tmp_path, {
            'FeedbackConsumptionReconciler': {'state': 'BREACH_SIGNAL'},
            'ChainIntegrityReconciler': {'state': 'IN_SYNC'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'ACTIVATION'
        assert 'FeedbackConsumptionReconciler' in finding.message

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
        # The anchor-freshness stub awaits its native phase: its NOT_OBSERVING
        # is positive typed inapplicability, so with nothing else registered the
        # whole reconciler surface is SKIP (not applicable), never a loud gate.
        self._write_snapshot(tmp_path, {
            'AnchorFreshnessReconciler': {'state': 'NOT_OBSERVING'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'SKIP'

    def test_unwired_doctor_signal_is_not_yet_applicable(self, tmp_path):
        # DoctorSignalReconciler deliberately has no trustworthy supplier yet.
        # Its honest NOT_OBSERVING state is therefore typed inapplicability,
        # not a permanent operator-facing activation on every healthy install.
        self._write_snapshot(tmp_path, {
            'DoctorSignalReconciler': {'state': 'NOT_OBSERVING'},
            'ChainIntegrityReconciler': {'state': 'IN_SYNC'},
        })
        finding = _check_reconciler_readback(self._cfg(tmp_path))
        assert finding.status == 'OK'
        assert 'not observing' in finding.message.lower()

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


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Admit guarded doctor repair helpers reached by direct check calls."""
    yield
