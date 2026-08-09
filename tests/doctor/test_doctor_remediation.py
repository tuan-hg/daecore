"""SafetyTier classifier and remediation dispatcher tests.

Covers:
  - every registered check declares a valid SafetyTier
  - dispatch routes by tier (AUTO runs fn, PROMPT requires --yes, INTERACTIVE writes sidecar)
  - unknown check names default to UNFIXABLE
  - OK-status checks return noop without invoking the remediation fn
  - dry_run path returns 'fixed' without touching disk
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.remediation import (  # noqa: E402
    REMEDIATION_REGISTRY,
    RemediationContext,
    RemediationEntry,
    SafetyTier,
    _apply_gpu_runtime_plan,
    _remediate_setup_drift,
    _remediate_setup_sentinel_orphans,
    _remediate_warm_reranker,
    classify,
    dispatch,
)


@pytest.fixture
def fake_home(monkeypatch, tmp_path):
    home = tmp_path / '_home'
    home.mkdir()
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: home))
    return home


class RegistryShapeTests:
    def test_every_registered_doctor_check_has_remediation_contract(self):
        from daecore.doctor import checks

        real_check_names = {
            name
            for name, _fn, _arg_kind in checks.CHECK_REGISTRY
            if not name.startswith('__')
        }
        missing = real_check_names - set(REMEDIATION_REGISTRY)

        assert not missing, f'doctor checks missing remediation/action contract: {sorted(missing)}'

    def test_unfixable_doctor_contracts_have_actionable_rationale(self):
        from daecore.doctor import checks

        for name, _fn, _arg_kind in checks.CHECK_REGISTRY:
            entry = REMEDIATION_REGISTRY[name]
            if entry.tier != SafetyTier.UNFIXABLE:
                continue
            assert entry.description, name
            assert entry.description != 'no remediation registered', name
            assert any(
                token in entry.description.lower()
                for token in ('run ', 'install ', 'set ', 'review ', 'inspect ', 'reconnect ', 'operator')
            ), name

    def test_every_entry_has_valid_tier(self):
        for name, entry in REMEDIATION_REGISTRY.items():
            assert isinstance(entry, RemediationEntry), name
            assert isinstance(entry.tier, SafetyTier), name
            assert entry.description, name
            # Interactive rows never auto-apply. GPU freezes a concrete
            # provider plan before approval, then uses the one plan applier.
            if entry.tier != SafetyTier.INTERACTIVE and name != 'gpu':
                assert entry.fn is not None, name

    def test_interactive_entry_carries_none_fn(self):
        entry = REMEDIATION_REGISTRY['__interactive_smoke__']
        assert entry.tier == SafetyTier.INTERACTIVE
        assert entry.fn is None
        assert 'INTERACTIVE' in entry.description or 'auto-apply' in entry.description

    def test_unknown_check_classifies_as_unfixable(self):
        entry = classify('not-a-real-check')
        assert entry.tier == SafetyTier.UNFIXABLE
        assert entry.fn is not None

    def test_known_checks_have_expected_tier_breakdown(self):
        assert classify('setup-split-scope').tier == SafetyTier.AUTO
        assert classify('setup-sentinel-orphans').tier == SafetyTier.AUTO
        assert classify('setup-schema-version').tier == SafetyTier.UNFIXABLE
        assert classify('reranker').tier == SafetyTier.PROMPT
        assert classify('gpu').tier == SafetyTier.PROMPT
        assert classify('live-reindex').tier == SafetyTier.UNFIXABLE
        assert classify('event-log-errors').tier == SafetyTier.UNFIXABLE
        # MCP-wiring checks
        assert classify('daemon-pidfile').tier == SafetyTier.AUTO
        assert classify('mcp-json-paths').tier == SafetyTier.PROMPT
        assert classify('mcp-json-template-hash').tier == SafetyTier.PROMPT
        # A missing relay can live inside customized settings. A broad automatic
        # setup pass cannot safely select that one edit, so Doctor must surface
        # the interactive refresh path instead of claiming it repaired the host.
        assert classify('salience-relay').tier == SafetyTier.UNFIXABLE
        assert classify('setup-template-drift').tier == SafetyTier.PROMPT
        assert classify('setup-template-drift').fn is _remediate_setup_drift

    def test_fixable_setup_remediations_route_through_sentinel_scoped_engines(self):
        setup_auto = {
            name: entry
            for name, entry in REMEDIATION_REGISTRY.items()
            if name.startswith('setup-') and entry.tier == SafetyTier.AUTO
        }

        assert set(setup_auto) == {
            'setup-split-scope',
            'setup-sentinel-orphans',
        }
        assert {entry.fn for entry in setup_auto.values()} <= {
            _remediate_setup_drift,
            _remediate_setup_sentinel_orphans,
        }


class DispatcherTests:
    def test_ok_status_returns_noop_without_running_fn(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path, dry_run=True)
        outcome = dispatch('setup-split-scope', 'OK', ctx=ctx)
        assert outcome.status == 'noop'

    def test_auto_tier_runs_in_dry_run(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path, dry_run=True)
        outcome = dispatch('setup-split-scope', 'WARN', ctx=ctx)
        # dry_run path returns the fixed status without exposing hidden cleanup flags.
        assert outcome.status == 'fixed'
        assert 'dry-run' in outcome.detail
        assert '--migrate' not in outcome.detail

    def test_prompt_tier_refuses_without_yes(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path, dry_run=False, yes=False)
        outcome = dispatch('reranker', 'WARN', ctx=ctx)
        assert outcome.status == 'prompt-required'
        assert '--yes' in outcome.detail

    def test_prompt_tier_runs_with_yes_in_dry_run(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path, dry_run=True, yes=True)
        outcome = dispatch('reranker', 'WARN', ctx=ctx)
        assert outcome.status == 'fixed'

    def test_unfixable_tier_returns_skipped(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path)
        outcome = dispatch('live-reindex', 'WARN', ctx=ctx)
        assert outcome.status == 'skipped'
        assert 'operator action' in outcome.detail.lower()
        assert 'watchdog' in outcome.detail.lower()

    def test_unknown_check_returns_skipped(self, tmp_path):
        ctx = RemediationContext(project_root=tmp_path)
        outcome = dispatch('mystery-check', 'WARN', ctx=ctx)
        assert outcome.status == 'skipped'


class SetupDriftRemediationTests:
    def test_setup_drift_applies_only_safe_non_customized_setup_actions(
        self, monkeypatch, tmp_path,
    ):
        from daecore.setup import cli as setup_cli

        frozen_plan = object()
        applied = []
        monkeypatch.setattr(
            'daecore.doctor.remediation.setup_drift._resolve_setup_plan',
            lambda _ctx: frozen_plan,
        )
        monkeypatch.setattr(
            setup_cli,
            'apply_setup_plan',
            lambda plan: applied.append(plan) or 0,
        )

        outcome = _remediate_setup_drift(RemediationContext(project_root=tmp_path))

        assert outcome.status == 'fixed'
        assert outcome.detail == 'setup re-render succeeded'
        assert applied == [frozen_plan]

    def test_setup_drift_reports_nonzero_setup_exit(self, monkeypatch, tmp_path):
        from daecore.setup import cli as setup_cli

        frozen_plan = object()
        monkeypatch.setattr(
            'daecore.doctor.remediation.setup_drift._resolve_setup_plan',
            lambda _ctx: frozen_plan,
        )
        monkeypatch.setattr(setup_cli, 'apply_setup_plan', lambda plan: 17)

        outcome = _remediate_setup_drift(RemediationContext(project_root=tmp_path))

        assert outcome.status == 'error'
        assert outcome.detail == 'setup re-render exited with code 17'


class SetupSentinelOrphanRemediationTests:
    @staticmethod
    def _write_retired_stop_hook(path: Path) -> None:
        from daecore.sentinel import SentinelKey, render_owned_block

        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        assert key is not None
        path.parent.mkdir(parents=True)
        path.write_text(
            render_owned_block(
                key,
                '1',
                "'use strict';\nconsole.log('retired');\n",
                comment_prefix='//',
            ),
            encoding='utf-8',
        )

    def test_dry_run_reports_backup_and_setup(self, fake_home, monkeypatch, tmp_path):
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        stop_hook.write_text(
            "#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n",
            encoding='utf-8',
        )

        outcome = _remediate_setup_sentinel_orphans(
            RemediationContext(project_root=tmp_path, dry_run=True),
        )

        assert outcome.status == 'fixed'
        assert 'would back up 1 orphan hook file' in outcome.detail
        assert stop_hook.exists()

    def test_backups_orphan_then_reruns_setup(self, fake_home, monkeypatch, tmp_path):
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        stop_hook.write_text(
            "#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n",
            encoding='utf-8',
        )
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')

        outcome = _remediate_setup_sentinel_orphans(RemediationContext(project_root=tmp_path))

        assert outcome.status == 'fixed'
        assert 'backed up 1 orphan hook file' in outcome.detail
        assert not stop_hook.exists()
        backup = stop_hook.with_name(stop_hook.name + '.daecore-orphan-backup')
        assert backup.read_text(encoding='utf-8').startswith('#!/usr/bin/env node')

    def test_backups_valid_retired_sentinel_then_reruns_setup(
        self, fake_home, monkeypatch, tmp_path,
    ):
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        self._write_retired_stop_hook(stop_hook)
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')

        outcome = _remediate_setup_sentinel_orphans(
            RemediationContext(project_root=tmp_path),
        )

        assert outcome.status == 'fixed'
        assert 'backed up 1 orphan hook file' in outcome.detail
        assert not stop_hook.exists()
        backup = stop_hook.with_name(stop_hook.name + '.daecore-orphan-backup')
        assert "console.log('retired')" in backup.read_text(encoding='utf-8')

    def test_blocks_modified_retired_sentinel(self, fake_home, tmp_path):
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        self._write_retired_stop_hook(stop_hook)
        stop_hook.write_text(
            stop_hook.read_text(encoding='utf-8').replace('retired', 'modified'),
            encoding='utf-8',
        )

        outcome = _remediate_setup_sentinel_orphans(
            RemediationContext(project_root=tmp_path),
        )

        assert outcome.status == 'prompt-required'
        assert 'content_hash_mismatch' in outcome.detail
        assert stop_hook.exists()

    def test_restores_orphan_when_setup_fails(self, fake_home, monkeypatch, tmp_path):
        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        original = "#!/usr/bin/env node\n'use strict';\nconsole.log('legacy');\n"
        stop_hook.write_text(original, encoding='utf-8')
        monkeypatch.setenv('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '1')
        monkeypatch.setattr('daecore.setup.cli.apply_setup_plan', lambda _plan: 7)

        outcome = _remediate_setup_sentinel_orphans(RemediationContext(project_root=tmp_path))

        assert outcome.status == 'error'
        assert 'setup re-render exited with code 7' in outcome.detail
        assert stop_hook.read_text(encoding='utf-8') == original
        assert stop_hook.with_name(
            stop_hook.name + '.daecore-orphan-backup',
        ).read_text(encoding='utf-8') == original

    def test_blocks_wrong_owner_without_running_setup(self, fake_home, monkeypatch, tmp_path):
        from daecore.setup import cli as setup_cli

        stop_hook = fake_home / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js'
        stop_hook.parent.mkdir(parents=True)
        stop_hook.write_text(
            '// _daecore_owned: claude.hooks.session-start-banner@1\n'
            "'use strict';\n",
            encoding='utf-8',
        )
        calls: list[list[str]] = []
        monkeypatch.setattr(setup_cli, 'main', lambda argv: calls.append(argv) or 0)

        outcome = _remediate_setup_sentinel_orphans(RemediationContext(project_root=tmp_path))

        assert outcome.status == 'prompt-required'
        assert 'expected claude.hooks.stop-write-nudge' in outcome.detail
        assert calls == []


class WarmRerankerRemediationTests:
    def test_warm_reranker_passes_loaded_config_to_warm_models(
        self,
        monkeypatch,
        tmp_path,
    ):
        from daecore.inference import warm

        config = object()
        calls: list[object] = []

        def fake_warm_models(received_config):
            calls.append(received_config)

        monkeypatch.setattr(warm, 'warm_models', fake_warm_models)
        from daecore.doctor.signals import DoctorFinding
        monkeypatch.setattr(
            'daecore.doctor.checks._check_reranker_cache',
            lambda _config: DoctorFinding('reranker', 'OK', 'cached'),
        )

        outcome = _remediate_warm_reranker(
            RemediationContext(project_root=tmp_path, config=config),
        )

        assert outcome.status == 'fixed'
        assert outcome.detail == 'reranker bundle refreshed'
        assert calls == [config]

    def test_warm_reranker_reports_post_warm_cache_miss(self, monkeypatch, tmp_path):
        from daecore.inference import warm

        monkeypatch.setattr(warm, 'warm_models', lambda _config: None)
        from daecore.doctor.signals import DoctorFinding
        monkeypatch.setattr(
            'daecore.doctor.checks._check_reranker_cache',
            lambda _config: DoctorFinding('reranker', 'WARN', 'cache miss'),
        )

        outcome = _remediate_warm_reranker(
            RemediationContext(project_root=tmp_path, config=object()),
        )

        assert outcome.status == 'error'
        assert 'still WARN' in outcome.detail

    def test_warm_reranker_reports_warm_failure(self, monkeypatch, tmp_path):
        from daecore.inference import warm

        def fake_warm_models(_config):
            raise RuntimeError('cache unavailable')

        monkeypatch.setattr(warm, 'warm_models', fake_warm_models)

        outcome = _remediate_warm_reranker(
            RemediationContext(project_root=tmp_path, config=object()),
        )

        assert outcome.status == 'error'
        assert outcome.detail == 'warm failed: cache unavailable'


class GpuRuntimeRemediationTests:
    def test_resolved_gpu_noop_preserves_working_directml(self, monkeypatch, tmp_path):
        from daecore.doctor.remediation import (
            RemediationContext,
            apply_resolved_remediation,
            resolve_remediation,
        )
        from daecore.inference.accelerator import AcceleratorStatus

        monkeypatch.setattr(
            'daecore.doctor.remediation.detect_accelerator_status',
            lambda: AcceleratorStatus(
                providers=('DmlExecutionProvider', 'CPUExecutionProvider'),
                gpu_hardware_detected=True,
                gpu_hardware_detail='NVIDIA GeForce RTX 3060 Ti',
                platform='win32',
            ),
        )

        ctx = RemediationContext(project_root=tmp_path, dry_run=True, yes=True)
        plan = resolve_remediation('gpu', 'WARN', ctx=ctx)
        assert plan.kind == 'gpu'
        assert plan.payload[1] is None

        outcome = apply_resolved_remediation(plan, ctx=ctx)

        assert outcome.status == 'noop'
        assert 'DmlExecutionProvider' in outcome.detail

    @staticmethod
    def _nvidia_cpu_status(monkeypatch):
        from daecore.inference.accelerator import AcceleratorStatus

        monkeypatch.setattr(
            'daecore.doctor.remediation.detect_accelerator_status',
            lambda: AcceleratorStatus(
                providers=('CPUExecutionProvider',),
                gpu_hardware_detected=True,
                gpu_hardware_detail='NVIDIA GeForce RTX 3060 Ti',
                platform='win32',
            ),
        )

    @staticmethod
    def _record_promotion(monkeypatch, *, returncode=0, raises=None):
        calls: list[list[str]] = []

        def fake_run(cmd, **_kwargs):
            calls.append(cmd)
            if raises is not None:
                raise raises

            class Result:
                pass

            Result.returncode = returncode
            return Result()

        monkeypatch.setattr(
            'daecore.doctor.remediation.runtime.subprocess.run', fake_run,
        )
        return calls

    @staticmethod
    def _cuda_plan():
        from daecore.inference.accelerator import runtime_install_plan

        return runtime_install_plan('cuda')

    def test_gpu_runtime_promotes_via_update_accelerator(
        self, monkeypatch, tmp_path,
    ):
        self._nvidia_cpu_status(monkeypatch)
        calls = self._record_promotion(monkeypatch, returncode=0)

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            self._cuda_plan(),
        )

        assert outcome.status == 'fixed'
        assert 'promotion' in outcome.detail
        (command,) = calls
        assert command[:3] == [sys.executable, '-m', 'daecore']
        assert command[-3:] == ['update', '--accelerator', 'cuda']

    def test_visible_provider_still_runs_the_fixed_runtime_gate(
        self, monkeypatch, tmp_path,
    ):
        from daecore.inference.accelerator import (
            AcceleratorStatus,
            runtime_install_plan,
        )

        status = AcceleratorStatus(
            providers=('DmlExecutionProvider', 'CPUExecutionProvider'),
            gpu_hardware_detected=True,
            gpu_hardware_detail='AMD Radeon RX 6800',
            platform='win32',
        )
        calls = self._record_promotion(monkeypatch, returncode=0)

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            runtime_install_plan('dml'),
            status=status,
        )

        assert outcome.status == 'fixed'
        assert calls[0][-3:] == ['update', '--accelerator', 'dml']

    def test_promotion_drift_exit_still_counts_as_switched(
        self, monkeypatch, tmp_path,
    ):
        self._nvidia_cpu_status(monkeypatch)
        self._record_promotion(monkeypatch, returncode=3)

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            self._cuda_plan(),
        )

        assert outcome.status == 'fixed'

    def test_failed_promotion_reports_error_and_leaves_runtime_untouched(
        self, monkeypatch, tmp_path,
    ):
        self._nvidia_cpu_status(monkeypatch)
        self._record_promotion(monkeypatch, returncode=1)

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            self._cuda_plan(),
        )

        assert outcome.status == 'error'
        assert 'exited 1' in outcome.detail

    def test_promotion_launch_failure_is_an_error(self, monkeypatch, tmp_path):
        self._nvidia_cpu_status(monkeypatch)
        self._record_promotion(monkeypatch, raises=OSError('spawn failed'))

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            self._cuda_plan(),
        )

        assert outcome.status == 'error'
        assert 'failed to run' in outcome.detail

    def test_hardware_gone_at_apply_time_skips(self, monkeypatch, tmp_path):
        from daecore.inference.accelerator import (
            AcceleratorStatus,
            runtime_install_plan,
        )

        status = AcceleratorStatus(
            providers=('CPUExecutionProvider',),
            gpu_hardware_detected=False,
            gpu_hardware_detail=None,
            platform='win32',
        )
        plan = runtime_install_plan('cuda')

        outcome = _apply_gpu_runtime_plan(
            RemediationContext(project_root=tmp_path, yes=True),
            plan,
            status=status,
        )

        assert outcome.status == 'skipped'
        assert 'no longer applicable' in outcome.detail


class SafetyTierEnumTests:
    def test_tier_values_stable(self):
        assert SafetyTier.AUTO.value == 'auto'
        assert SafetyTier.PROMPT.value == 'prompt'
        assert SafetyTier.INTERACTIVE.value == 'interactive'
        assert SafetyTier.UNFIXABLE.value == 'unfixable'


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _ambient_operation_authority(doctor_fix_authority):
    """Run every test in this module under the registered doctor-fix
    capability; direct check/remediation calls reach guarded writers that
    refuse without an admitted operation."""
    yield
