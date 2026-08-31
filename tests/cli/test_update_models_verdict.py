"""Verdict honesty for a runtime transition's model-preparation step.

Model preparation is part of candidate staging: a hard failure refuses the
whole transition (the active runtime and its models keep serving), while
exit 4 stays a success — it is the prepare command's documented supported
degradation (fusion-only reranking, deterministic stamping).

The step belongs to `daecore.daemon.activation`, which exposes it as an
injectable seam. A transition whose corpus execution changes is used
deliberately here: it reaches its normal end without moving any pointer, so
the only variable between these two cases is what preparation returned.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.cli import exit_codes
from daecore.daemon import activation, update

pytestmark = pytest.mark.usefixtures('runtime_replacement_authority')


def test_candidate_model_failure_keeps_the_child_diagnostic(
    monkeypatch, capsys,
):
    child = SimpleNamespace(
        returncode=1,
        stdout=b'',
        stderr=b'DirectML provider could not allocate the candidate model',
    )
    monkeypatch.setattr(activation.subprocess, 'run', lambda *_a, **_k: child)

    assert activation._default_prepare_models('candidate-python') == 1
    assert capsys.readouterr().err == (
        'candidate model preparation failed:\n'
        'DirectML provider could not allocate the candidate model\n'
    )


def _stage_with_models_rc(
    tmp_path, monkeypatch, models_rc, *, candidate_version='9.9.9',
):
    """Drive one transition whose only uncertain step is model preparation."""
    from tests._helpers.execution_profile import write_execution_profile

    # The transaction refuses any runtime root outside the managed home;
    # the home must be this test's sandbox, not the ambient one.
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    write_execution_profile()
    prepared: list[str] = []
    runtime_root = tmp_path / 'runtime'
    candidate = runtime_root / 'daecore-9.9.9'
    candidate.mkdir(parents=True)

    def _install(*, target_version, requirement_version, runtime_root,
                 pip_install, validate):
        try:
            validate(candidate)
        except Exception as exc:  # noqa: BLE001 - mirrors the real primitive
            return update.InstallOutcome(status='error', detail=str(exc))
        return update.InstallOutcome(status='staged', target_dir=candidate)

    def _prepare(candidate_python):
        prepared.append(candidate_python)
        return models_rc

    seams = activation.ActivationSeams(
        install=_install,
        ensure_provider=lambda *_args: None,
        validate_candidate=lambda *_args: None,
        runtime_version=lambda _candidate: candidate_version,
        prepare_models=_prepare,
        snapshot_alive=lambda: False,
        stop_daemon=lambda **_kw: False,
        wait_down=lambda: None,
        publish_relay=lambda _candidate: None,
        restart_daemon=lambda _exe: True,
        verify_daemon=lambda *_args: True,
        lock_touch=lambda: None,
    )
    request = activation.UpdateActivationRequest(
        target_version='9.9.9',
        candidate_version='9.9.9',
        requirement_version='9.9.9',
        runtime_root=runtime_root,
        profile_id='cpu.v1',
        requested_mode='cpu',
        requested_source='explicit',
        selection_reason='test fixture',
        embedding_execution_change=True,
        served_generation=7,
        skip_models=False,
        restart_daemon=False,
        predecessor_exe=None,
        new_update_state=update.update_state_payload(update.UpdateState(
            source_kind='published', installed_version='9.9.9',
            runtime_target=str(candidate),
        )),
    )
    with mock.patch(
        'daecore.daemon.lifecycle_gate.acquire_lifecycle_lease',
        return_value=SimpleNamespace(lease=mock.Mock(), decision=None),
    ):
        outcome = activation.run_update_transition(request, seams=seams)
    return outcome, prepared


def test_hard_model_preparation_failure_refuses_activation(tmp_path, monkeypatch):
    outcome, prepared = _stage_with_models_rc(tmp_path, monkeypatch, 1)

    assert outcome.status == 'failed'
    assert 'model preparation' in outcome.detail
    assert len(prepared) == 1
    # Nothing durable survives a refused staging.
    from daecore.inference import profile

    record = profile.load_state().record
    assert record is None or record.pending is None


def test_candidate_package_must_match_the_selected_release(tmp_path, monkeypatch):
    outcome, prepared = _stage_with_models_rc(
        tmp_path, monkeypatch, 0, candidate_version='9.8.0',
    )

    assert outcome.status == 'failed'
    assert 'contains Daecore 9.8.0, not the selected 9.9.9' in outcome.detail
    assert prepared == []


def test_degraded_model_preparation_keeps_the_transition_going(tmp_path, monkeypatch):
    outcome, _prepared = _stage_with_models_rc(tmp_path, monkeypatch, exit_codes.PARTIAL)

    # A documented degradation is not a refusal: the candidate is accepted and
    # the transition reaches its ordinary end for this request shape.
    assert outcome.status == 'staged-pending'
    assert outcome.target_dir is not None

    from daecore.inference import profile

    assert profile.load_state().record.pending['profile'] == 'cpu.v1'


def test_provider_install_failure_keeps_the_actionable_pip_detail(
    monkeypatch,
) -> None:
    from daecore.inference import accelerator

    touched = []

    def invoke_install(_plan, *, python_executable, install):
        assert python_executable == 'candidate-python'
        install('onnxruntime-directml==1.24.4')

    monkeypatch.setattr(accelerator, 'ensure_runtime_provider', invoke_install)
    monkeypatch.setattr(
        activation.subprocess,
        'run',
        lambda *_args, **_kwargs: SimpleNamespace(
            returncode=1,
            stdout='',
            stderr='No matching distribution found for this interpreter',
        ),
    )

    with pytest.raises(RuntimeError, match='No matching distribution found'):
        activation._ensure_provider(
            SimpleNamespace(),
            'candidate-python',
            SimpleNamespace(lock_touch=lambda: touched.append(True)),
            ensure=None,
        )

    assert touched == [True]
