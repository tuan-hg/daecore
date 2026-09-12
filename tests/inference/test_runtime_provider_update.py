"""Provider preservation is one fail-closed candidate gate."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest import mock

import pytest

from daecore.inference import accelerator


def test_runtime_mode_uses_realized_provider_and_prefers_cuda():
    probe = SimpleNamespace(
        returncode=0,
        stdout=json.dumps(
            {
                "providers": [
                    "DmlExecutionProvider",
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",
                ],
                "version": "1.24.4",
            }
        ),
        stderr="",
    )

    with mock.patch.object(accelerator.subprocess, "run", return_value=probe):
        assert accelerator.detect_runtime_mode("C:/runtime/python.exe") == "cuda"


def test_fixed_provider_plans_own_install_and_verification_contracts():
    cpu = accelerator.runtime_install_plan("cpu")
    cuda = accelerator.runtime_install_plan("cuda")
    dml = accelerator.runtime_install_plan("dml")

    assert cpu.provider == "CPUExecutionProvider"
    assert cpu.install_requirements == ("onnxruntime==1.24.4",)
    assert cpu.runtime_version == "1.24.4"
    assert cuda.provider == "CUDAExecutionProvider"
    assert cuda.install_requirements == (
        "onnxruntime==1.24.4",
        "onnxruntime-gpu[cuda,cudnn]==1.24.4",
    )
    assert cuda.runtime_version == "1.24.4"
    assert dml.provider == "DmlExecutionProvider"
    assert dml.install_requirements == (
        "onnxruntime==1.24.4",
        "onnxruntime-directml==1.24.4",
    )
    assert dml.runtime_version == "1.24.4"


def test_cpu_recovery_hint_names_only_the_managed_switch():
    hint = accelerator.format_runtime_install_hint(
        accelerator.runtime_install_plan("cpu"),
    )

    assert hint == "run `daecore update --accelerator cpu`"


def test_candidate_gate_installs_then_proves_the_exact_provider():
    plan = accelerator.runtime_install_plan("dml")
    installed: list[str] = []

    with mock.patch.object(
        accelerator,
        "verify_runtime_provider",
        side_effect=[(False, "CPU only"), (True, "")],
    ) as verify:
        accelerator.ensure_runtime_provider(
            plan,
            python_executable="C:/candidate/python.exe",
            install=lambda requirement: installed.append(requirement),
        )

    assert installed == [
        "onnxruntime==1.24.4",
        "onnxruntime-directml==1.24.4",
    ]
    assert verify.call_count == 2


def test_candidate_gate_refuses_an_unverified_provider_and_names_recovery():
    plan = accelerator.runtime_install_plan("dml")

    with mock.patch.object(
        accelerator,
        "verify_runtime_provider",
        return_value=(False, "provider fell back to CPU"),
    ):
        with pytest.raises(RuntimeError, match=r"daecore update --accelerator dml"):
            accelerator.ensure_runtime_provider(
                plan,
                python_executable="C:/candidate/python.exe",
                install=lambda _requirement: None,
            )


def test_provider_verifier_checks_version_and_disables_cpu_fallback():
    plan = accelerator.runtime_install_plan("dml")
    completed = SimpleNamespace(returncode=0, stdout="", stderr="")

    with mock.patch.object(
        accelerator.subprocess,
        "run",
        return_value=completed,
    ) as run:
        assert accelerator.verify_runtime_provider(
            plan,
            python_executable="C:/candidate/python.exe",
        ) == (True, "")

    script = run.call_args.args[0][2]
    assert "onnxruntime-directml" in script
    assert "1.24.4" in script
    assert "session.disable_cpu_ep_fallback" in script
    assert "providers=[target_provider]" in script


@pytest.mark.parametrize('healthy', [False, True])
def test_current_runtime_is_verified_but_never_repaired_in_place(monkeypatch, healthy):
    monkeypatch.setattr(accelerator, 'verify_runtime_provider', lambda *a, **kw: (healthy, 'missing'))
    install = mock.Mock(side_effect=AssertionError('the active runtime was modified'))
    if healthy:
        accelerator.ensure_runtime_provider(
            accelerator.runtime_install_plan('cuda'), python_executable='active-python',
            install=install, allow_install=False,
        )
    else:
        with pytest.raises(RuntimeError, match='separate runtime'):
            accelerator.ensure_runtime_provider(
                accelerator.runtime_install_plan('cuda'), python_executable='active-python',
                install=install, allow_install=False,
            )
    install.assert_not_called()
