"""The real provider overlay owner preserves actionable installer errors."""

from types import SimpleNamespace

import pytest

from daecore.inference import accelerator


def test_provider_install_failure_keeps_the_actionable_pip_detail(monkeypatch):
    monkeypatch.setattr(accelerator, "verify_runtime_provider", lambda *a, **kw: (False, "missing"))
    monkeypatch.setattr(
        accelerator.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="No matching distribution found for this interpreter",
        ),
    )
    with pytest.raises(RuntimeError, match="No matching distribution found"):
        accelerator.ensure_runtime_provider(
            accelerator.runtime_install_plan("dml"), python_executable="candidate-python"
        )
