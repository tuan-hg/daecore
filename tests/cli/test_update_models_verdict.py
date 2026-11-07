"""The real provider overlay owner preserves actionable installer errors."""

import sys

import pytest

from daecore import package_install
from daecore.inference import accelerator


def test_provider_install_failure_keeps_the_actionable_pip_detail(monkeypatch):
    monkeypatch.setattr(accelerator, "verify_runtime_provider", lambda *a, **kw: (False, "missing"))
    run = package_install.subprocess.run

    def fail_install(command, **kwargs):
        assert 'install' in command
        assert any(argument.endswith('overlay-vulkan.lock') for argument in command)
        return run([
            sys.executable, '-c',
            'import sys; print("No matching distribution found for this interpreter", '
            'file=sys.stderr); sys.exit(1)',
        ], **kwargs)

    monkeypatch.setattr(package_install.subprocess, 'run', fail_install)
    with pytest.raises(RuntimeError, match="No matching distribution found"):
        accelerator.ensure_runtime_provider(
            accelerator.runtime_install_plan("vulkan"), python_executable="candidate-python"
        )
