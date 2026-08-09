"""Background updates use the same fail-closed provider gate as manual ones."""

from __future__ import annotations

import sys

import pytest

from daecore.daemon import auto_update
from daecore.inference import accelerator


def test_background_candidate_preserves_the_running_provider(monkeypatch, tmp_path):
    candidate = tmp_path / "candidate"
    calls: list[tuple] = []

    monkeypatch.setattr(
        accelerator,
        "detect_runtime_mode",
        lambda python: calls.append(("detect", python)) or "cuda",
    )
    monkeypatch.setattr(
        accelerator,
        "ensure_runtime_provider",
        lambda plan, *, python_executable: calls.append(
            ("ensure", plan.provider_mode, python_executable),
        ),
    )
    monkeypatch.setattr(
        auto_update,
        "validate_runtime_candidate",
        lambda path: calls.append(("validate", path)),
    )

    auto_update._background_prepare_candidate(candidate)

    assert calls == [
        ("detect", sys.executable),
        (
            "ensure",
            "cuda",
            str(
                candidate
                / ("Scripts" if sys.platform == "win32" else "bin")
                / ("python.exe" if sys.platform == "win32" else "python")
            ),
        ),
        ("validate", candidate),
    ]


def test_background_candidate_never_validates_after_provider_failure(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(accelerator, "detect_runtime_mode", lambda _python: "dml")

    def refuse(*_args, **_kwargs):
        raise RuntimeError("DirectML execution failed")

    monkeypatch.setattr(accelerator, "ensure_runtime_provider", refuse)
    validated: list[object] = []
    monkeypatch.setattr(
        auto_update,
        "validate_runtime_candidate",
        lambda path: validated.append(path),
    )

    with pytest.raises(RuntimeError, match="DirectML execution failed"):
        auto_update._background_prepare_candidate(tmp_path / "candidate")

    assert validated == []
