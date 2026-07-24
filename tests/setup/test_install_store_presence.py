"""Install-time checks for the single encrypted memory authority."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture
def daecore_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "home"
    target.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(target))
    monkeypatch.delenv("DAECORE_MEMORY_HOME", raising=False)
    return target


def test_install_banner_reports_fresh_encrypted_store(
    daecore_home: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from daecore.setup.install import _detect_and_report_memory_store

    assert _detect_and_report_memory_store() is None

    output = capsys.readouterr().out
    assert "no existing memory store" in output
    assert "encrypted store" in output


def test_install_banner_recognises_current_store(
    daecore_home: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    store = daecore_home / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.write_bytes(b"encrypted")

    from daecore.setup.install import _detect_and_report_memory_store

    _detect_and_report_memory_store()

    output = capsys.readouterr().out
    assert "existing encrypted memory store detected" in output
    assert "no existing memory store" not in output


def test_install_probe_error_refuses(
    daecore_home: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.setup.install import _detect_and_report_memory_store

    monkeypatch.setattr(
        "daecore.paths.store_presence",
        lambda: ("error", "PermissionError: denied"),
    )

    with pytest.raises(OSError, match="PermissionError: denied"):
        _detect_and_report_memory_store()


@pytest.mark.parametrize(
    "relative_path",
    (
        Path("memory") / "records.jsonl",
        Path("projects") / "default" / "events.jsonl",
        Path("projects") / "old-project" / "meta.json",
    ),
)
def test_install_refuses_retired_plaintext_store_artifacts(
    daecore_home: Path,
    relative_path: Path,
) -> None:
    residue = daecore_home / relative_path
    residue.parent.mkdir(parents=True, exist_ok=True)
    residue.write_text("{}\n", encoding="utf-8")

    from daecore.setup.install import _detect_and_report_memory_store

    with pytest.raises(RuntimeError, match="retired plaintext memory artifacts"):
        _detect_and_report_memory_store()


def test_store_presence_only_counts_the_canonical_authority(
    daecore_home: Path,
) -> None:
    from daecore.paths import store_presence

    archon_store = daecore_home / "projects" / "workspace-a" / "store.enc"
    archon_store.parent.mkdir(parents=True)
    archon_store.touch()
    assert store_presence() == ("absent", None)

    canonical = daecore_home / "projects" / "default" / "store.enc"
    canonical.parent.mkdir(parents=True)
    canonical.touch()
    assert store_presence() == ("present", None)


def test_project_root_presence_matches_memory_store_location(tmp_path: Path) -> None:
    from daecore.paths import store_presence

    project_root = tmp_path / "project"
    store = project_root / ".daecore" / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.touch()

    assert store_presence(project_root) == ("present", None)


def test_global_presence_honors_relocated_memory_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.paths import store_presence

    relocated_memory_root = tmp_path / "relocated" / "memory"
    monkeypatch.setenv("DAECORE_MEMORY_HOME", str(relocated_memory_root))
    store = (
        relocated_memory_root.parent
        / "projects"
        / "default"
        / "store.enc"
    )
    store.parent.mkdir(parents=True)
    store.touch()

    assert store_presence() == ("present", None)


def test_run_install_refuses_plaintext_before_step_execution(
    daecore_home: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    residue = daecore_home / "memory" / "records.jsonl"
    residue.parent.mkdir(parents=True)
    residue.write_text("{}\n", encoding="utf-8")
    project = tmp_path / "project"
    project.mkdir()

    from daecore.setup import install

    fired: list[str] = []
    for name in install._STEP_RUNNERS:
        monkeypatch.setitem(
            install._STEP_RUNNERS,
            name,
            lambda _opts, _name=name: fired.append(_name) or 0,
        )
    options = install.InstallOptions(
        skip=frozenset(install.STEP_NAMES),
        yes=True,
        refresh_templates=False,
        project_root=project,
        config_path=None,
        host=("detected",),
        scope=None,
    )

    assert install.run_install(options) == 1
    assert fired == []
    assert "memory-store detection failed" in capsys.readouterr().err
