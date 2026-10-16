"""Read-only install preparation checks the single encrypted authority."""

from __future__ import annotations

import io

import pytest

from daecore import term
from daecore.paths import home
from daecore.setup import bootstrap as install
from daecore.setup.bootstrap.types import InstallOptions, InstallPreparationError
from tests._helpers.install_commands import unreachable_install_commands


def prepare(project):
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        plan = install.prepare_install(
            InstallOptions(
                skip=frozenset(install.STEP_NAMES),
                yes=True,
                refresh_templates=False,
                host=("codex",),
                commands=unreachable_install_commands(),
                allow_editable_runtime=True,
            ),
            flow=flow,
        )
        plan.close()
        return plan


@pytest.mark.parametrize("present", [False, True])
def test_preparation_reports_store_presence_without_opening_or_provisioning_it(
    install_project, capsys, present
):
    store = home() / "projects" / "default" / "store.enc"
    if present:
        store.parent.mkdir(parents=True)
        store.write_bytes(b"existing encrypted bytes are only inventoried here")
    prepare(install_project)
    output = capsys.readouterr().out.lower()
    assert ("existing encrypted memory store detected" in output) is present
    assert ("no existing memory store" in output) is not present
    if present:
        assert store.read_bytes() == b"existing encrypted bytes are only inventoried here"
    else:
        assert not store.exists()
    assert not (home() / "daecore.toml").exists()


def test_presence_probe_failure_refuses_before_any_application(
    install_project, monkeypatch, capsys
):
    monkeypatch.setattr(
        "daecore.paths.store_presence", lambda: ("error", "PermissionError: denied")
    )
    with pytest.raises(InstallPreparationError):
        prepare(install_project)
    assert "PermissionError: denied" in capsys.readouterr().err
    assert not (home() / "daecore.toml").exists()


def test_store_presence_only_counts_the_canonical_authority(install_project):
    from daecore.paths import store_presence

    unrelated = home() / "projects" / "workspace-a" / "store.enc"
    unrelated.parent.mkdir(parents=True)
    unrelated.touch()
    assert store_presence() == ("absent", None)
    canonical = home() / "projects" / "default" / "store.enc"
    canonical.parent.mkdir()
    canonical.touch()
    assert store_presence() == ("present", None)


def test_project_root_presence_matches_the_local_store_location(tmp_path):
    from daecore.paths import store_presence

    project = tmp_path / "project"
    store = project / ".daecore" / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.touch()
    assert store_presence(project) == ("present", None)


def test_global_presence_ignores_the_retired_memory_home_selector(
    install_project, tmp_path, monkeypatch
):
    from daecore.paths import store_presence

    relocated = tmp_path / "relocated" / "memory"
    monkeypatch.setenv("DAECORE_MEMORY_HOME", str(relocated))
    store = relocated.parent / "projects" / "default" / "store.enc"
    store.parent.mkdir(parents=True)
    store.touch()
    assert store_presence() == ("absent", None)
