"""Prepared installs compare actual generations with current discovery inputs."""

from __future__ import annotations

import io
import os

import pytest

from daecore import term
from daecore.setup import install
from daecore.setup.install.types import InstallOptions, InstallPreparationError


def prepare(project):
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        return install.prepare_install(
            InstallOptions(
                skip=frozenset(),
                yes=True,
                refresh_templates=False,
                project_root=project,
                host=("codex",),
                allow_editable_runtime=True,
                accelerator="cpu",
            ),
            flow=flow,
        )


@pytest.fixture
def discovered_index(corpus, monkeypatch):
    from daecore import storage
    from daecore.admission.prototypes import load_prototypes
    from daecore.config import load_config
    from daecore.config.authority import authority_config_path
    from daecore.retrieval.indexer import build_global_index
    from daecore.workspace.registry import load_registry
    from tests._helpers.model_stubs import model_free_release_stack

    authority = authority_config_path()
    authority.write_text(authority.read_text().replace("cascade = false", "cascade = true"))
    (corpus / "README.md").write_text(
        "# Readme\n\nThis project keeps useful documentation about its behavior.\n"
    )
    (corpus / "events.jsonl").write_text(
        '{"level":"info","timestamp":1,"message":"GET /health 200"}\n' * 40
    )
    junk_examples = {item.content.strip() for item in load_prototypes() if item.label == "junk"}

    class AdmissionEmbedder:
        def embed(self, texts, **_kwargs):
            for text in texts:
                junk = text.strip() in junk_examples or "GET /health 200" in text
                yield [0.0, 1.0] + [0.0] * 766 if junk else [1.0, 0.0] + [0.0] * 766

    with model_free_release_stack():
        monkeypatch.setattr(
            "daecore.retrieval.indexer.make_admission_embedder", lambda **_kw: AdmissionEmbedder()
        )
        config = load_config()
        build_global_index(config, load_registry())
        reader = storage.open_db_readonly(str(config.index_path), allow_wal=True)
        try:
            assert (
                reader.execute(
                    "SELECT COUNT(*) FROM chunks WHERE source_path = 'events.jsonl'"
                ).fetchone()[0]
                == 0
            )
            assert (
                reader.execute(
                    "SELECT COUNT(*) FROM chunks WHERE source_path = 'README.md'"
                ).fetchone()[0]
                > 0
            )
        finally:
            reader.close()
        yield corpus, config


def test_currentness_uses_the_published_discovery_manifest_without_running_admission(
    discovered_index, install_commands, monkeypatch
):
    project, _config = discovered_index
    monkeypatch.setattr(
        "daecore.admission.cascade.classify_workspace",
        lambda *_a, **_kw: pytest.fail("currentness ran live admission"),
    )
    plan = prepare(project)
    try:
        assert plan.refresh.action == "skip-current"
        assert plan.refresh.frozen_inputs is None
    finally:
        plan.close()


@pytest.mark.parametrize("change", ["added-old-mtime", "rejected-content"])
def test_changed_discovery_inputs_require_new_admission_despite_unchanged_timestamps(
    discovered_index,
    install_commands,
    monkeypatch,
    change,
):
    project, _config = discovered_index
    before = prepare(project)
    try:
        assert before.refresh.action == "skip-current"
    finally:
        before.close()
    if change == "added-old-mtime":
        source = project / "extra.md"
        source.write_text("# New knowledge\n\nContent with a historical timestamp.\n")
        os.utime(source, (1, 1))
    else:
        source = project / "events.jsonl"
        stat = source.stat()
        source.write_text(
            "The operator decided to retain source history and verify every correction.\n"
        )
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    called = []

    def unavailable_worker(registry, workspace_ids, **kwargs):
        called.append((registry, workspace_ids, kwargs))
        raise OSError("new admission requires a working snapshot resolver")

    monkeypatch.setattr(
        "daecore.setup.refresh_snapshot.resolve_frozen_refresh_inputs", unavailable_worker
    )
    with pytest.raises(InstallPreparationError):
        prepare(project)
    assert len(called) == 1
    assert called[0][1] == ("ws-install",)
    assert install_commands["calls"] == []
