"""Prepared installs compare actual generations with current discovery inputs."""

from __future__ import annotations

import io
import os
from pathlib import Path

import pytest

from daecore import term
from daecore.setup import bootstrap as install
from daecore.setup.bootstrap.types import InstallOptions, InstallPreparationError
from tests._helpers.install_commands import unreachable_install_commands


def prepare(project):
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        return install.prepare_install(
            InstallOptions(
                skip=frozenset(),
                yes=True,
                refresh_templates=False,
                host=("codex",),
                commands=unreachable_install_commands(),
                allow_editable_runtime=True,
            ),
            flow=flow,
        )


@pytest.fixture
def discovered_index(corpus, monkeypatch):
    from daecore.admission.prototypes import load_prototypes
    from daecore.config import authority_config_path, load_config
    from daecore.retrieval.build.global_build import build_global_index
    from daecore.storage.index import connections
    from daecore.workspace.registry import load_registry
    from tests._helpers.embedders import FakeEmbedder
    from tests._helpers.model_stubs import model_free_release_stack

    authority = authority_config_path()
    authority.write_text(authority.read_text().replace("cascade = false", "cascade = true"))
    (corpus / "README.md").write_text(
        "# Readme\n\nThis project keeps useful documentation about its behavior.\n"
    )
    (corpus / "events.txt").write_text(
        '{"level":"info","timestamp":1,"message":"GET /health 200"}\n' * 40
    )
    junk_examples = {item.content.strip() for item in load_prototypes() if item.label == "junk"}

    class AdmissionEmbedder(FakeEmbedder):
        def embed(self, texts, **_kwargs):
            for text in texts:
                junk = text.strip() in junk_examples or "GET /health 200" in text
                yield [0.0, 1.0] + [0.0] * 766 if junk else [1.0, 0.0] + [0.0] * 766

    with model_free_release_stack():
        monkeypatch.setattr(
            "daecore.retrieval.embedders.make_admission_embedder", lambda **_kw: AdmissionEmbedder()
        )
        config = load_config()
        build_global_index(config, load_registry())
        reader = connections.open_db_readonly(str(config.index_path), allow_wal=True)
        try:
            assert (
                reader.execute(
                    "SELECT COUNT(*) FROM chunks WHERE source_path = 'events.txt'"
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


def test_a_published_hybrid_manifest_routes_live_edits_to_both_owners(discovered_index, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    import watchdog.observers
    from watchdog.events import FileModifiedEvent
    from watchdog.observers.polling import PollingObserver

    from daecore.daemon import sync_policy
    from daecore.retrieval import delta as delta_module
    from daecore.server.lifecycle import ServingContext
    from tests._helpers.watching import wait_for

    project, config = discovered_index
    config = replace(config, live_reindex=replace(config.live_reindex, quiet_window_ms=50, max_wait_ms=50))
    observers, routed = [], []

    def observer_factory():
        observer = PollingObserver(timeout=60)
        observers.append(observer)
        return observer

    def delta(owner, changed, **_kwargs):
        routed.append(('declared', changed.relative_to(project).as_posix(), owner))
        return {'action': 'modified', 'source_path': changed.name, 'inserted': 0,
                'deleted': 0, 'unchanged': 1, 'chunk_count': 1}

    def discovered(owner, changed, **kwargs):
        result = delta(owner, changed, **kwargs)
        routed[-1] = ('discovered', *routed[-1][1:])
        return result, owner

    monkeypatch.setattr(watchdog.observers, 'Observer', observer_factory)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    monkeypatch.setattr(delta_module, 'delta_update_for_file', delta)
    monkeypatch.setattr(delta_module, 'delta_update_discovered_file', discovered)
    with ServingContext(config) as serving:
        serving.watchers.start_corpus()
        assert observers and observers[0].is_alive()
        for relative in ('docs/guide.md', 'README.md'):
            path = project / relative
            path.write_text(path.read_text() + '\nNew live evidence.\n')
            watch = next(emitter.watch for emitter in observers[0].emitters
                         if path.is_relative_to(emitter.watch.path))
            observers[0].event_queue.put((FileModifiedEvent(str(path)), watch))
        wait_for(lambda: len(routed) >= 2)
        assert {(route, path) for route, path, _ in routed} == {
            ('declared', 'docs/guide.md'), ('discovered', 'README.md'),
        }
        assert all(owner.workspace_id == 'ws-install' and owner.admission_report is not None
                   for _, _, owner in routed)
        assert all({'declared', 'discovered'} <= {source.origin for source in owner.sources}
                   for _, _, owner in routed)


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
        source = project / "events.txt"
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


def test_a_per_user_pip_install_is_refused_before_any_change(install_project, monkeypatch, capsys):
    """pip's per-user fallback cannot seed the managed runtime; say so first."""
    import site

    import daecore

    user_site = install_project.parent / 'user-site'
    (user_site / 'daecore').mkdir(parents=True)
    monkeypatch.setattr(site, 'ENABLE_USER_SITE', True)
    monkeypatch.setattr(site, 'getusersitepackages', lambda: str(user_site))
    monkeypatch.setattr(daecore, '__file__', str(user_site / 'daecore' / '__init__.py'))
    monkeypatch.setattr('daecore.daemon.runtime.current_target', lambda: None)

    with pytest.raises(InstallPreparationError):
        prepare(install_project)
    errors = capsys.readouterr().err
    assert "per-user folder" in errors and 'pipx install daecore' in errors
    assert not (Path(os.environ['DAECORE_HOME']) / 'daecore.toml').exists()
    assert not (install_project.parent / 'user' / '.codex' / 'AGENTS.md').exists()


def test_focused_accelerator_setup_refuses_a_per_user_pip_install_first(tmp_path, monkeypatch, capsys):
    """Repair hints lead to `setup --accelerator`; it refuses there too before any work."""
    import site

    import daecore
    from daecore.cli.commands.setup import cmd_setup
    from daecore.setup.cli import parse_args

    user_site = tmp_path / 'user-site'
    (user_site / 'daecore').mkdir(parents=True)
    monkeypatch.setattr(site, 'ENABLE_USER_SITE', True)
    monkeypatch.setattr(site, 'getusersitepackages', lambda: str(user_site))
    monkeypatch.setattr(daecore, '__file__', str(user_site / 'daecore' / '__init__.py'))
    monkeypatch.setattr('daecore.daemon.runtime.current_target', lambda: None)
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator',
                        lambda *_args, **_kwargs: pytest.fail('profile setup ran from a per-user install'))

    assert cmd_setup(parse_args(['--accelerator', 'cpu'])) == 1
    errors = capsys.readouterr().err
    assert "per-user folder" in errors and 'pipx install daecore' in errors
