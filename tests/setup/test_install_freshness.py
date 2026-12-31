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
from tests._helpers.locked_folder import deny_listing


def prepare(project):
    with term.lifecycle("install test", stream=io.StringIO()) as flow:
        return install.prepare_install(
            InstallOptions(
                skip=frozenset(),
                yes=True,
                refresh_templates=False,
                host=("codex",),
                commands=unreachable_install_commands(),
            ),
            flow=flow,
        )


@pytest.fixture
def discovered_index(corpus, monkeypatch):
    from daecore.config import authority_config_path, load_config
    from daecore.retrieval.rebuild import build_global_index
    from daecore.storage.index import connections
    from daecore.workspace.registry import load_registry
    from tests._helpers.model_stubs import model_free_release_stack

    authority = authority_config_path()
    authority.write_text(authority.read_text().replace("enabled = false", "enabled = true"))
    (corpus / "README.md").write_text(
        "# Readme\n\nThis project keeps useful documentation about its behavior.\n"
    )
    (corpus / "events.md").write_text("# Events\n\nThe service answered every health check.\n")

    with model_free_release_stack(monkeypatch=monkeypatch):
        config = load_config()
        build_global_index(config, load_registry())
        reader = connections.open_db_readonly(str(config.index_path), allow_wal=True)
        try:
            for discovered in ("events.md", "README.md"):
                assert reader.execute(
                    "SELECT COUNT(*) FROM chunks WHERE source_path = ?", (discovered,)
                ).fetchone()[0] > 0
        finally:
            reader.close()
        yield corpus, config


@pytest.fixture
def locked_index(discovered_index):
    """The indexed project after its ``private`` folder became one that nobody can list."""
    from daecore.retrieval.rebuild import build_global_index
    from daecore.workspace.registry import load_registry

    project, config = discovered_index
    (project / 'private').mkdir()
    (project / 'private' / 'plan.md').write_text('# Plan\n\nThe plan names the next three releases of the service.\n')
    build_global_index(config, load_registry())
    with deny_listing(project / 'private'):
        yield project, config


def _passages(config) -> dict[str, list]:
    """Each indexed file's passages, by the identity their text gives them."""
    from contextlib import closing

    from daecore.storage.index import connections

    found = {}
    with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
        for path, passage in conn.execute('SELECT source_path, id FROM chunks ORDER BY id'):
            found.setdefault(path, []).append(passage)
    return found


def test_an_index_repair_shows_its_progress_in_the_terminal(corpus, install_commands, monkeypatch):
    import sys
    from types import SimpleNamespace

    from daecore.setup.bootstrap import _plan_actions
    from tests._helpers.watching import wait_for
    from tests.term.shape import redrawn
    from tests.term.streams import one_terminal

    plan = prepare(corpus)
    screen = one_terminal(monkeypatch)

    def refresh(_args, **_options):
        with term.Progress('Indexing files', 2, stream=sys.stderr) as bar:
            bar.update(1)
            wait_for(lambda: 'Indexing files...' in '\n'.join(redrawn(screen)), timeout=8)
        return 0

    try:
        with term.lifecycle('Setting up', stream=sys.stdout) as flow:
            flow.stage('apply', 'Indexing workspaces')
            assert _plan_actions.apply_refresh(plan.refresh, SimpleNamespace(
                commands=SimpleNamespace(refresh=refresh))) == 0
            flow.finish('complete')
    finally:
        plan.close()


def test_a_locked_folder_alone_asks_for_no_repair(locked_index, install_commands):
    project, _config = locked_index
    plan = prepare(project)
    try:
        assert plan.refresh.action == 'skip-current'
    finally:
        plan.close()


def _repair(project, config):
    """Edit, add and delete files beside the locked folder, then run the repair that setup plans."""
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.workspace.registry import load_registry

    (project / 'events.md').write_text('# Events\n\nOne health check failed and a second one answered.\n')
    (project / 'later.md').write_text('# Later\n\nThis page was written after the last index.\n')
    (project / 'README.md').unlink()
    plan = prepare(project)
    try:
        assert plan.refresh.action == 'refresh'
        rebuild_index(config, load_registry(), workspace_config_overrides=dict(plan.refresh.workspace_configs))
    finally:
        plan.close()


def test_a_repair_takes_in_what_changed_and_keeps_the_locked_file(locked_index, install_commands):
    project, config = locked_index
    before = _passages(config)
    _repair(project, config)
    after = _passages(config)
    assert after.keys() == (before.keys() - {'README.md'}) | {'later.md'}
    assert after['private/plan.md'] == before['private/plan.md'] and after['events.md'] != before['events.md']
    plan = prepare(project)
    try:
        assert plan.refresh.action == 'skip-current'
    finally:
        plan.close()


def test_the_review_before_a_repair_names_the_locked_folder(locked_index, install_commands, monkeypatch):
    from dataclasses import replace
    from types import SimpleNamespace

    from daecore.setup.bootstrap.review import setup_review

    project, _config = locked_index
    (project / 'later.md').write_text('# Later\n\nThis page was written after the last index.\n')
    plan = prepare(project)
    try:
        monkeypatch.setattr('sys.stdin', SimpleNamespace(isatty=lambda: True))
        review = setup_review(replace(plan, options=replace(plan.options, yes=False)))
    finally:
        plan.close()
    assert 'Not readable: private (permission denied); Daecore adds what is there once it can read it' in '\n'.join(review.attention)


def test_currentness_checks_live_bytes_without_parsing(discovered_index, install_commands, monkeypatch):
    from daecore.retrieval import file_ingest, ledger_comparison

    project, _config = discovered_index
    seen = []
    capture = ledger_comparison.capture_source

    def record(path, **kwargs):
        seen.append(path.relative_to(project).as_posix())
        return capture(path, **kwargs)

    monkeypatch.setattr(ledger_comparison, "capture_source", record)
    monkeypatch.setattr(file_ingest, "read_document", lambda *a, **kw: pytest.fail("currentness parsed a file"))
    plan = prepare(project)
    try:
        assert plan.refresh.action == "skip-current"
        assert plan.refresh.frozen_inputs is None
        assert {"README.md", "events.md", "docs/guide.md"} <= set(seen)
    finally:
        plan.close()


def test_watched_edits_are_stored_under_their_current_owners(discovered_index, monkeypatch):
    from contextlib import closing
    from dataclasses import replace
    from hashlib import sha256
    from types import SimpleNamespace

    import watchdog.observers
    from watchdog.events import FileModifiedEvent
    from watchdog.observers.polling import PollingObserver

    from daecore.daemon import sync_policy
    from daecore.server.lifecycle import ServingContext
    from daecore.storage.index import connections, file_ledger
    from tests._helpers.chunk_geometry import FakeEmbedder
    from tests._helpers.watching import wait_for

    project, config = discovered_index
    config = replace(config, live_reindex=replace(config.live_reindex, quiet_window_ms=50, max_wait_ms=50))
    observers = []
    monkeypatch.setattr(ServingContext, 'delta_embedder', FakeEmbedder())

    def observer_factory():
        observer = PollingObserver(timeout=60)
        observers.append(observer)
        return observer

    monkeypatch.setattr(watchdog.observers, 'Observer', observer_factory)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    with ServingContext(config) as serving:
        serving.watchers.start_corpus()
        assert observers and observers[0].is_alive()
        for relative, lane, owner in [('docs/guide.md', 'declared', 'docs'), ('README.md', 'discovered', None)]:
            path = project / relative
            path.write_text(path.read_text() + '\nNew live evidence.\n')
            digest = sha256(path.read_bytes()).hexdigest()
            watch = next(emitter.watch for emitter in observers[0].emitters
                         if path.is_relative_to(emitter.watch.path))
            observers[0].event_queue.put((FileModifiedEvent(str(path)), watch))

            def applied(relative=relative, digest=digest, lane=lane, owner=owner):
                with closing(connections.open_db_readonly(config.index_path, allow_wal=True)) as conn:
                    row = file_ledger.read_file(conn, 'ws-install', relative)
                    return (row is not None and (row.stored_fingerprint, row.lane, row.source_name)
                            == (digest, lane, owner) and row.pending is None)

            wait_for(applied)


@pytest.mark.parametrize("change", ["added-old-mtime", "changed-content"])
def test_changed_discovery_inputs_require_a_new_snapshot_despite_unchanged_timestamps(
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
        source = project / "events.md"
        stat = source.stat()
        source.write_text(
            "The operator decided to retain source history and verify every correction.\n"
        )
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    called = []

    def unavailable_worker(registry, workspace_ids, **kwargs):
        called.append((registry, workspace_ids, kwargs))
        raise OSError("a new snapshot requires a working snapshot resolver")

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
