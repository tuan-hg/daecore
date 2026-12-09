"""Unit tests for the global workspace registry."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from daecore.workspace.registry import (
    Registry,
    WorkspaceEntry,
    load_registry,
    registry_path,
)
from daecore.workspace.scope import workspace_at_root
from tests._helpers.processes import PROCESS_START
from tests._helpers.workspace_registry import register_workspace


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    """Point DAECORE_HOME at an isolated temp dir for every test."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    return tmp_path


# The entry rewrites this platform's separator to a forward slash, so a
# hard-coded backslash would only exercise the rewrite on Windows.
_REPO_A = os.sep.join(("C:", "projects", "repo-a"))


def _entry(pid="ws-aaa", name="repo-a", root=_REPO_A, **kw):
    return WorkspaceEntry(workspace_id=pid, display_name=name, root_path=root, **kw)


class TestLoadSave:
    def test_no_file_is_empty_registry(self):
        assert load_registry().workspaces == ()
        assert not registry_path().exists()

    def test_round_trip(self):
        e = _entry(git_remote="github.com/org/a",
                   added_at="2026-06-13T00:00:00Z")
        register_workspace(e)
        assert registry_path().exists()
        loaded = load_registry()
        assert loaded is not None
        assert len(loaded.workspaces) == 1
        got = loaded.workspaces[0]
        assert got.workspace_id == "ws-aaa"
        assert got.git_remote == "github.com/org/a"
        assert got.added_at == "2026-06-13T00:00:00Z"

    def test_windows_root_stored_forward_slashed(self):
        register_workspace(_entry(root=_REPO_A))
        text = registry_path().read_text(encoding="utf-8")
        assert "C:/projects/repo-a" in text
        assert "\\projects" not in text

    def test_none_git_remote_omitted(self):
        register_workspace(_entry(git_remote=None))
        loaded = load_registry()
        assert loaded.workspaces[0].git_remote is None


class TestDisabledFlag:
    def test_round_trips_and_defaults_enabled(self):
        register_workspace(_entry())
        assert load_registry().workspaces[0].disabled is False
        from daecore.workspace.config_transaction import set_workspace_disabled

        updated = set_workspace_disabled("ws-aaa", True)
        assert updated.disabled is True
        loaded = load_registry()
        assert loaded.workspaces[0].disabled is True
        assert loaded.enabled_workspaces() == ()
        assert loaded.disabled_workspaces()[0].workspace_id == "ws-aaa"
        set_workspace_disabled("ws-aaa", False)
        assert load_registry().workspaces[0].disabled is False

    def test_toggle_never_changes_the_registry_signature(self):
        # Availability is not membership: a disable/enable flip must not
        # invalidate index or config identity.
        register_workspace(_entry())
        from daecore.workspace.config_transaction import set_workspace_disabled

        before = load_registry().signature()
        set_workspace_disabled("ws-aaa", True)
        assert load_registry().signature() == before

    def test_reabsorb_preserves_a_disabled_flag(self):
        register_workspace(_entry(name="old-name"))
        from daecore.workspace.config_transaction import set_workspace_disabled

        set_workspace_disabled("ws-aaa", True)
        register_workspace(_entry(name="new-name"))
        got = load_registry().workspaces[0]
        assert got.display_name == "new-name"
        assert got.disabled is True

    def test_unknown_workspace_fails_loud(self):
        from daecore.workspace.config_transaction import set_workspace_disabled

        with pytest.raises(ValueError, match="not registered"):
            set_workspace_disabled("ws-nope", True)


class TestRegisterIdempotency:
    def test_stale_expected_registry_preserves_the_other_registration(self):
        before = load_registry()
        register_workspace(_entry())
        after = load_registry()
        with pytest.raises(ValueError, match='registry changed'):
            register_workspace(_entry(name='unapproved'), expected_registry=before)
        assert load_registry() == after

    def test_reregister_same_id_updates_in_place(self):
        register_workspace(_entry(name="old-name"))
        register_workspace(_entry(name="new-name"))
        loaded = load_registry()
        assert len(loaded.workspaces) == 1
        assert loaded.workspaces[0].display_name == "new-name"

    def test_distinct_ids_accumulate(self):
        register_workspace(_entry(pid="ws-aaa", name="a"))
        register_workspace(_entry(pid="ws-bbb", name="b", root=os.sep.join(("C:", "p", "b"))))
        loaded = load_registry()
        assert {p.workspace_id for p in loaded.workspaces} == {"ws-aaa", "ws-bbb"}

    def test_writer_observes_external_cross_process_lock(self, tmp_path):
        """Registry publication must wait behind the user-wide writer lease."""
        from daecore.held_lock import acquire_held_lock
        from daecore.lifecycle_gate import lifecycle_state_dir

        lock_path = lifecycle_state_dir() / 'workspace-registry.lock'
        holder = acquire_held_lock(lock_path)
        assert holder is not None
        marker = tmp_path / 'registered'
        env = os.environ.copy()
        root = Path(__file__).resolve().parents[2]
        env['PYTHONPATH'] = os.pathsep.join(map(str, (root / 'src', root)))
        script = (
            'from pathlib import Path\n'
            'from daecore.workspace.registry import WorkspaceEntry\n'
            'from tests._helpers.workspace_registry import register_workspace\n'
            'print("READY", flush=True)\n'
            'register_workspace(WorkspaceEntry('
            'workspace_id="ws-child", display_name="child", root_path="C:/child"))\n'
            f'Path({str(marker)!r}).write_text("done", encoding="utf-8")\n'
        )
        proc = subprocess.Popen(
            [sys.executable, '-c', PROCESS_START + script], env=env, stdout=subprocess.PIPE, text=True,
        )
        try:
            assert proc.stdout.readline().strip() == 'READY'
            # The child is now at its registration call. A writer that
            # ignored the held lease would publish within this window.
            time.sleep(0.25)
            assert not marker.exists(), 'writer bypassed the held registry lease'
        finally:
            holder.release()
        proc.communicate(timeout=10)
        assert proc.returncode == 0
        assert marker.read_text(encoding='utf-8') == 'done'

    def test_competing_process_registrations_preserve_every_row(self, tmp_path):
        """Concurrent absorbs serialize read/merge/publish as one transaction."""
        workers = 8
        gate = tmp_path / 'go'
        env = os.environ.copy()
        root = Path(__file__).resolve().parents[2]
        env['PYTHONPATH'] = os.pathsep.join(map(str, (root / 'src', root)))
        processes = []
        for index in range(workers):
            script = (
                'import time\n'
                'from pathlib import Path\n'
                'from daecore.workspace.registry import WorkspaceEntry\n'
                'from tests._helpers.workspace_registry import register_workspace\n'
                f'gate = Path({str(gate)!r})\n'
                'while not gate.exists(): time.sleep(0.005)\n'
                'register_workspace(WorkspaceEntry('
                f'workspace_id="ws-{index}", display_name="repo-{index}", '
                f'root_path="C:/repo-{index}"))\n'
            )
            processes.append(subprocess.Popen([sys.executable, '-c', PROCESS_START + script], env=env))
        gate.write_text('go', encoding='utf-8')
        for proc in processes:
            assert proc.wait(timeout=20) == 0

        assert {entry.workspace_id for entry in load_registry().workspaces} == {
            f'ws-{index}' for index in range(workers)
        }


class TestWorkspaceForPath:
    """`workspace_for_path` maps a changed file back to its workspace by
    containment, longest-root-wins — the live-watcher delta uses it to scope a
    per-chunk update to the right workspace in the shared global index."""

    def test_file_under_root_resolves_to_workspace(self, tmp_path):
        root = tmp_path / "repo-a"
        (root / "docs").mkdir(parents=True)
        reg = Registry(workspaces=(
            _entry(pid="ws-a", root=str(root)),
        ))
        f = root / "docs" / "notes.md"
        f.write_text("x")
        got = reg.workspace_for_path(f)
        assert got is not None and got.workspace_id == "ws-a"

    def test_exact_root_match_counts_as_containment(self, tmp_path):
        root = tmp_path / "repo-a"
        root.mkdir()
        reg = Registry(workspaces=(_entry(pid="ws-a", root=str(root)),))
        assert reg.workspace_for_path(root).workspace_id == "ws-a"

    def test_nested_roots_deepest_wins(self, tmp_path):
        outer = tmp_path / "mono"
        inner = outer / "packages" / "inner"
        (inner / "docs").mkdir(parents=True)
        reg = Registry(workspaces=(
            _entry(pid="ws-outer", root=str(outer)),
            _entry(pid="ws-inner", root=str(inner)),
        ))
        f = inner / "docs" / "x.md"
        f.write_text("x")
        # Both roots contain the file; the deeper (inner) workspace owns it.
        assert reg.workspace_for_path(f).workspace_id == "ws-inner"

    def test_unowned_path_returns_none(self, tmp_path):
        root = tmp_path / "repo-a"
        root.mkdir()
        other = tmp_path / "elsewhere"
        other.mkdir()
        reg = Registry(workspaces=(_entry(pid="ws-a", root=str(root)),))
        assert reg.workspace_for_path(other / "x.md") is None

    def test_sibling_prefix_is_not_containment(self, tmp_path):
        # `repo-ab` must NOT be considered inside `repo-a` (prefix-string trap).
        root = tmp_path / "repo-a"
        sibling = tmp_path / "repo-ab"
        root.mkdir()
        (sibling / "docs").mkdir(parents=True)
        reg = Registry(workspaces=(_entry(pid="ws-a", root=str(root)),))
        assert reg.workspace_for_path(sibling / "docs" / "x.md") is None


class TestHelpers:
    def test_get_and_by_root(self):
        reg = Registry(workspaces=(
            _entry(pid="ws-aaa", root=_REPO_A),
        ))
        assert reg.get("ws-aaa").root_path == "C:/projects/repo-a"
        assert reg.get("missing") is None

    @pytest.mark.skipif(os.name != 'nt', reason='a drive path and its letter case are Windows path rules')
    def test_by_root_ignores_case_and_a_trailing_slash(self):
        reg = Registry(workspaces=(
            _entry(pid="ws-aaa", root=_REPO_A),
        ))
        assert workspace_at_root(reg, "c:/projects/repo-a/").workspace_id == "ws-aaa"

    def test_roots_returns_paths(self):
        reg = Registry(workspaces=(_entry(root=_REPO_A),))
        roots = reg.roots()
        assert len(roots) == 1


class TestMalformed:
    def test_corrupt_registry_raises(self):
        registry_path().write_text("not [[[ valid toml", encoding="utf-8")
        with pytest.raises(ValueError):
            load_registry()

    def test_entry_missing_required_field_raises(self):
        registry_path().write_text(
            "registry_version = 3\n\n[[workspaces]]\ndisplay_name = \"x\"\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match='workspace_id'):
            load_registry()

    @pytest.mark.parametrize('version', [1, 2])
    def test_an_older_registry_version_is_refused_and_left_unchanged(self, version):
        original = f'registry_version = {version}\nworkspaces = []\n'
        registry_path().write_text(original, encoding='utf-8')

        with pytest.raises(ValueError, match=f'has registry_version={version}; this Daecore expects 3'):
            load_registry()

        assert registry_path().read_text(encoding='utf-8') == original
