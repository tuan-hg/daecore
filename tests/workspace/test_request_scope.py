"""Request-local workspace scope, from the transport stamp to the row order.

One daemon serves every host on the machine. What scopes a read is the working
directory the request carried and nothing else — no installation-wide pointer,
no daemon directory, no memory of the previous caller. These tests follow that
evidence the whole way: the relay stamps it, the tool boundary reads it, the
resolver turns it into a typed outcome, and the searcher orders rows by it.

A request with no usable evidence is unresolved *with a reason*, never widened
to every workspace.
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore.server.scoping as server
from daecore.workspace.config_transaction import set_workspace_disabled
from daecore.workspace.registry import (
    WorkspaceEntry,
    current_process_scope,
    load_registry,
)
from daecore.workspace.scope import (
    WorkspaceScope,
    resolve_request_scope,
)
from tests._helpers.workspace_registry import register_workspace


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _entry(wsid: str, root: Path, name: str) -> WorkspaceEntry:
    root.mkdir(parents=True, exist_ok=True)
    return WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root.resolve()),
        added_at="2026-06-20T00:00:00Z",
    )


def test_unavailable_tilde_root_never_touches_its_filesystem(tmp_path, monkeypatch):
    from daecore.workspace import scope
    from daecore.workspace.registry import Registry

    monkeypatch.setenv('USERPROFILE', str(tmp_path))
    monkeypatch.setenv('HOME', str(tmp_path))
    entry = WorkspaceEntry('ws-abcdefgh', 'offline', str(tmp_path / 'offline'), availability='inaccessible')

    def forbidden(_root):
        raise AssertionError('unavailable scope performed filesystem resolution')

    monkeypatch.setattr(scope, 'normalize_root', forbidden)
    result = resolve_request_scope(Registry(workspaces=(entry,)), '~/offline')
    assert result.reason == 'workspace_unavailable'


@pytest.mark.skipif(__import__('os').name != 'nt', reason='Windows request paths')
@pytest.mark.parametrize('root', [r'\\unapproved\share\dir', r'\\?\UNC\unapproved\share',
                                  r'\\.\pipe\unapproved', r'\\?\C:\work'])
def test_unapproved_network_or_device_root_never_resolves(tmp_path, monkeypatch, root):
    from daecore.workspace import scope
    from daecore.workspace.registry import Registry

    entry = _entry('ws-abcdefgh', tmp_path / 'local', 'local')
    def forbidden(_root):
        raise AssertionError('unapproved path reached the filesystem')
    monkeypatch.setattr(scope, 'normalize_root', forbidden)
    result = resolve_request_scope(Registry(workspaces=(entry,)), root)
    assert not result.resolved


@pytest.mark.skipif(__import__('os').name != 'nt', reason='Windows request paths')
def test_registered_network_root_is_still_resolved(monkeypatch):
    from daecore.workspace import scope
    from daecore.workspace.registry import Registry

    entry = WorkspaceEntry('ws-abcdefgh', 'approved', r'\\approved\share')
    observed = []
    def resolve(root):
        observed.append(root)
        return Path(root)
    monkeypatch.setattr(scope, 'normalize_root', resolve)
    result = resolve_request_scope(Registry(workspaces=(entry,)), r'\\approved\share\dir')
    assert result.resolved and observed == [r'\\approved\share\dir']


# ---------------------------------------------------------------------------
# The typed outcome
# ---------------------------------------------------------------------------

class TestWorkspaceScopeValue:
    def test_a_resolved_scope_carries_no_reason(self):
        with pytest.raises(ValueError, match="carries no reason"):
            WorkspaceScope(state="resolved", workspace_id="ws-a", reason="no_request_root")

    def test_a_resolved_scope_requires_an_id(self):
        with pytest.raises(ValueError, match="requires an id"):
            WorkspaceScope(state="resolved")

    def test_an_unresolved_scope_requires_a_reason(self):
        with pytest.raises(ValueError, match="requires a reason"):
            WorkspaceScope(state="unresolved")

    def test_an_unresolved_scope_carries_no_id(self):
        with pytest.raises(ValueError, match="carries no id"):
            WorkspaceScope(state="unresolved", workspace_id="ws-a", reason="no_request_root")

    def test_every_reason_explains_itself_with_a_remedy(self):
        from daecore.workspace.scope import _REASON_PROSE, _REASON_REMEDY

        for reason in _REASON_PROSE:
            text = WorkspaceScope.unresolved(reason).explain()
            assert _REASON_PROSE[reason] in text
            assert _REASON_REMEDY[reason] in text

    def test_a_named_disabled_refusal_says_which_workspace(self):
        scope = WorkspaceScope.unresolved(
            "workspace_disabled", display_name="alpha", root_path="/srv/alpha",
        )
        assert "'alpha'" in scope.explain()
        assert "`daecore enable alpha`" in scope.explain()

    def test_the_notice_names_the_disabled_workspace(self):
        from daecore.workspace.scope import unresolved_notice

        text = unresolved_notice("workspace_disabled", "alpha")
        assert text.startswith("corpus_workspace_unresolved: ")
        assert "'alpha'" in text
        assert "`daecore enable alpha`" in text

    def test_the_notice_names_the_workspaces_a_request_could_select(self):
        from daecore.workspace.scope import unresolved_notice

        names = tuple(f"ws{index:02d}" for index in range(10))
        text = unresolved_notice("outside_registered_roots", enabled=names)
        assert "; enabled workspaces: ws00, ws01, ws02, ws03, ws04, ws05, ws06, ws07 and 2 more;" in text
        assert "; enabled workspaces: none;" in unresolved_notice("no_request_root", enabled=())
        # An unreadable registry cannot say which workspaces are enabled.
        assert "enabled workspaces" not in unresolved_notice("registry_unreadable")


# ---------------------------------------------------------------------------
# A worktree may borrow the checkout's index, never its file ownership
# ---------------------------------------------------------------------------

def _git(cwd: Path, *args: str) -> None:
    subprocess.run(['git', '-c', 'user.name=probe', '-c', 'user.email=probe@example.invalid', *args],
                   cwd=cwd, check=True, capture_output=True)


def _checkout(root: Path) -> Path:
    (root / 'docs').mkdir(parents=True)
    (root / 'docs' / 'guide.md').write_text('# Guide', encoding='utf-8')
    _git(root, 'init', '-q', '-b', 'main')
    _git(root, 'add', '-A')
    _git(root, 'commit', '-q', '-m', 'init')
    return root


class TestLinkedWorktreeNotice:
    def _worktree(self, tmp_path, *, register=True):
        main = _checkout(tmp_path / 'main')
        if register:
            register_workspace(_entry('ws-main', main, 'widget'))
        register_workspace(_entry('ws-other', tmp_path / 'other', 'other'))
        worktree = tmp_path / 'side'
        _git(main, 'worktree', 'add', '-q', '-b', 'side', str(worktree))
        return load_registry(), main, worktree

    def test_only_current_uses_the_verified_checkout(self, tmp_path, monkeypatch):
        from daecore.workspace.scope import workspace_owning_path

        registry, main, worktree = self._worktree(tmp_path)
        scope = resolve_request_scope(registry, worktree / 'docs')

        assert scope.resolved and scope.workspace_id == 'ws-main'
        assert scope.from_worktree and Path(scope.root_path) == main.resolve()
        assert workspace_owning_path(registry, worktree / 'docs' / 'guide.md') is None
        monkeypatch.chdir(worktree / 'docs')
        assert current_process_scope() == scope
        selection = server.current_selection(scope)
        assert selection.workspace_ids == ('ws-main',) and selection.checkout_name == 'widget'
        assert server.resolve_workspace_selection(['other'], cwd=str(worktree)) == (
            server.CorpusWorkspaceSelection.pinned('ws-other'))
        assert server.resolve_workspace_selection('all', cwd=str(worktree)) == (
            server.CorpusWorkspaceSelection.pinned('ws-main', 'ws-other'))
        assert server.resolve_workspace_selection(cwd=str(main)).checkout_name is None

    def test_relative_links_in_both_directions(self, tmp_path):
        registry, main, worktree = self._worktree(tmp_path)
        admin = main / '.git' / 'worktrees' / 'side'
        with (worktree / '.git').open('r+b') as handle:
            handle.write(b'gitdir: ../main/.git/worktrees/side\n')
            handle.truncate()
        (admin / 'gitdir').write_text('../../../../side/.git\n', encoding='utf-8')
        assert resolve_request_scope(registry, worktree).workspace_id == 'ws-main'

    def test_a_copied_gitfile_cannot_select_an_index(self, tmp_path):
        registry, _, worktree = self._worktree(tmp_path)
        other = tmp_path / 'copy'
        other.mkdir()
        (other / '.git').write_bytes((worktree / '.git').read_bytes())
        assert not resolve_request_scope(registry, other).resolved
        assert resolve_request_scope(registry, worktree).resolved

    @pytest.mark.parametrize('broken', ['gitdir', 'commondir', 'HEAD', 'main_head', 'oversize', 'two_lines'])
    def test_partial_or_conflicting_metadata_cannot_select_an_index(self, tmp_path, broken):
        registry, main, worktree = self._worktree(tmp_path)
        admin = main / '.git' / 'worktrees' / 'side'
        if broken == 'main_head':
            (main / '.git' / 'HEAD').unlink()
        elif broken == 'oversize':
            (admin / 'gitdir').write_bytes(b'x' * 100_000)
        elif broken == 'two_lines':
            with (admin / 'gitdir').open('ab') as handle:
                handle.write(b'not a path\n')
        elif broken == 'commondir':
            (admin / broken).write_text('../../elsewhere', encoding='utf-8')
        else:
            (admin / broken).unlink()
        assert not resolve_request_scope(registry, worktree).resolved

    @pytest.mark.parametrize('nested', ['repo', 'broken'])
    def test_no_inheritance_through_an_inner_repository(self, tmp_path, nested):
        registry, _, worktree = self._worktree(tmp_path)
        inner = worktree / 'docs'
        if nested == 'repo':
            _git(inner, 'init', '-q')
        else:
            (inner / '.git').write_text('gitdir: nowhere', encoding='utf-8')
        assert not resolve_request_scope(registry, inner).resolved

    def test_main_checkout_must_be_registered_at_its_own_root(self, tmp_path):
        outer = tmp_path / 'outer'
        main = _checkout(outer / 'main')
        register_workspace(_entry('ws-outer', outer, 'outer'))
        worktree = tmp_path / 'side'
        _git(main, 'worktree', 'add', '-q', '-b', 'side', str(worktree))
        assert not resolve_request_scope(load_registry(), worktree).resolved

    def test_an_embedded_worktree_uses_its_own_project_but_respects_disablement(self, tmp_path):
        registry, main, _ = self._worktree(tmp_path)
        outer = Path(registry.get('ws-other').root_path)
        worktree = outer / 'temporary'
        _git(main, 'worktree', 'add', '-q', '--detach', str(worktree))
        assert resolve_request_scope(registry, worktree / 'docs').workspace_id == 'ws-main'
        assert resolve_request_scope(registry, outer).workspace_id == 'ws-other'
        set_workspace_disabled('ws-other', True)
        assert resolve_request_scope(load_registry(), worktree).reason == 'workspace_disabled'
        set_workspace_disabled('ws-other', False)
        set_workspace_disabled('ws-main', True)
        assert not resolve_request_scope(load_registry(), worktree / 'docs').resolved

    def test_a_worktree_inside_the_main_checkout_still_needs_explicit_citations(self, tmp_path):
        registry, main, _ = self._worktree(tmp_path)
        nested = main / 'temporary'
        _git(main, 'worktree', 'add', '-q', '--detach', str(nested))
        current = resolve_request_scope(registry, nested / 'docs')
        assert current.workspace_id == 'ws-main' and current.from_worktree
        assert not resolve_request_scope(registry, main / 'docs').from_worktree

    def test_an_ordinary_nested_repository_keeps_its_registered_parent(self, tmp_path):
        registry, main, _ = self._worktree(tmp_path)
        inner = _checkout(main / 'docs' / 'design')
        current = resolve_request_scope(registry, inner / 'docs')
        assert current.workspace_id == 'ws-main' and not current.from_worktree

    def test_a_replaced_main_root_cannot_inherit_its_registration(self, tmp_path):
        from dataclasses import replace

        from daecore.workspace.filesystem import root_identity

        registry, _, worktree = self._worktree(tmp_path)
        entry = registry.get('ws-main')
        trusted = replace(entry, root_identity=root_identity(Path(entry.root_path)))
        assert resolve_request_scope(replace(registry, workspaces=(trusted,)), worktree).resolved
        stale = replace(entry, root_identity=root_identity(tmp_path))
        assert not resolve_request_scope(replace(registry, workspaces=(stale,)), worktree).resolved

    def test_redirected_git_administration_is_not_a_worktree_proof(self, tmp_path):
        from tests.core.test_rooted_file_read import _alias

        registry, main, worktree = self._worktree(tmp_path)
        admin = main / '.git' / 'worktrees' / 'side'
        moved = admin.with_name('redirected')
        admin.rename(moved)
        _alias(admin, moved)
        assert not resolve_request_scope(registry, worktree).resolved

    def test_unavailable_checkout_is_not_probed(self, tmp_path, monkeypatch):
        from dataclasses import replace

        registry, main, worktree = self._worktree(tmp_path)
        offline = replace(registry.get('ws-main'), availability='inaccessible')
        lstat = Path.lstat

        def checked(path):
            assert not path.is_relative_to(main)
            return lstat(path)

        monkeypatch.setattr(Path, 'lstat', checked)
        assert not resolve_request_scope(replace(registry, workspaces=(offline,)), worktree).resolved

    def test_a_worktree_of_an_unregistered_repository_keeps_the_plain_sentence(self, tmp_path):
        registry, _, worktree = self._worktree(tmp_path, register=False)
        scope = resolve_request_scope(registry, worktree)

        assert scope.display_name is None
        assert '`daecore add <path>` registers it' in scope.explain()

    def test_a_disabled_workspace_is_not_offered(self, tmp_path):
        _, _, worktree = self._worktree(tmp_path)
        set_workspace_disabled('ws-main', True)

        assert resolve_request_scope(load_registry(), worktree).display_name is None

    def test_a_registered_worktree_answers_for_itself(self, tmp_path):
        _, _, worktree = self._worktree(tmp_path)
        register_workspace(_entry('ws-side', worktree, 'side'))

        scope = resolve_request_scope(load_registry(), worktree)
        assert scope.resolved and scope.workspace_id == 'ws-side' and not scope.from_worktree
        set_workspace_disabled('ws-side', True)
        assert resolve_request_scope(load_registry(), worktree).reason == 'workspace_disabled'

    def test_a_folder_that_is_no_worktree_keeps_the_plain_sentence(self, tmp_path):
        registry, _, _ = self._worktree(tmp_path)
        plain = tmp_path / 'plain'
        plain.mkdir()

        assert resolve_request_scope(registry, plain).display_name is None

    def test_a_clone_is_not_a_worktree(self, tmp_path):
        registry, main, _ = self._worktree(tmp_path)
        clone = tmp_path / 'clone'
        _git(tmp_path, 'clone', '-q', str(main), str(clone))

        assert resolve_request_scope(registry, clone).display_name is None

    def test_an_undecodable_commondir_keeps_the_plain_sentence(self, tmp_path):
        registry, main, worktree = self._worktree(tmp_path)
        (main / '.git' / 'worktrees' / 'side' / 'commondir').write_bytes(b'\xff\xfe')

        scope = resolve_request_scope(registry, worktree)
        assert scope.reason == 'outside_registered_roots' and scope.display_name is None

    def test_a_malformed_git_file_is_refused_like_any_plain_folder(self, tmp_path):
        registry, _, _ = self._worktree(tmp_path)
        folder = tmp_path / 'odd'
        folder.mkdir()
        (folder / '.git').write_bytes(b'gitdir: \xff\n')

        scope = resolve_request_scope(registry, folder)
        assert scope.reason == 'outside_registered_roots' and scope.display_name is None

    @pytest.mark.skipif(os.name != 'nt', reason='only Windows folder names ignore case')
    def test_the_case_of_the_git_folder_does_not_lose_the_workspace(self, tmp_path):
        registry, _, worktree = self._worktree(tmp_path)
        with open(worktree / '.git', 'r+b') as gitfile:  # git hides this file, which refuses plain writes
            text = gitfile.read().replace(b'/.git/', b'/.GIT/')
            gitfile.seek(0)
            gitfile.write(text)

        assert resolve_request_scope(registry, worktree).display_name == 'widget'

    def test_a_bare_repository_has_no_checkout_to_name(self, tmp_path):
        registry, main, _ = self._worktree(tmp_path)
        bare = tmp_path / 'bare.git'
        _git(tmp_path, 'clone', '-q', '--bare', str(main), str(bare))
        worktree = tmp_path / 'from-bare'
        _git(bare, 'worktree', 'add', '-q', '-b', 'other', str(worktree))

        assert resolve_request_scope(registry, worktree).display_name is None


# ---------------------------------------------------------------------------
# Resolution from request evidence
# ---------------------------------------------------------------------------

class TestResolveRequestScope:
    def _registry(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "a", "repo-a"))
        register_workspace(_entry("ws-b", tmp_path / "b", "repo-b"))
        from daecore.workspace.registry import load_registry

        return load_registry()

    def test_a_root_resolves_to_its_workspace(self, tmp_path):
        reg = self._registry(tmp_path)
        scope = resolve_request_scope(reg, tmp_path / "a")
        assert (scope.state, scope.workspace_id) == ("resolved", "ws-a")

    def test_a_subdirectory_resolves_to_the_containing_workspace(self, tmp_path):
        reg = self._registry(tmp_path)
        deep = tmp_path / "a" / "src" / "pkg"
        deep.mkdir(parents=True)
        assert resolve_request_scope(reg, deep).workspace_id == "ws-a"

    def test_refresh_uses_the_same_containing_workspace_rule(
        self, tmp_path, monkeypatch,
    ):
        from daecore.cli.commands.retrieval.refresh_targets import (
            require_registered,
        )

        reg = self._registry(tmp_path)
        deep = tmp_path / "a" / "src" / "pkg"
        deep.mkdir(parents=True)
        monkeypatch.chdir(deep)
        assert require_registered(SimpleNamespace()) == reg.get("ws-a")

    def test_a_neutral_directory_is_unresolved_not_widened(self, tmp_path):
        reg = self._registry(tmp_path)
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        scope = resolve_request_scope(reg, outside)
        assert scope.state == "unresolved"
        assert scope.reason == "outside_registered_roots"

    def test_absent_evidence_is_unresolved(self, tmp_path):
        reg = self._registry(tmp_path)
        assert resolve_request_scope(reg, None).reason == "no_request_root"
        assert resolve_request_scope(reg, "   ").reason == "no_request_root"

    def test_relative_transport_evidence_is_unusable_not_daemon_relative(
        self, tmp_path, monkeypatch,
    ):
        reg = self._registry(tmp_path)
        monkeypatch.chdir(tmp_path / "a")
        scope = resolve_request_scope(reg, ".")
        assert scope.state == "unresolved"
        assert scope.reason == "unusable_request_root"

    def test_an_empty_registry_says_so(self, tmp_path):
        from daecore.workspace.registry import Registry

        scope = resolve_request_scope(Registry(), tmp_path)
        assert scope.reason == "no_workspaces_registered"

    def test_an_unreadable_registry_says_so(self, tmp_path):
        assert resolve_request_scope(None, tmp_path).reason == "registry_unreadable"

    def test_a_disabled_workspace_resolves_to_unresolved(self, tmp_path):
        self._registry(tmp_path)
        set_workspace_disabled("ws-a", True)
        from daecore.workspace.registry import load_registry

        scope = resolve_request_scope(load_registry(), tmp_path / "a")
        assert scope.reason == "workspace_disabled"
        # The refusal knows which workspace it is about — the remedy names it —
        # while the identity stays absent so the scope cannot act resolved.
        assert scope.display_name == "repo-a"
        assert scope.workspace_id is None

    def test_the_deepest_root_owns_a_nested_path(self, tmp_path):
        outer = tmp_path / "outer"
        inner = outer / "inner"
        register_workspace(_entry("ws-outer", outer, "outer"))
        register_workspace(_entry("ws-inner", inner, "inner"))
        from daecore.workspace.registry import load_registry

        reg = load_registry()
        assert resolve_request_scope(reg, inner / "x").workspace_id == "ws-inner"
        assert resolve_request_scope(reg, outer / "x").workspace_id == "ws-outer"

    def test_a_sibling_root_prefix_does_not_match(self, tmp_path):
        register_workspace(_entry("ws-a", tmp_path / "repo", "repo"))
        from daecore.workspace.registry import load_registry

        sibling = tmp_path / "repo-two"
        sibling.mkdir()
        scope = resolve_request_scope(load_registry(), sibling)
        assert scope.reason == "outside_registered_roots"

    def test_the_process_directory_is_ordinary_evidence(self, tmp_path, monkeypatch):
        self._registry(tmp_path)
        monkeypatch.chdir(tmp_path / "b")
        assert current_process_scope().workspace_id == "ws-b"

    def test_the_process_directory_outside_a_root_is_unresolved(
        self, tmp_path, monkeypatch,
    ):
        self._registry(tmp_path)
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        monkeypatch.chdir(outside)
        assert current_process_scope().reason == "outside_registered_roots"

    @pytest.mark.parametrize("failure", [OSError("unreadable"), ValueError("malformed")])
    def test_process_scope_preserves_registry_failure_reasons(self, monkeypatch, failure):
        from daecore.workspace import registry

        def unreadable():
            raise failure

        monkeypatch.setattr(registry, "load_registry", unreadable)
        assert current_process_scope().reason == "registry_unreadable"

    def test_process_scope_preserves_an_unusable_cwd_reason(self, tmp_path, monkeypatch):
        self._registry(tmp_path)

        def unavailable():
            raise OSError("cwd removed")

        monkeypatch.setattr(Path, "cwd", unavailable)
        assert current_process_scope().reason == "unusable_request_root"


# ---------------------------------------------------------------------------
# Corpus selection from request evidence
# ---------------------------------------------------------------------------

class TestCorpusSelectionFromRequest:
    @pytest.mark.parametrize('state', ['missing', 'inaccessible', 'catchup', 'removing'])
    def test_unavailable_corpus_is_excluded_from_all_current_and_named_selection(self, tmp_path, state):
        from dataclasses import replace

        from daecore.workspace.config_transaction import replace_workspace_if_current

        first = _entry('ws-a', tmp_path / 'a', 'repo-a')
        second = _entry('ws-b', tmp_path / 'b', 'repo-b')
        register_workspace(first)
        register_workspace(second)
        assert replace_workspace_if_current(first, replace(first, availability=state))
        assert server.resolve_workspace_selection('all').workspace_ids == ('ws-b',)
        selection = server.resolve_workspace_selection(cwd=str(tmp_path / 'a'))
        assert selection.reason == 'workspace_unavailable' and not selection.workspace_ids
        with pytest.raises(ValueError, match='unavailable'):
            server.resolve_workspace_selection(['repo-a'])

    def test_concurrent_requests_from_different_roots_stay_separate(self, tmp_path):
        for name in ('a', 'b', 'c'):
            register_workspace(_entry(f'ws-{name}', tmp_path / name, f'repo-{name}'))
        def resolve(name):
            return server.resolve_workspace_selection(cwd=str(tmp_path / name)).workspace_ids
        names = ['a', 'b', 'c'] * 12
        with ThreadPoolExecutor(max_workers=8) as pool:
            assert list(pool.map(resolve, names)) == [(f'ws-{name}',) for name in names]

    def test_absent_or_unmatched_request_directory_excludes_corpus(self, tmp_path):
        register_workspace(_entry('ws-a', tmp_path / 'a', 'repo-a'))
        outside = tmp_path / 'outside'
        outside.mkdir()
        for cwd, reason in ((None, 'no_request_root'), (str(outside), 'outside_registered_roots')):
            selection = server.resolve_workspace_selection(cwd=cwd)
            assert selection.state == 'unresolved'
            assert selection.workspace_ids == ()
            assert selection.reason == reason

    def test_an_empty_registry_selects_no_workspace_without_a_cause(self, tmp_path):
        # A fresh home is a memory-only setup, not a request that missed its workspace.
        for cwd in (None, str(tmp_path)):
            selection = server.resolve_workspace_selection(cwd=cwd)
            assert (selection.state, selection.workspace_ids, selection.reason) == ('pinned', (), None)

    def test_disabled_current_workspace_excludes_corpus_and_names_the_cause(self, tmp_path):
        register_workspace(_entry('ws-a', tmp_path / 'a', 'repo-a'))
        set_workspace_disabled('ws-a', True)
        selection = server.resolve_workspace_selection(cwd=str(tmp_path / 'a'))
        assert selection.state == 'unresolved'
        assert selection.workspace_ids == ()
        assert selection.reason == 'workspace_disabled'
        assert selection.display_name == 'repo-a'

    def test_an_unknown_name_is_named_by_position_and_never_repeated(self, tmp_path):
        register_workspace(_entry('ws-a', tmp_path / 'a', 'repo-a'))
        with pytest.raises(ValueError) as caught:
            server.resolve_workspace_selection(['repo-a', 'SECRET-7f3a is a sentence'])
        message = str(caught.value)
        assert 'SECRET' not in message
        # The position says which one, and the enabled names say what would work.
        assert message == 'workspaces[1] names no workspace; enabled workspaces: repo-a'

    def test_an_unknown_name_lists_enabled_workspaces_as_the_notice_does(self, tmp_path):
        for index in range(10):
            register_workspace(_entry(f'ws-{index}', tmp_path / f'r{index}', f'repo-{index:02d}'))
        with pytest.raises(ValueError) as caught:
            server.resolve_workspace_selection(['missing'])
        assert str(caught.value) == ('workspaces[0] names no workspace; enabled workspaces: repo-00, repo-01, '
                                     'repo-02, repo-03, repo-04, repo-05, repo-06, repo-07 and 2 more')

    @pytest.mark.parametrize('selector', ['all', ['alpha']])
    def test_unreadable_registry_never_widens_membership(self, monkeypatch, selector):
        from daecore.server import scoping
        monkeypatch.setattr(scoping, 'load_registry_or_none', lambda: None)
        # Typed apart from a bad request: an unreadable registry is Daecore's fault.
        with pytest.raises(scoping.WorkspaceRegistryUnavailable, match='registry could not be read') as caught:
            server.resolve_workspace_selection(selector)
        assert caught.value.code == 'workspace_registry_unavailable'


# ---------------------------------------------------------------------------
# Relay-side stamp (file-path import keeps the relay native-free invariant)
# ---------------------------------------------------------------------------

def _load_relay():
    relay_file = (
        Path(__file__).resolve().parents[2]
        / "src" / "daecore" / "relay.py"
    )
    spec = importlib.util.spec_from_file_location(
        "daecore_mcp_relay_scope_under_test", relay_file
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestRelayStampTransportMeta:
    def test_request_meta_merged_not_replaced(self):
        relay = _load_relay()
        frame = {
            "jsonrpc": "2.0", "id": 1, "method": "tools/call",
            "params": {"name": "recall_x", "arguments": {},
                       "_meta": {"progressToken": 9}},
        }
        relay._stamp_transport_meta(frame, cwd="C:/projects/wsA", episode=None)
        assert frame["params"]["_meta"] == {
            "progressToken": 9, "cwd": "C:/projects/wsA",
        }

    def test_request_without_params_gets_meta(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 2, "method": "tools/call"}
        relay._stamp_transport_meta(frame, cwd="C:/projects/wsB", episode=None)
        assert frame["params"] == {"_meta": {"cwd": "C:/projects/wsB"}}

    def test_notification_not_stamped(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "method": "notifications/initialized"}
        relay._stamp_transport_meta(frame)
        assert "params" not in frame

    def test_response_not_stamped(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 3, "result": {}}
        relay._stamp_transport_meta(frame)
        assert "params" not in frame

    def test_no_cwd_no_episode_is_noop(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                 "params": {"name": "x"}}
        relay._stamp_transport_meta(frame, cwd=None, episode=None)
        assert "_meta" not in frame["params"]

    def test_initialize_request_stamped(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 0, "method": "initialize",
                 "params": {"protocolVersion": "x"}}
        relay._stamp_transport_meta(frame, cwd="C:/projects/wsC", episode=None)
        assert frame["params"]["_meta"]["cwd"] == "C:/projects/wsC"

    def test_launch_cwd_captured_at_import(self):
        relay = _load_relay()
        assert relay._LAUNCH_CWD is None or isinstance(relay._LAUNCH_CWD, str)

    def test_episode_stamped_alongside_cwd(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {}}
        relay._stamp_transport_meta(frame, cwd="C:\\ws", episode="ep-test")
        meta = frame["params"]["_meta"]
        assert meta["cwd"] == "C:\\ws"
        assert meta["daecore/episode"] == "ep-test"

    def test_module_episode_is_stable_uuid(self):
        relay = _load_relay()
        assert isinstance(relay._EPISODE, str) and len(relay._EPISODE) == 36
        frame_a = {"jsonrpc": "2.0", "id": 1, "method": "x", "params": {}}
        frame_b = {"jsonrpc": "2.0", "id": 2, "method": "x", "params": {}}
        relay._stamp_transport_meta(frame_a)
        relay._stamp_transport_meta(frame_b)
        assert (frame_a["params"]["_meta"]["daecore/episode"]
                == frame_b["params"]["_meta"]["daecore/episode"])

    def test_episode_only_still_stamps(self):
        relay = _load_relay()
        frame = {"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}}
        relay._stamp_transport_meta(frame, cwd=None, episode="ep-solo")
        assert frame["params"]["_meta"] == {"daecore/episode": "ep-solo"}
