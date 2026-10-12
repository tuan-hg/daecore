"""Naming a workspace: human names in, exactly one workspace out, or a refusal.

People type names, not identities. A name is accepted when it points at one
workspace and refused when it points at several — with every match printed as a
copyable qualified name, because picking one would scope the caller's work to a
checkout they did not mean. The internal identity stays out of ordinary output.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from daecore.workspace.identity import mint_workspace_id, qualified_name, short_suffix
from daecore.workspace.registry import Registry, WorkspaceEntry
from daecore.workspace.scope import (
    AmbiguousWorkspaceError,
    WorkspaceSelectorError,
    WorkspaceSuffixCollision,
    ambiguity_rows,
    command_argument,
    display_label,
    resolve_selector,
    selector_argument,
    workspace_at_root,
)


def _entry(wsid: str, name: str, root: str) -> WorkspaceEntry:
    return WorkspaceEntry(
        workspace_id=wsid, display_name=name, root_path=root,
        added_at="2026-06-20T00:00:00Z",
    )


def _registry(*entries) -> Registry:
    return Registry(workspaces=tuple(entries))


class TestUniqueNames:
    def test_a_unique_display_name_resolves(self):
        reg = _registry(_entry("ws-aaaaaaaa", "widget", "/srv/widget"))
        assert resolve_selector(reg, "widget").workspace_id == "ws-aaaaaaaa"

    def test_surrounding_whitespace_is_ignored(self):
        reg = _registry(_entry("ws-aaaaaaaa", "widget", "/srv/widget"))
        assert resolve_selector(reg, "  widget  ").workspace_id == "ws-aaaaaaaa"

    def test_a_full_identity_resolves(self):
        wsid = mint_workspace_id()
        reg = _registry(_entry(wsid, "widget", "/srv/widget"))
        assert resolve_selector(reg, wsid).workspace_id == wsid

    def test_an_unregistered_identity_is_refused(self):
        reg = _registry(_entry(mint_workspace_id(), "widget", "/srv/widget"))
        with pytest.raises(WorkspaceSelectorError, match="not registered"):
            resolve_selector(reg, mint_workspace_id())

    def test_an_unknown_name_is_refused(self):
        reg = _registry(_entry("ws-aaaaaaaa", "widget", "/srv/widget"))
        with pytest.raises(WorkspaceSelectorError, match="not registered"):
            resolve_selector(reg, "gadget")

    def test_a_blank_selector_is_refused(self):
        reg = _registry(_entry("ws-aaaaaaaa", "widget", "/srv/widget"))
        with pytest.raises(WorkspaceSelectorError, match="blank"):
            resolve_selector(reg, "   ")

    def test_a_display_name_shaped_like_an_identity_still_resolves(self):
        # A folder can be named `ws-something`. The shape check is a fast path
        # to the id lookup, not a refusal to consider the name.
        wsid = mint_workspace_id()
        reg = _registry(_entry(wsid, "ws-widget", "/srv/ws-widget"))
        assert resolve_selector(reg, "ws-widget").workspace_id == wsid

    def test_a_display_name_containing_at_still_resolves(self):
        # A folder can be named `service@v2`. The qualified split is a first
        # interpretation, not a refusal to consider the literal name.
        reg = _registry(_entry("ws-aaaaaaaa", "service@v2", "/srv/service@v2"))
        assert resolve_selector(reg, "service@v2").workspace_id == "ws-aaaaaaaa"

    def test_a_real_qualified_match_wins_over_a_literal_at_name(self):
        # When a token parses as NAME@SUFFIX and that qualified form matches,
        # the qualified reading wins — it is the copyable form our own
        # refusals print.
        wsid = mint_workspace_id()
        reg = _registry(
            _entry(wsid, "service", "/srv/service"),
            _entry("ws-bbbbbbbb", f"service@{short_suffix(wsid)}", "/srv/other"),
        )
        token = qualified_name("service", wsid)
        assert resolve_selector(reg, token).workspace_id == wsid

    def test_an_empty_registry_says_nothing_is_registered(self):
        with pytest.raises(WorkspaceSelectorError, match="no workspaces are registered"):
            resolve_selector(_registry(), "widget")


class TestCollidingNames:
    def _colliding(self):
        a = _entry(mint_workspace_id(), "widget", "/srv/one/widget")
        b = _entry(mint_workspace_id(), "widget", "/srv/two/widget")
        return _registry(a, b), a, b

    def test_a_colliding_name_refuses_instead_of_choosing(self):
        reg, _a, _b = self._colliding()
        with pytest.raises(AmbiguousWorkspaceError) as excinfo:
            resolve_selector(reg, "widget")
        assert "matches 2 workspaces" in str(excinfo.value)

    def test_the_refusal_carries_every_match(self):
        reg, a, b = self._colliding()
        with pytest.raises(AmbiguousWorkspaceError) as excinfo:
            resolve_selector(reg, "widget")
        ids = {entry.workspace_id for entry in excinfo.value.matches}
        assert ids == {a.workspace_id, b.workspace_id}

    def test_the_refusal_prints_copyable_qualified_names_with_roots(self):
        reg, a, b = self._colliding()
        with pytest.raises(AmbiguousWorkspaceError) as excinfo:
            resolve_selector(reg, "widget")
        rows = dict(ambiguity_rows(excinfo.value.matches))
        assert rows[qualified_name("widget", a.workspace_id)] == a.root_path
        assert rows[qualified_name("widget", b.workspace_id)] == b.root_path

    def test_a_qualified_name_selects_one_of_them(self):
        reg, a, b = self._colliding()
        picked = resolve_selector(reg, qualified_name("widget", b.workspace_id))
        assert picked.workspace_id == b.workspace_id
        picked = resolve_selector(reg, qualified_name("widget", a.workspace_id))
        assert picked.workspace_id == a.workspace_id

    def test_a_qualified_name_with_an_unknown_suffix_is_refused(self):
        reg, _a, _b = self._colliding()
        with pytest.raises(WorkspaceSelectorError, match="not registered"):
            resolve_selector(reg, "widget@zzzzzzzz")

    def test_a_suffix_collision_is_an_integrity_failure_not_a_tie(self):
        # Two identities sharing a suffix cannot both be named; refusing is the
        # only honest outcome, and it is refused before any match is attempted.
        shared = "ws-abcdefgh"
        twin = "ws-abcdefghij"
        assert short_suffix(shared) == short_suffix(twin)
        reg = _registry(
            _entry(shared, "widget", "/srv/one"),
            _entry(twin, "gadget", "/srv/two"),
        )
        with pytest.raises(WorkspaceSuffixCollision, match="identity space"):
            resolve_selector(reg, "gadget")


class TestDisplayLabels:
    def test_a_unique_name_is_shown_plainly(self):
        entry = _entry(mint_workspace_id(), "widget", "/srv/widget")
        reg = _registry(entry)
        assert display_label(entry, reg) == "widget"

    def test_a_colliding_name_is_shown_qualified(self):
        a = _entry(mint_workspace_id(), "widget", "/srv/one/widget")
        b = _entry(mint_workspace_id(), "widget", "/srv/two/widget")
        reg = _registry(a, b)
        assert display_label(a, reg) == qualified_name("widget", a.workspace_id)

    def test_without_a_registry_the_name_stands_alone(self):
        entry = _entry(mint_workspace_id(), "widget", "/srv/widget")
        assert display_label(entry) == "widget"

    def test_the_internal_identity_is_not_in_the_label(self):
        entry = _entry(mint_workspace_id(), "widget", "/srv/widget")
        assert entry.workspace_id not in display_label(entry, _registry(entry))

    def test_a_name_with_spaces_is_quoted_in_a_command(self):
        entry = _entry(mint_workspace_id(), "repo a", "/srv/repo a")
        assert selector_argument(entry, _registry(entry)) == (
            "'repo a'"
        )

    def test_a_path_with_spaces_is_quoted_as_one_argument(self):
        assert command_argument("C:/work/repo a") == (
            "'C:/work/repo a'"
        )


class TestRootLookup:
    def test_an_exact_root_matches(self, tmp_path):
        root = tmp_path / "widget"
        root.mkdir()
        reg = _registry(_entry("ws-aaaaaaaa", "widget", str(root)))
        assert workspace_at_root(reg, root).workspace_id == "ws-aaaaaaaa"

    def test_a_subdirectory_is_not_an_exact_root(self, tmp_path):
        root = tmp_path / "widget"
        (root / "docs").mkdir(parents=True)
        reg = _registry(_entry("ws-aaaaaaaa", "widget", str(root)))
        assert workspace_at_root(reg, root / "docs") is None

    def test_a_differently_spelled_path_still_matches(self, tmp_path):
        # The same directory reached through `.`/`..` and a trailing separator
        # is the same root; resolution, not string equality, decides.
        root = tmp_path / "widget"
        (root / "docs").mkdir(parents=True)
        reg = _registry(_entry("ws-aaaaaaaa", "widget", str(root)))
        indirect = Path(f"{root}{os.sep}docs{os.sep}..{os.sep}")
        assert workspace_at_root(reg, indirect).workspace_id == "ws-aaaaaaaa"

    def test_an_unusable_path_matches_nothing(self):
        reg = _registry(_entry("ws-aaaaaaaa", "widget", "/srv/widget"))
        assert workspace_at_root(reg, None) is None


@pytest.mark.skipif(os.name != 'nt', reason='PowerShell literal argument boundary')
def test_copyable_arguments_preserve_shell_metacharacters(tmp_path):
    import json
    import shutil
    import subprocess

    from daecore.subprocesses import no_window_kwargs

    values = [r"C:\work\A&B", "C:\\O'Brien\\$notes`", 'x; Write-Output injected', 'spaces and "quotes"']
    script = tmp_path / 'arguments.ps1'
    script.write_text('function Show-Arguments { ConvertTo-Json -Compress -InputObject @($args) }\n'
                      + 'Show-Arguments ' + ' '.join(command_argument(value) for value in values), encoding='utf-8')
    result = subprocess.run([shutil.which('pwsh') or 'powershell', '-NoProfile', '-File', str(script)],
                            capture_output=True, text=True, check=True, **no_window_kwargs())
    assert json.loads(result.stdout) == values
