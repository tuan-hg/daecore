"""One inventory of supported host integrations.

Every fact about what `daecore setup` manages lives here as data: the host
key, its display identity, its user-scoped root and detection probe, and the
exact artifact rows it installs. The planner renders plans from these rows,
the uninstaller unwinds exactly the same rows in reverse, and the host
drift/health surfaces read them — one declaration drives every consumer, so
those surfaces cannot disagree about what is managed.

All supported integration is user-scoped: rows resolve under each host's own
user configuration root, and no row may point into a project tree. Each host
receives the same two capabilities where its documented contract allows —
an installed rendering of the Continuity Constitution on the host's
user-scoped instruction surface, and the Daecore MCP server registration.
Hosts whose vendor contract cannot deliver one of the two
simply omit that row rather than approximating it through project files.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from daecore.paths import (
    claude_config_home,
    claude_user_mcp_config_path,
    codex_config_home,
    copilot_config_home,
)

CONSTITUTION_SECTION = 'daecore-continuity'
"""Marker-bounded section name for every markdown constitution rendering."""

_CONSTITUTION_TEMPLATE = 'constitution-section.md.tmpl'


REMOVAL_KINDS = frozenset({
    'delete-file', 'json-remove-by-key', 'json-remove-by-sentinel', 'markdown-remove-section', 'toml-remove-blocks',
})
"""The removal recipes uninstall implements."""


@dataclass(frozen=True)
class RemovalSpec:
    """How `daecore uninstall` backs one artifact out.

    Declared beside the install row rather than derived at uninstall time so
    setup/uninstall symmetry is a data fact the tests can pin exactly.
    """

    kind: str
    sentinels: tuple[str, ...] = ()
    json_paths: tuple[str, ...] = ()
    md_section: str | None = None


@dataclass(frozen=True)
class ArtifactSpec:
    """One managed target file under a host's user configuration root."""

    relpath: str
    """Installed path relative to the host root, POSIX-separated."""
    kind: str
    """Merge engine selector: `markdown-section`, `json-patch`,
    `toml-block`, or `whole-file-js`."""
    template: str
    """Packaged template path relative to the setup template root."""
    removal: RemovalSpec
    rationale: str
    """Uninstall report label for this artifact."""
    target: Callable[[], Path] | None = None
    """Optional absolute target when it is not below the host root."""
    additional_targets: Callable[[], tuple[Path, ...]] | None = None
    """Environment-dependent mirrors required by another host reader."""


@dataclass(frozen=True)
class HostSandbox:
    """A local security principal a host's own sandbox runs under.

    Some hosts execute commands as a separate account inside a sandbox and
    grant that account read access to profile folders, the Daecore home
    included. Declaring the principal here lets the private-posture
    inspection report such a grant as the host's sandbox reaching the
    daemon, named as such, instead of as exposure by an unknown trustee.
    Only a principal of the local machine's authority matches; a same-named
    account from a domain or another machine never inherits the recognition.
    """

    principal: str
    """Account or group name without any authority prefix."""
    label: str
    """How health, Doctor, and setup name the grant."""
    platform: str = 'nt'
    """The `os.name` on which this sandbox exists."""


@dataclass(frozen=True)
class HostIntegration:
    """One supported host: identity, detection, and its artifact rows."""

    key: str
    title: str
    summary: str
    """Picker description: what `daecore setup` writes for this host."""
    root: Callable[[], Path]
    detect: Callable[[], tuple[bool, str]]
    artifacts: tuple[ArtifactSpec, ...]
    sandboxes: tuple[HostSandbox, ...] = ()
    """Principals the host's own sandbox runs under, if it has one."""

    def artifact_path(self, artifact: ArtifactSpec) -> Path:
        if artifact.target is not None:
            return artifact.target()
        return self.root().joinpath(*artifact.relpath.split('/'))

    def artifact_paths(self, artifact: ArtifactSpec) -> tuple[Path, ...]:
        """Every concrete target for one declared artifact, without duplicates."""
        paths = [self.artifact_path(artifact)]
        if artifact.additional_targets is not None:
            paths.extend(artifact.additional_targets())
        unique = tuple(dict.fromkeys(paths))
        for path in unique:
            if not path.is_absolute():
                raise ValueError(
                    f'{self.key} user configuration target must be absolute; '
                    f'got {path}. Use an absolute host-home environment override.'
                )
        return unique


def _home() -> Path:
    return Path.home()


def _detect_claude() -> tuple[bool, str]:
    root = claude_config_home()
    registry = claude_user_mcp_config_path()
    # The shared setup skill creates ~/.claude/skills/daecore-management even without
    # Claude. That directory is our output, not evidence of this host.
    has_host_files = root.is_dir() and any(
        child.name != 'skills' or not child.is_dir()
        or any(skill.name != 'daecore-management' for skill in child.iterdir())
        for child in root.iterdir()
    )
    if has_host_files or registry.is_file():
        return True, f'Detected `{root}` — user rules and user-scope MCP.'
    return False, f'No Claude settings found in `{root}` or `{registry}`.'


def _detect_cursor() -> tuple[bool, str]:
    if (_home() / '.cursor').is_dir():
        return True, 'Detected `~/.cursor` — session hook and user MCP config.'
    return False, 'No `~/.cursor` directory.'


def _detect_codex() -> tuple[bool, str]:
    root = codex_config_home()
    if root.is_dir() or (root / 'config.toml').is_file():
        return True, f'Detected `{root}` — global AGENTS.md and MCP config.'
    return False, f'No `{root}` directory.'


def _detect_copilot() -> tuple[bool, str]:
    root = copilot_config_home()
    if root.is_dir():
        return True, (
            f'Detected `{root}` — shared by the Copilot CLI and the VS Code '
            'Copilot Agent Host.'
        )
    return False, f'No `{root}` directory.'


def _copilot_agent_host_mirror() -> tuple[Path, ...]:
    """Mirror MCP into the Agent Host's documented default user location.

    With no ``COPILOT_HOME`` override this is the primary target and is
    deduplicated.  With an override, the Copilot CLI reads the primary while
    the VS Code Agent Host continues to read ``~/.copilot``.
    """
    default = _home() / '.copilot' / 'mcp-config.json'
    primary = copilot_config_home() / 'mcp-config.json'
    return () if default == primary else (default,)


HOST_INTEGRATIONS: tuple[HostIntegration, ...] = (
    HostIntegration(
        key='claude',
        title='Claude Code',
        summary='continuity rule + MCP in the active user configuration',
        root=claude_config_home,
        detect=_detect_claude,
        artifacts=(
            # A dedicated user-level rules file loads unconditionally for
            # every project on the machine — a wholly Daecore-named file, so
            # no user-authored instruction file is ever section-merged.
            ArtifactSpec(
                relpath='rules/daecore-continuity.md',
                kind='markdown-section',
                template=_CONSTITUTION_TEMPLATE,
                removal=RemovalSpec(
                    kind='markdown-remove-section',
                    md_section=CONSTITUTION_SECTION,
                ),
                rationale='Daecore continuity rule for Claude Code',
            ),
            ArtifactSpec(
                relpath='.claude.json',
                kind='json-patch',
                template='claude-code/mcp.json.patch',
                removal=RemovalSpec(
                    kind='json-remove-by-key',
                    sentinels=('claude.mcp.daecore@1',),
                    json_paths=('/mcpServers/daecore',),
                ),
                rationale='Daecore MCP server entry in the Claude user profile',
                target=claude_user_mcp_config_path,
            ),
        ),
    ),
    HostIntegration(
        key='cursor',
        title='Cursor',
        summary='sessionStart continuity hook + user MCP config in ~/.cursor/',
        root=lambda: _home() / '.cursor',
        detect=_detect_cursor,
        artifacts=(
            # Cursor documents no user-scoped instruction file; its one
            # contract-backed user-scoped model-visible surface is the
            # sessionStart hook's `additional_context`. The owned script is
            # static — the constitution is baked in at render time, so the
            # rendering needs no Daecore process, CLI, or daemon.
            ArtifactSpec(
                relpath='hooks/daecore-continuity.js',
                kind='whole-file-js',
                template='cursor/daecore-continuity.js',
                removal=RemovalSpec(
                    kind='delete-file',
                    sentinels=('cursor.hooks.continuity@1',),
                ),
                rationale='Daecore continuity hook script for Cursor',
            ),
            ArtifactSpec(
                relpath='hooks.json',
                kind='json-patch',
                template='cursor/hooks.json.patch',
                removal=RemovalSpec(
                    kind='json-remove-by-sentinel',
                    sentinels=('cursor.hooks.continuity@1',),
                    json_paths=('/hooks/sessionStart',),
                ),
                rationale='Daecore sessionStart hook entry in Cursor hooks.json',
            ),
            ArtifactSpec(
                relpath='mcp.json',
                kind='json-patch',
                template='cursor/mcp.json.patch',
                removal=RemovalSpec(
                    kind='json-remove-by-key',
                    sentinels=('cursor.mcp.daecore@1',),
                    json_paths=('/mcpServers/daecore',),
                ),
                rationale='Daecore MCP server entry in Cursor mcp.json',
            ),
        ),
    ),
    HostIntegration(
        key='codex',
        title='Codex CLI',
        summary='continuity section in AGENTS.md + MCP server in config.toml',
        root=codex_config_home,
        detect=_detect_codex,
        artifacts=(
            # Codex reads `$CODEX_HOME/AGENTS.md` at the start of every run
            # as the first link of its instruction chain.
            ArtifactSpec(
                relpath='AGENTS.md',
                kind='markdown-section',
                template=_CONSTITUTION_TEMPLATE,
                removal=RemovalSpec(
                    kind='markdown-remove-section',
                    md_section=CONSTITUTION_SECTION,
                ),
                rationale='Daecore continuity section in Codex AGENTS.md',
            ),
            ArtifactSpec(
                relpath='config.toml',
                kind='toml-block',
                template='codex/config.toml.patch',
                removal=RemovalSpec(
                    kind='toml-remove-blocks',
                    sentinels=('codex.mcp_servers.daecore@1',),
                ),
                rationale='Daecore MCP blocks in Codex config.toml',
            ),
        ),
        # Codex's Windows sandbox runs commands as the CodexSandboxOffline
        # and CodexSandboxOnline accounts of the local CodexSandboxUsers
        # group and grants that group read access on profile folders, the
        # Daecore home among them; removing the grant is undone by Codex.
        sandboxes=(HostSandbox(principal='CodexSandboxUsers', label='Codex sandbox'),),
    ),
    HostIntegration(
        key='copilot',
        title='GitHub Copilot',
        summary='user instructions + MCP in ~/.copilot/ (MCP also read by VS Code)',
        root=copilot_config_home,
        detect=_detect_copilot,
        artifacts=(
            # The Copilot CLI loads user-level `copilot-instructions.md` in
            # every session regardless of project. The VS Code Copilot Agent
            # Host does not document reading this file; its supported tier
            # comes from the natively-read shared MCP configuration below.
            ArtifactSpec(
                relpath='copilot-instructions.md',
                kind='markdown-section',
                template=_CONSTITUTION_TEMPLATE,
                removal=RemovalSpec(
                    kind='markdown-remove-section',
                    md_section=CONSTITUTION_SECTION,
                ),
                rationale='Daecore continuity section in Copilot user instructions',
            ),
            ArtifactSpec(
                relpath='mcp-config.json',
                kind='json-patch',
                template='copilot/mcp-config.json.patch',
                removal=RemovalSpec(
                    kind='json-remove-by-key',
                    sentinels=('copilot.mcp.daecore@1',),
                    json_paths=('/mcpServers/daecore',),
                ),
                rationale='Daecore MCP server entry in Copilot mcp-config.json',
                additional_targets=_copilot_agent_host_mirror,
            ),
        ),
    ),
)

HOST_KEYS: tuple[str, ...] = tuple(entry.key for entry in HOST_INTEGRATIONS)
SKILL_DOCUMENTS = ('SKILL.md', 'references/connect-any-host.md',
                   'references/maintain.md', 'references/diagnose.md')

# Shared guidance is installed even when no automatic host adapter is selected.
# It is deliberately absent from HOST_KEYS, detection and the host picker.
SHARED_ARTIFACTS = HostIntegration(
    key='shared', title='Agent setup guidance', summary='user-level setup skill for any agent',
    root=_home, detect=lambda: (True, 'Daecore-owned guidance'),
    artifacts=tuple(
        ArtifactSpec(
            relpath=f'{directory}/{relative}', kind='skill-file', template=f'skill/{relative}',
            target=(lambda relative=relative: claude_config_home() / 'skills' / 'daecore-management' / relative)
            if directory == '.claude/skills/daecore-management' else None,
            removal=RemovalSpec(kind='delete-file', sentinels=('shared.skill.daecore-management@1',)),
            rationale=f'Daecore setup guidance ({directory}/{relative})',
        )
        for directory in ('.agents/skills/daecore-management', '.claude/skills/daecore-management')
        for relative in SKILL_DOCUMENTS
    ),
)
MANAGED_INTEGRATIONS = (*HOST_INTEGRATIONS, SHARED_ARTIFACTS)


def host_integration(key: str) -> HostIntegration:
    for entry in HOST_INTEGRATIONS:
        if entry.key == key:
            return entry
    raise ValueError(f'unknown host {key!r}; expected one of {HOST_KEYS}')


def host_sandboxes(
    managed_hosts: Iterable[str],
    *,
    platform: str = os.name,
) -> tuple[HostSandbox, ...]:
    """The sandbox principals of the managed hosts that exist on this platform.

    Recognition follows management, not detection: a host whose sandbox is
    present on the machine but which Daecore does not manage keeps reading
    as an unknown trustee.
    """
    managed = set(managed_hosts)
    return tuple(
        sandbox
        for entry in HOST_INTEGRATIONS
        if entry.key in managed
        for sandbox in entry.sandboxes
        if sandbox.platform == platform
    )


__all__ = [
    'CONSTITUTION_SECTION',
    'HOST_INTEGRATIONS',
    'HOST_KEYS',
    'MANAGED_INTEGRATIONS',
    'SHARED_ARTIFACTS',
    'REMOVAL_KINDS',
    'ArtifactSpec',
    'HostIntegration',
    'HostSandbox',
    'RemovalSpec',
    'host_integration',
    'host_sandboxes',
]
