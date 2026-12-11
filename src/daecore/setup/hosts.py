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

from daecore import file_probe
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
    'jsonc-remove-by-key', 'yaml-remove-by-key', 'markdown-remove-section-keep-file',
})
"""The removal recipes uninstall implements. The keep-file recipe and the YAML
one never delete an emptied file: both serve files a host created."""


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


def shares_file(removal_kind: str) -> bool:
    """Whether other programs also write a target. Only a file Daecore owns outright is deleted whole on
    removal; every other target holds Daecore's entry beside content that is not Daecore's."""
    return removal_kind != 'delete-file'


@dataclass(frozen=True)
class ArtifactSpec:
    """One managed target file under a host's user configuration root."""

    relpath: str
    """Installed path relative to the host root, POSIX-separated. With `target`
    set this is only the row's label."""
    kind: str
    """Merge engine selector: `markdown-section`, a `<syntax>-patch` for JSON,
    JSONC or YAML, `toml-block`, `whole-file-js`, or `skill-file`."""
    template: str
    """Packaged template path relative to the setup template root."""
    removal: RemovalSpec
    rationale: str
    """Uninstall report label for this artifact."""
    target: Callable[[], Path] | None = None
    """Optional absolute target when it is not below the host root."""
    additional_targets: Callable[[], tuple[Path, ...]] | None = None
    """Environment-dependent mirrors required by another host reader."""
    applies: Callable[[], bool] | None = None
    """Whether the artifact exists in the current environment. One that does
    not declares no target, so a recorded copy of it is retired."""
    host_creates: bool = False
    """The host writes this file with its own defaults while it is absent, so
    setup edits an existing one and never creates it."""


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
        if artifact.applies is not None and not artifact.applies():
            return ()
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


def _xdg_config_home() -> Path:
    xdg = os.environ.get('XDG_CONFIG_HOME', '').strip()
    return Path(xdg).expanduser() if xdg else _home() / '.config'


def opencode_config_home() -> Path:
    """OpenCode's user-level root; never select a project configuration."""
    override = os.environ.get('OPENCODE_CONFIG_DIR', '').strip()
    if override:
        return Path(override).expanduser()
    return _opencode_global_home()


def _opencode_global_home() -> Path:
    return _xdg_config_home() / 'opencode'


def opencode_config_path() -> Path:
    root = opencode_config_home()
    # Keep resolution usable for removal even when setup refuses mixed layers.
    names = ('opencode.jsonc', 'opencode.json')
    if root.resolve() == _opencode_global_home().resolve():
        names += ('config.json',)
    return next((root / name for name in names
                 if file_probe.path_is_file(root / name)), root / 'opencode.json')


def validate_opencode_configuration(target: Path) -> None:
    """Do not shadow an unreviewed user layer or replace its instructions."""
    from daecore.setup.merge.types import SetupError

    global_root = _opencode_global_home()
    candidates = [global_root / name for name in ('config', 'config.json', 'opencode.json', 'opencode.jsonc')]
    candidates.extend(target.parent / name for name in ('opencode.json', 'opencode.jsonc'))
    others = sorted({path for path in candidates if file_probe.path_exists(path) and path.resolve() != target.resolve()})
    if others:
        paths = ', '.join(str(path) for path in [target, *others])
        raise SetupError(
            f'OpenCode would load multiple user configuration files: {paths}. '
            'Consolidate the user settings into one supported file or connect Daecore manually; '
            'setup cannot preserve inherited instructions and server ownership across these layers.'
        )


def _detect_opencode() -> tuple[bool, str]:
    root = opencode_config_home()
    found = any(file_probe.path_is_file(root / name) for name in ('opencode.json', 'opencode.jsonc', 'config.json', 'AGENTS.md'))
    return found, f'OpenCode user configuration: `{root}`.'


def _antigravity_home() -> Path:
    # Released CLI versions migrate the older antigravity-cli customization
    # directory here. Own the stable files so refresh and removal still find them.
    return _home() / '.gemini' / 'config'


def _detect_antigravity() -> tuple[bool, str]:
    root = _antigravity_home()
    found = file_probe.path_is_dir(root) or file_probe.path_is_dir(_home() / '.gemini' / 'antigravity-cli')
    return found, f'Antigravity user configuration: `{root}`.'


def devin_config_home() -> Path:
    """Devin's user configuration root, shared by the CLI and Devin Desktop."""
    if os.name == 'nt':
        appdata = os.environ.get('APPDATA', '').strip()
        return (Path(appdata) if appdata else _home() / 'AppData' / 'Roaming') / 'devin'
    return _xdg_config_home() / 'devin'


def _devin_rule_path() -> Path:
    # Rule files load from the home directory, not the configuration root.
    return _home() / '.devin' / 'rules' / 'daecore-continuity.md'


def _detect_devin() -> tuple[bool, str]:
    root = devin_config_home()
    # Devin writes config.json on first run; setup can create the folder itself.
    return file_probe.path_is_file(root / 'config.json'), f'Devin user configuration: `{root}`.'


def hermes_home() -> Path:
    """Hermes's user data home. `HERMES_HOME` selects it, which is also how
    Hermes selects a profile, so setup manages the one home that names."""
    override = os.environ.get('HERMES_HOME', '').strip()
    if override:
        return Path(os.path.expandvars(override)).expanduser()
    if os.name == 'nt':
        local = os.environ.get('LOCALAPPDATA', '').strip()
        return (Path(local) if local else _home() / 'AppData' / 'Local') / 'hermes'
    return _home() / '.hermes'


def _hermes_initialized() -> bool:
    # Hermes's installer writes config.yaml. The folder alone proves nothing:
    # setup's own skill copy would create it.
    return file_probe.path_is_file(hermes_home() / 'config.yaml')


def _detect_hermes() -> tuple[bool, str]:
    root = hermes_home()
    if _hermes_initialized():
        return True, f'Detected `{root}` — continuity section in SOUL.md and MCP server in config.yaml.'
    return False, f'No Hermes configuration in `{root}`; start Hermes once first.'


def _detect_claude() -> tuple[bool, str]:
    root = claude_config_home()
    registry = claude_user_mcp_config_path()
    # The shared setup skill creates ~/.claude/skills/daecore-management even without
    # Claude. That directory is our output, not evidence of this host.
    has_host_files = file_probe.path_is_dir(root) and any(
        child.name != 'skills' or not file_probe.path_is_dir(child)
        or any(skill.name != 'daecore-management' for skill in child.iterdir())
        for child in root.iterdir()
    )
    if has_host_files or file_probe.path_is_file(registry):
        return True, f'Detected `{root}` — user rules and user-scope MCP.'
    return False, f'No Claude settings found in `{root}` or `{registry}`.'


def _detect_cursor() -> tuple[bool, str]:
    if file_probe.path_is_dir(_home() / '.cursor'):
        return True, 'Detected `~/.cursor` — session hook, rule and user MCP config.'
    return False, 'No `~/.cursor` directory.'


def _detect_codex() -> tuple[bool, str]:
    root = codex_config_home()
    if file_probe.path_is_dir(root) or file_probe.path_is_file(root / 'config.toml'):
        return True, f'Detected `{root}` — global AGENTS.md and MCP config.'
    return False, f'No `{root}` directory.'


def _detect_copilot() -> tuple[bool, str]:
    root = copilot_config_home()
    if file_probe.path_is_dir(root):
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


def _copilot_home_overridden() -> bool:
    """Whether ``COPILOT_HOME`` is set, which stops Copilot reading ``~/.agents/skills``.

    Since Copilot CLI 1.0.66 an override makes Copilot read that home's
    ``skills`` folder instead. Copilot documents no exception for an override
    naming the default home, so the override decides, not a changed path.
    Without one, Copilot reads the shared copy and needs no second. (The MCP
    mirror above compares paths: it concerns which file the Agent Host reads.)
    """
    return bool(os.environ.get('COPILOT_HOME', '').strip())


SKILL_DOCUMENTS = ('SKILL.md', 'references/connect-any-host.md',
                   'references/maintain.md', 'references/diagnose.md')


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
        title='Grok Build (Cursor)',
        summary='continuity hook and rule + user MCP config in ~/.cursor/',
        root=lambda: _home() / '.cursor',
        detect=_detect_cursor,
        artifacts=(
            # Grok Build's desktop app documents no user-scoped instruction
            # file; its one contract-backed user-scoped model-visible surface
            # is the sessionStart hook's `additional_context`. The owned script is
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
                rationale='Daecore continuity hook script for Grok Build',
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
                rationale='Daecore sessionStart hook entry in Grok Build hooks.json',
            ),
            # Grok Build's terminal app runs that hook but discards what a
            # session-start hook prints. It loads plain Markdown rules from
            # `~/.cursor/rules/` in every session through its Cursor
            # compatibility settings, which also read `mcp.json`, so turning
            # that compatibility off drops the instructions with the tools. The
            # desktop app reads only `.mdc` rules and ignores this file.
            ArtifactSpec(
                relpath='rules/daecore-continuity.md', kind='skill-file',
                template='cursor/continuity.md',
                removal=RemovalSpec(kind='delete-file', sentinels=('cursor.rules.continuity@1',)),
                rationale='Daecore continuity rule for the Grok Build terminal app',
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
                rationale='Daecore MCP server entry in Grok Build mcp.json',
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
            # The Copilot CLI loads user-level `instructions/*.instructions.md`
            # files without an `applyTo` pattern in every session, beside the
            # user's own `copilot-instructions.md`, so Daecore keeps a wholly
            # Daecore-named file there and never section-merges the user's.
            # The VS Code Copilot Agent Host does not document reading these
            # files; its supported tier comes from the natively-read shared
            # MCP configuration below.
            ArtifactSpec(
                relpath='instructions/daecore-continuity.instructions.md',
                kind='markdown-section',
                template=_CONSTITUTION_TEMPLATE,
                removal=RemovalSpec(
                    kind='markdown-remove-section',
                    md_section=CONSTITUTION_SECTION,
                ),
                rationale='Daecore continuity instructions for GitHub Copilot',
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
            # With COPILOT_HOME set, Copilot reads its own home's skills
            # folder instead of the shared ~/.agents/skills copy. The copy is
            # Copilot's, so it is written only when Copilot is wired.
            *(
                ArtifactSpec(
                    relpath=f'skills/daecore-management/{relative}', kind='skill-file',
                    template=f'skill/{relative}',
                    removal=RemovalSpec(kind='delete-file', sentinels=('shared.skill.daecore-management@1',)),
                    rationale=f'Daecore setup guidance for Copilot (skills/daecore-management/{relative})',
                    applies=_copilot_home_overridden,
                )
                for relative in SKILL_DOCUMENTS
            ),
        ),
    ),
    HostIntegration(
        key='opencode', title='OpenCode',
        summary='continuity instructions + MCP in the user configuration',
        root=opencode_config_home, detect=_detect_opencode,
        artifacts=(
            ArtifactSpec(
                relpath='daecore-continuity.md', kind='markdown-section',
                template=_CONSTITUTION_TEMPLATE,
                removal=RemovalSpec(kind='markdown-remove-section', md_section=CONSTITUTION_SECTION),
                rationale='Daecore continuity instructions for OpenCode',
            ),
            ArtifactSpec(
                relpath='opencode.json', kind='jsonc-patch', template='opencode/config.json.patch',
                target=opencode_config_path,
                removal=RemovalSpec(kind='jsonc-remove-by-key',
                                    sentinels=('opencode.mcp.daecore@1', 'opencode.instructions.continuity@1'),
                                    json_paths=('/mcp/daecore', '/instructions')),
                rationale='Daecore MCP and instruction reference in OpenCode',
            ),
        ),
    ),
    HostIntegration(
        key='antigravity', title='Antigravity CLI',
        summary='Shared user continuity rule + MCP configuration',
        root=_antigravity_home, detect=_detect_antigravity,
        artifacts=(
            ArtifactSpec(
                relpath='rules/daecore-continuity.md', kind='skill-file',
                template='antigravity/continuity.md',
                removal=RemovalSpec(kind='delete-file', sentinels=('antigravity.rules.continuity@1',)),
                rationale='Daecore always-on rule for Antigravity CLI',
            ),
            ArtifactSpec(
                relpath='mcp_config.json', kind='jsonc-patch', template='antigravity/mcp.json.patch',
                removal=RemovalSpec(kind='jsonc-remove-by-key',
                                    sentinels=('antigravity.mcp.daecore@1',),
                                    json_paths=('/mcpServers/daecore',)),
                rationale='Daecore MCP entry shared by Antigravity clients',
            ),
            *(ArtifactSpec(
                relpath=f'skills/daecore-management/{relative}', kind='skill-file',
                template=f'skill/{relative}',
                removal=RemovalSpec(kind='delete-file', sentinels=('shared.skill.daecore-management@1',)),
                rationale='Daecore setup guidance for Antigravity CLI',
            ) for relative in SKILL_DOCUMENTS),
        ),
    ),
    HostIntegration(
        key='devin', title='Devin CLI',
        summary='always-on continuity rule + user MCP configuration',
        root=devin_config_home, detect=_detect_devin,
        artifacts=(
            # A wholly Daecore-named rule: the global AGENTS.md is the user's,
            # and `read_config_from.agents_standard = false` stops it loading.
            # Devin also reads the shared ~/.agents/skills copy, so it needs no
            # skill row of its own.
            ArtifactSpec(
                relpath='.devin/rules/daecore-continuity.md', kind='skill-file',
                template='devin/continuity.md',
                removal=RemovalSpec(kind='delete-file', sentinels=('devin.rules.continuity@1',)),
                rationale='Daecore always-on rule for Devin CLI',
                target=_devin_rule_path,
            ),
            ArtifactSpec(
                relpath='mcp_config.json', kind='jsonc-patch', template='devin/mcp.json.patch',
                removal=RemovalSpec(kind='jsonc-remove-by-key',
                                    sentinels=('devin.mcp.daecore@1',),
                                    json_paths=('/mcpServers/daecore',)),
                rationale='Daecore MCP entry for Devin CLI',
            ),
        ),
    ),
    HostIntegration(
        key='hermes', title='Hermes Agent',
        summary='continuity section in SOUL.md + MCP server in config.yaml',
        root=hermes_home, detect=_detect_hermes,
        artifacts=(
            # SOUL.md is the one file Hermes loads into every session whatever
            # the working directory, and Hermes has no rules folder beside it,
            # so the continuity text is a bounded section in the user's file.
            # Hermes writes its default persona only while SOUL.md is absent.
            ArtifactSpec(
                relpath='SOUL.md', kind='markdown-section', template=_CONSTITUTION_TEMPLATE,
                removal=RemovalSpec(kind='markdown-remove-section-keep-file', md_section=CONSTITUTION_SECTION),
                rationale='Daecore continuity section in Hermes SOUL.md',
                host_creates=True,
            ),
            ArtifactSpec(
                relpath='config.yaml', kind='yaml-patch', template='hermes/config.yaml.patch',
                removal=RemovalSpec(kind='yaml-remove-by-key',
                                    sentinels=('hermes.mcp.daecore@1',),
                                    json_paths=('/mcp_servers/daecore',)),
                rationale='Daecore MCP server entry in Hermes config.yaml',
                host_creates=True,
            ),
            # Hermes reads its own skills folder and not the shared
            # ~/.agents/skills copy. The copy waits for Hermes's own files, so
            # setup never makes a Hermes home for someone who has none.
            *(ArtifactSpec(
                relpath=f'skills/daecore-management/{relative}', kind='skill-file',
                template=f'skill/{relative}',
                removal=RemovalSpec(kind='delete-file', sentinels=('shared.skill.daecore-management@1',)),
                rationale='Daecore setup guidance for Hermes Agent',
                applies=_hermes_initialized,
            ) for relative in SKILL_DOCUMENTS),
        ),
    ),
)

HOST_KEYS: tuple[str, ...] = tuple(entry.key for entry in HOST_INTEGRATIONS)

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
    'hermes_home',
    'host_integration',
    'host_sandboxes',
]
