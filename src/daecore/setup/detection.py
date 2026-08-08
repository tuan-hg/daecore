"""Host detection — probe the filesystem for each adopter target.

The detector never prompts and never writes; it only inspects the
filesystem so the planner can decide which hosts to default-enable.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

# AGENTS.md detection is case-insensitive AND singular/plural-aware.
# Matches: AGENT.md, AGENTS.md, Agent.md, Agents.md, agent.md, agents.md.
AGENTS_MD_RE = re.compile(r'^[Aa][Gg][Ee][Nn][Tt][Ss]?\.md$')

# Directories the CLAUDE.md walker never descends into. Common build,
# cache, virtualenv, IDE-state, dependency, and test-fixture dirs that
# never carry an agent-authored CLAUDE.md - only representative samples,
# vendored copies, or generated artifacts that would corrupt their host
# corpus if a Daecore section were appended.
_CLAUDE_MD_SKIP_DIRS = frozenset({
    # VCS, virtualenvs, package managers.
    '.git', '.venv', 'venv', '__pycache__', 'node_modules', 'attic',
    # Build / dist / cache.
    'dist', 'build', 'target', '.next', '.nuxt', 'out', 'coverage', 'generated',
    '.tox', '.mypy_cache', '.pytest_cache', '.ruff_cache', '.cache',
    # IDE state.
    '.idea', '.vscode', '.gradle', '.terraform',
    # Test-data conventions. A CLAUDE.md inside these is always a sample
    # (often demonstrating an anti-pattern) - never authored instruction
    # content the workspace expects Daecore to manage.
    'fixtures', 'test-fixtures', '__fixtures__', 'examples',
})


@dataclass(frozen=True)
class HostSignal:
    """One host's detection result.

    `detected` is the boolean default-enable signal. `notes` is surfaced
    in the interactive TUI to explain *why* a host is on or off — e.g.
    "Detected `.claude/` directory" or "No `.cursor/` rule directory".
    """

    host: str
    detected: bool
    project_paths: tuple[Path, ...] = ()
    user_paths: tuple[Path, ...] = ()
    notes: tuple[str, ...] = ()


def detect_all(project_root: Path | None = None) -> dict[str, HostSignal]:
    """Run every host probe and return a dict keyed by host id.

    `project_root` defaults to CWD. User-home paths are derived from
    `Path.home()` regardless of the project root.
    """
    root = (project_root or Path.cwd()).resolve()
    home = Path.home()
    return {
        'agents_md': _detect_agents_md(root),
        'claude': _detect_claude(root),
        'claude_md': _detect_claude_md(root),
        'codex': _detect_codex(home, root),
        'cursor': _detect_cursor(root),
        'copilot': _detect_copilot(root),
    }


def _git_visible_claude_md_paths(root: Path) -> list[Path] | None:
    """Return authored ``CLAUDE.md`` paths from Git, or ``None`` on failure.

    The first query covers tracked and ordinary untracked files. The second
    includes ignored matches but asks Git to collapse wholly ignored trees to
    their scope root. That distinction matters on workspaces with multi-GB
    ignored evaluation corpora: recursively enumerating every ignored leaf can
    take tens of seconds even with a ``CLAUDE.md`` pathspec. An ignored
    ``CLAUDE.md`` file in a visible directory is returned directly; when a
    whole directory is ignored, its root-level ``CLAUDE.md`` is probed without
    walking the generated subtree. This preserves private operator instruction
    roots while keeping setup and Doctor bounded.
    ``None`` deliberately means "Git was unavailable", distinct from an
    authoritative empty result.
    """
    commands = (
        [
            'git', '-C', str(root), 'ls-files', '-z',
            '--cached', '--others', '--exclude-standard', '--',
            'CLAUDE.md', ':(glob)**/CLAUDE.md',
        ],
        [
            'git', '-C', str(root), 'ls-files', '-z',
            '--others', '--ignored', '--exclude-standard', '--directory', '--',
            'CLAUDE.md', ':(glob)**/CLAUDE.md',
        ],
    )
    # One shared budget across every git invocation: three sequential
    # per-call timeouts would let a slow filesystem hold setup/doctor for
    # 15 s with no spinner; the composed enumeration answers or fails within
    # a single bound.
    import time as _time

    deadline = _time.monotonic() + 7.5

    def _remaining() -> float:
        return max(0.5, deadline - _time.monotonic())

    outputs: list[bytes] = []
    for command in commands:
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                timeout=_remaining(),
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode != 0:
            return None
        outputs.append(result.stdout)
    # `ls-files` never descends into submodules (it reports the gitlink as one
    # collapsed entry the pathspec filters out), so tracked submodule content
    # needs its own query. `--recurse-submodules` excludes `--others`, hence a
    # separate cached-only pass — and it is best-effort: it fails on git
    # versions predating the flag, and losing it must not discard the two
    # authoritative queries above. Informal nested repositories (a `.git`
    # directory Git does not track) remain outside Git's visibility; only
    # their root-level CLAUDE.md is found, via the collapsed-directory probe.
    try:
        result = subprocess.run(
            [
                'git', '-C', str(root), 'ls-files', '-z',
                '--recurse-submodules', '--cached', '--',
                'CLAUDE.md', ':(glob)**/CLAUDE.md',
            ],
            capture_output=True,
            timeout=_remaining(),
            check=False,
        )
        if result.returncode == 0:
            outputs.append(result.stdout)
    except (OSError, subprocess.SubprocessError):
        pass

    matches: set[Path] = set()
    for raw_path in b'\0'.join(outputs).split(b'\0'):
        if not raw_path:
            continue
        decoded = os.fsdecode(raw_path)
        collapsed_scope = decoded.endswith(('/', '\\'))
        relative = Path(decoded.rstrip('/\\'))
        if any(part in _CLAUDE_MD_SKIP_DIRS for part in relative.parts[:-1]):
            continue
        candidate = root / relative
        if collapsed_scope:
            if relative.name in _CLAUDE_MD_SKIP_DIRS:
                continue
            candidate = candidate / 'CLAUDE.md'
        if candidate.is_symlink() or not candidate.is_file():
            continue
        matches.add(candidate)
    return sorted(matches)


def iter_claude_md_paths(root: Path) -> list[Path]:
    """Return authored `CLAUDE.md` files under ``root`` in sorted order.

    Shared between the detector (`_detect_claude_md`) and the uninstall
    enumerator. Git workspaces use targeted tracked, untracked, and ignored
    ``CLAUDE.md`` queries; generated and dependency directories are filtered
    without recursively scanning their contents. Non-Git workspaces use an
    iterative, symlink-safe fallback with the same standard directory
    exclusions. Permission errors skip only the unreadable subtree.
    """
    if not root.exists():
        return []
    root = root.resolve()
    git_paths = _git_visible_claude_md_paths(root)
    if git_paths is not None:
        return git_paths
    matches: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            entries = os.scandir(current)
        except OSError:
            continue
        with entries:
            for entry in entries:
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name in _CLAUDE_MD_SKIP_DIRS:
                            continue
                        stack.append(Path(entry.path))
                    elif entry.name == 'CLAUDE.md':
                        matches.append(Path(entry.path))
                except OSError:
                    continue
    matches.sort()
    return matches


def _detect_claude_md(root: Path) -> HostSignal:
    """Find every CLAUDE.md instruction file under the project root.

    Daecore manages a short marker-bounded section in each one (so install +
    uninstall are idempotent). Detection includes the project-root CLAUDE.md
    and every scoped CLAUDE.md under subdirectories, except common build /
    cache / IDE-state dirs that never carry authored instruction files.
    The host stays disabled when no CLAUDE.md exists anywhere — Daecore
    never sprinkles new CLAUDE.md files; it only joins ones the workspace
    already authors.
    """
    matches = iter_claude_md_paths(root)
    if not matches:
        return HostSignal(
            host='claude_md',
            detected=False,
            project_paths=(),
            notes=('No CLAUDE.md files at project root or any subdirectory.',),
        )
    return HostSignal(
        host='claude_md',
        detected=True,
        project_paths=tuple(matches),
        notes=(f'Detected {len(matches)} CLAUDE.md file(s) — section merge into each.',),
    )


def _detect_agents_md(root: Path) -> HostSignal:
    """Find all AGENT(s).md variants in repo root, preferring plural when both exist."""
    matches = sorted(
        p for p in root.iterdir() if p.is_file() and AGENTS_MD_RE.match(p.name)
    ) if root.exists() else []
    if not matches:
        return HostSignal(
            host='agents_md',
            detected=True,  # always default-enable; create AGENTS.md if absent
            project_paths=(root / 'AGENTS.md',),
            notes=('No AGENT(s).md present; will create AGENTS.md.',),
        )
    return HostSignal(
        host='agents_md',
        detected=True,
        project_paths=tuple(matches),
        notes=(f'Detected: {", ".join(m.name for m in matches)}',),
    )


def _detect_claude(root: Path) -> HostSignal:
    """Claude Code user-scope setup is installable even in fresh projects."""
    claude_dir = root / '.claude'
    if claude_dir.is_dir():
        return HostSignal(
            host='claude',
            detected=True,
            project_paths=(claude_dir,),
            notes=('Detected `.claude/` — rich hooks, settings, and user instructions.',),
        )
    return HostSignal(
        host='claude',
        detected=True,
        project_paths=(claude_dir,),
        notes=('No `.claude/` directory at project root; will create user-scope Claude hooks/settings/instructions.',),
    )


def _detect_codex(home: Path, root: Path) -> HostSignal:
    """Codex CLI uses `~/.codex/config.toml`; absence still allows install.

    Some workspaces also carry a project-local `.codex/config.toml`.
    Setup does not create that file, but it does surface an existing one
    so the planner can repair stale Daecore MCP blocks that would shadow
    the user-scope install.
    """
    codex_dir = home / '.codex'
    config_path = codex_dir / 'config.toml'
    project_config = root / '.codex' / 'config.toml'
    override = os.environ.get('CODEX_HOME')
    if override:
        codex_dir = Path(override).expanduser()
        config_path = codex_dir / 'config.toml'
    project_paths = (project_config,) if project_config.exists() else ()

    if codex_dir.is_dir() or config_path.exists():
        return HostSignal(
            host='codex',
            detected=True,
            project_paths=project_paths,
            user_paths=(config_path,),
            notes=(f'Detected `{config_path}`.',),
        )
    return HostSignal(
        host='codex',
        detected=False,
        project_paths=project_paths,
        user_paths=(config_path,),
        notes=('No `~/.codex/` directory; setup will create one if enabled.',),
    )


def _detect_cursor(root: Path) -> HostSignal:
    """Cursor uses `.cursor/rules/` for project-scope rules."""
    cursor_dir = root / '.cursor'
    rules_dir = cursor_dir / 'rules'
    if cursor_dir.is_dir():
        return HostSignal(
            host='cursor',
            detected=True,
            project_paths=(rules_dir / '00-daecore-memory-layer.mdc',),
            notes=('Detected `.cursor/` directory.',),
        )
    return HostSignal(
        host='cursor',
        detected=False,
        project_paths=(rules_dir / '00-daecore-memory-layer.mdc',),
        notes=('No `.cursor/` directory at project root.',),
    )


def _detect_copilot(root: Path) -> HostSignal:
    """Copilot reads `.github/copilot-instructions.md`.

    Mirrors the CLAUDE.md host: Daecore joins a copilot-instructions file the
    workspace already authors but never creates one on its own. Detecting on the
    mere presence of `.github/` (nearly every repo has it, e.g. for workflows)
    would sprinkle a daecore-branded — and, unlike CLAUDE.md/AGENTS.md, NOT
    conventionally git-excluded — instructions file into repos that never asked
    for one, and into their committed tree. Explicit `--host copilot` still
    opts in.
    """
    github_dir = root / '.github'
    instructions = github_dir / 'copilot-instructions.md'
    if instructions.exists():
        return HostSignal(
            host='copilot',
            detected=True,
            project_paths=(instructions,),
            notes=(f'Detected `{instructions.name}` — section merge into it.',),
        )
    return HostSignal(
        host='copilot',
        detected=False,
        project_paths=(instructions,),
        notes=('No `.github/copilot-instructions.md`; Daecore does not create one '
               '(pass --host copilot to opt in).',),
    )

def detect_project_scope_artefacts(project_root: Path) -> list[Path]:
    """Find project-scope artefacts that the user-scope default would have placed under home.

    Under the user-scope default, project-scope copies sit alongside the
    new user-scope install — hosts read both and fire hooks twice per
    turn. The hidden legacy auto-repair path removes the project-scope copies.
    """
    candidates = [
        project_root / '.claude' / 'hooks' / 'session' / 'session-daecore-first-banner.js',
        project_root / '.claude' / 'hooks' / 'session' / 'session-start-daecore-daemon.js',
        project_root / '.claude' / 'hooks' / 'prompt' / 'prompt-salience-relay.js',
        project_root / '.claude' / 'hooks' / 'post' / 'post-tooluse-salience-relay.js',
        project_root / '.claude' / 'hooks' / 'stop' / 'stop-daecore-write-nudge.js',
        project_root / '.claude' / 'hooks' / 'pre' / 'pre-daecore-subagent-reminder.js',
        project_root / '.claude' / 'hooks' / 'precompact' / 'precompact-salience-budget-reset.js',
        project_root / '.claude' / 'hooks' / 'lib' / 'daecore-client.js',
        project_root / '.claude' / 'hooks' / 'lib' / 'daecore-write-outbox.js',
        project_root / '.claude' / 'hooks' / 'lib' / 'daecore-dedup.js',
        project_root / '.claude' / 'hooks' / 'lib' / 'daecore-telemetry.js',
        project_root / '.cursor' / 'rules' / '00-daecore-memory-layer.mdc',
    ]
    return [p for p in candidates if p.exists()]
