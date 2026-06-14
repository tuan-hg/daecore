"""Global multi-project registry at `~/.daecore/config.toml`.

Every workspace absorbed via `daecore absorb` is recorded here:
`{project_id, display_name, root_path, git_remote, sources_origin, added_at}`.
The *presence* of this file flips daecore into global-index mode — one
`~/.daecore/index.db` tagged by `project_id` — instead of the per-repo
default. A repo with no registry stays single-repo (unchanged behavior).

Read uses stdlib `tomllib`; write uses a small escaped emitter so this
module carries no third-party dependency (the daemon, which only reads,
must work without `tomlkit`).
"""
from __future__ import annotations

import hashlib
import tomllib
from dataclasses import dataclass
from pathlib import Path

from daecore.paths import home

REGISTRY_VERSION = 1


@dataclass(frozen=True)
class ProjectEntry:
    """One absorbed workspace in the registry."""

    project_id: str
    display_name: str
    root_path: str
    git_remote: str | None = None
    # How the project's sources are resolved at index time:
    # 'toml' = the repo ships a daecore.toml; 'autodetect' = inferred.
    sources_origin: str = "autodetect"
    added_at: str = ""


@dataclass(frozen=True)
class Registry:
    """The set of registered projects + registry-format version."""

    projects: tuple[ProjectEntry, ...] = ()
    registry_version: int = REGISTRY_VERSION

    def get(self, project_id: str) -> ProjectEntry | None:
        for p in self.projects:
            if p.project_id == project_id:
                return p
        return None

    def by_root(self, root_path: str) -> ProjectEntry | None:
        target = _norm_path(root_path)
        for p in self.projects:
            if _norm_path(p.root_path) == target:
                return p
        return None

    def roots(self) -> tuple[Path, ...]:
        """Resolved registered root paths (containment checks consult these)."""
        return tuple(Path(p.root_path) for p in self.projects)

    def signature(self) -> str:
        """Stable hash of registry membership (project ids + roots + origins).

        Folded into the global index's `config_hash` (with embedder + schema
        version) so adding/removing a project invalidates the index and the
        next open rebuilds every registered project from the registry. Does
        NOT hash a project's resolved sources — `daecore refresh` rebuilds the
        whole global index on demand and the per-source mtime check covers
        file edits.
        """
        material = "|".join(
            f"{p.project_id}::{_norm_path(p.root_path)}::{p.git_remote or ''}"
            f"::{p.sources_origin}"
            for p in sorted(self.projects, key=lambda e: e.project_id)
        )
        return hashlib.sha256(
            f"v{self.registry_version}|{material}".encode("utf-8")
        ).hexdigest()[:16]


def _norm_path(p: str | Path) -> str:
    return str(Path(p)).replace("\\", "/").rstrip("/").lower()


def registry_path() -> Path:
    """Path to the global registry file (`$DAECORE_HOME/config.toml`)."""
    return home() / "config.toml"


def registry_exists() -> bool:
    """True when global multi-project mode is active (registry file present)."""
    return registry_path().exists()


def load_registry() -> Registry | None:
    """Load the registry, or None when no registry file exists (single-repo).

    A present-but-malformed registry raises `ValueError` rather than silently
    degrading to single-repo mode — a corrupt registry must be visible, not
    swallowed into "your other projects vanished".
    """
    path = registry_path()
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"daecore registry at {path} is unreadable: {exc}") from exc
    projects: list[ProjectEntry] = []
    for raw in data.get("projects", []):
        pid = raw.get("project_id")
        root = raw.get("root_path")
        if not pid or not root:
            raise ValueError(
                f"daecore registry entry missing project_id/root_path: {raw!r}"
            )
        projects.append(
            ProjectEntry(
                project_id=str(pid),
                display_name=str(raw.get("display_name") or pid),
                root_path=str(root),
                git_remote=(str(raw["git_remote"]) if raw.get("git_remote") else None),
                sources_origin=str(raw.get("sources_origin") or "autodetect"),
                added_at=str(raw.get("added_at") or ""),
            )
        )
    return Registry(
        projects=tuple(projects),
        registry_version=int(data.get("registry_version", REGISTRY_VERSION)),
    )


def save_registry(registry: Registry) -> Path:
    """Atomically write the registry to `$DAECORE_HOME/config.toml`."""
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _emit_registry(registry)
    tmp = path.with_suffix(".toml.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    return path


def register_project(entry: ProjectEntry) -> Registry:
    """Add or replace `entry` (matched by project_id) and persist. Returns the
    updated registry. Idempotent: re-absorbing a project updates its row in
    place rather than duplicating it."""
    current = load_registry() or Registry()
    kept = tuple(p for p in current.projects if p.project_id != entry.project_id)
    updated = Registry(
        projects=(*kept, entry),
        registry_version=current.registry_version,
    )
    save_registry(updated)
    return updated


def _toml_str(value: str) -> str:
    """Emit a TOML basic string with the two mandatory escapes (`\\` and `"`)."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _emit_registry(registry: Registry) -> str:
    lines = [
        "# daecore global project registry. Managed by `daecore absorb`.",
        "# Presence of this file enables global multi-project mode: one",
        "# ~/.daecore/index.db tagged by project_id across every absorbed repo.",
        "",
        f"registry_version = {int(registry.registry_version)}",
        "",
    ]
    for p in sorted(registry.projects, key=lambda e: e.project_id):
        lines.append("[[projects]]")
        lines.append(f"project_id = {_toml_str(p.project_id)}")
        lines.append(f"display_name = {_toml_str(p.display_name)}")
        # Store root with forward slashes so the value is portable + needs no
        # backslash escaping on Windows.
        lines.append(f"root_path = {_toml_str(str(Path(p.root_path)).replace(chr(92), '/'))}")
        if p.git_remote:
            lines.append(f"git_remote = {_toml_str(p.git_remote)}")
        lines.append(f"sources_origin = {_toml_str(p.sources_origin)}")
        if p.added_at:
            lines.append(f"added_at = {_toml_str(p.added_at)}")
        lines.append("")
    return "\n".join(lines)


__all__ = [
    "ProjectEntry",
    "Registry",
    "REGISTRY_VERSION",
    "load_registry",
    "register_project",
    "registry_exists",
    "registry_path",
    "save_registry",
]
