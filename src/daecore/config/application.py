"""Truthful application state for the installation configuration authority.

The authority file says what the operator wants.  A published generation says
which hard-refresh geometry is actually served.  This module owns the one
comparison between those two facts so refresh, status, and doctor cannot grow
different interpretations.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

AUTHORITY_GEOMETRY_HASH_META = 'authority_geometry_hash'
RUNTIME_STAMP_FILENAME = 'runtime-config-stamp.json'
SETUP_STAMP_FILENAME = 'setup-config-stamp.json'


@dataclass(frozen=True)
class ConfigApplicationStatus:
    """One JSON-ready verdict over requested versus applied configuration."""

    valid: bool
    error: str | None
    authority_revision: str | None
    corpus_pending: bool | None
    hard_refresh_required: bool | None
    restart_required: bool | None
    setup_required: bool | None
    actions: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def project_corpus_plane(running_config, requested_config):
    """Adopt current corpus authority without hot-reloading runtime planes.

    Automatic builds may apply ignore and registry-policy changes
    while the daemon keeps its process-stable model and service settings.  This
    is the sole projection for that boundary; callers decide separately whether
    a hard geometry change requires staging instead of a build.
    """
    return replace(
        running_config,
        ignore_patterns=requested_config.ignore_patterns,
        registry_signature=requested_config.registry_signature,
    )


def runtime_stamp_path() -> Path:
    from daecore.paths import home

    return home() / RUNTIME_STAMP_FILENAME


def setup_stamp_path() -> Path:
    from daecore.paths import home

    return home() / SETUP_STAMP_FILENAME


def runtime_config_stamp_payload(doc, registry=None) -> dict[str, object]:
    """Identity of process-stable values accepted at daemon boot."""
    from daecore.config.authority import semantic_group_identities

    groups = semantic_group_identities(doc, registry)
    return {
        'schema_version': 1,
        'content_sha256': doc.content_sha256,
        'geometry_hash': groups['geometry'],
        'process_stable_hash': groups['process_stable'],
        # Retained in the boot receipt for diagnosis; setup application uses
        # its own stamp and never treats daemon boot as host convergence.
        'setup_hash': groups['setup'],
    }


def _write_json(path: Path, value: dict[str, object]) -> bool:
    from daecore._atomic_file import atomic_write_bytes

    payload = json.dumps(
        value, sort_keys=True, separators=(',', ':'),
    ).encode('utf-8')
    try:
        if path.read_bytes() == payload:
            return True
    except FileNotFoundError:
        pass
    except OSError:
        # The atomic writer below owns the authoritative failure result.
        pass
    try:
        return atomic_write_bytes(path, payload)
    except OSError:
        return False


def write_runtime_config_stamp(doc, registry=None) -> bool:
    return _write_json(
        runtime_stamp_path(), runtime_config_stamp_payload(doc, registry),
    )


def write_setup_config_stamp(setup_hash: str) -> bool:
    """Record the exact setup plan that successfully reached apply."""
    return _write_json(setup_stamp_path(), {
        'schema_version': 1,
        'setup_hash': str(setup_hash),
    })


def _read_json(path: Path) -> dict[str, object] | None:
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError, OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _served_application_state(config) -> tuple[str | None, str | None, bool]:
    """Return (config hash, geometry hash, exists) from the served generation."""
    from daecore import storage
    from daecore.storage.index_generations import resolve_index_path

    served = resolve_index_path(Path(config.index_path))
    if not served.exists():
        return None, None, False
    conn = storage.open_db_readonly(served, allow_wal=True)
    try:
        return (
            storage.get_meta(conn, 'config_hash'),
            storage.get_meta(conn, AUTHORITY_GEOMETRY_HASH_META),
            True,
        )
    finally:
        conn.close()


def corpus_revision_is_applied(config) -> bool:
    """Whether the served generation carries the requested corpus identity."""
    stored_config, _stored_geometry, exists = _served_application_state(config)
    return bool(exists and stored_config == config.registry_signature)


def hard_refresh_required(config) -> bool:
    """Return whether a served generation predates the requested geometry.

    A missing or unreadable requested index is also a hard boundary. This is
    what makes an ``[index].path`` relocation observable after the authority
    stops pointing at the old generation: synchronization must refuse it, and
    plain ``daecore refresh`` selects the full cold build. An existing
    generation with no identity is likewise stale; the current schema is a clean break
    and one cold refresh removes ambiguity rather than carrying a guess.
    """
    requested = getattr(config, 'authority_geometry_hash', None)
    if not requested:
        return False

    try:
        _config_hash, applied, exists = _served_application_state(config)
    except Exception:  # noqa: BLE001 - explicit refresh is the repair boundary
        return True
    if not exists:
        return True
    return applied != requested


def startup_refresh_required(config) -> bool:
    """Allow initial publication without accepting an unapplied geometry change.

    A first boot has no runtime stamp. A later boot may retry the same missing
    index, but changing its path or geometry still requires an explicit refresh.
    The ordinary refresh/status comparison continues to report that missing
    publication as pending work.
    """
    from daecore.storage.index_generations import index_exists

    try:
        if index_exists(config.index_path):
            return hard_refresh_required(config)
        stamp_path = runtime_stamp_path()
        try:
            stamp_path.lstat()
        except FileNotFoundError:
            return False
        stamp = _read_json(stamp_path)
        return (
            stamp is None
            or type(stamp.get('schema_version')) is not int
            or stamp['schema_version'] != 1
            or not config.authority_geometry_hash
            or stamp.get('geometry_hash') != config.authority_geometry_hash
        )
    except (OSError, RuntimeError, ValueError):
        return True


def inspect_config_application(
    *, daemon_running: bool,
) -> ConfigApplicationStatus:
    """Compare the live authority with corpus, process, and setup receipts.

    This is deliberately read-only.  Invalid authority or registry state is
    reported without consulting a cached last-known-good document, while the
    daemon may continue serving its last published generation.
    """
    from daecore.config.authority import AuthorityConfigError

    try:
        from daecore.config.authority import (
            semantic_group_identities,
            validate_authority_document,
        )
        from daecore.config.loader import (
            _config_from_authority,
            _load_authority_or_template,
        )
        from daecore.workspace.registry import load_registry

        registry = load_registry()
        doc = _load_authority_or_template()
        validate_authority_document(doc, registry)
        groups = semantic_group_identities(doc, registry)
        config = _config_from_authority(doc, registry=registry)
    except AuthorityConfigError as exc:
        return ConfigApplicationStatus(
            valid=False,
            error=f'{type(exc).__name__}: {exc}',
            authority_revision=None,
            corpus_pending=None,
            hard_refresh_required=None,
            restart_required=None,
            setup_required=None,
            actions=('fix ~/.daecore/daecore.toml',),
        )
    except Exception as exc:  # noqa: BLE001 - status must remain inspectable
        return ConfigApplicationStatus(
            valid=False,
            error=f'{type(exc).__name__}: {exc}',
            authority_revision=None,
            corpus_pending=None,
            hard_refresh_required=None,
            restart_required=None,
            setup_required=None,
            actions=('daecore doctor',),
        )

    try:
        stored_config, stored_geometry, index_exists = (
            _served_application_state(config)
        )
        has_corpus = bool(registry.enabled_workspaces())
        hard_pending = bool(
            has_corpus
            and (
                not index_exists
                or stored_geometry != config.authority_geometry_hash
            )
        )
        corpus_pending = bool(
            has_corpus
            and (
                not index_exists
                or stored_config != config.registry_signature
            )
        )
    except Exception as exc:  # noqa: BLE001 - distinguish config from index fault
        return ConfigApplicationStatus(
            valid=True,
            error=f'{type(exc).__name__}: {exc}',
            authority_revision=doc.content_sha256,
            corpus_pending=None,
            hard_refresh_required=None,
            restart_required=None,
            setup_required=None,
            actions=('daecore doctor',),
        )

    runtime_stamp = _read_json(runtime_stamp_path())
    restart_pending = bool(
        daemon_running
        and (
            runtime_stamp is None
            or runtime_stamp.get('process_stable_hash')
            != groups['process_stable']
            # Before publication, refresh owns the complete hard swap and its
            # daemon bounce. After publication, a surviving boot-pinned daemon
            # still needs restart even though the served generation now has
            # the requested geometry.
            or (
                not hard_pending
                and runtime_stamp.get('geometry_hash') != groups['geometry']
            )
        )
    )
    setup_stamp = _read_json(setup_stamp_path())
    setup_pending = bool(
        setup_stamp is None
        or setup_stamp.get('setup_hash') != groups['setup']
    )

    actions: list[str] = []
    if hard_pending:
        actions.append('daecore refresh')
    elif corpus_pending:
        actions.append('daecore sync')
    if restart_pending:
        actions.append('daecore restart')
    if setup_pending:
        actions.append('daecore setup')
    return ConfigApplicationStatus(
        valid=True,
        error=None,
        authority_revision=doc.content_sha256,
        corpus_pending=corpus_pending,
        hard_refresh_required=hard_pending,
        restart_required=restart_pending,
        setup_required=setup_pending,
        actions=tuple(actions),
    )
