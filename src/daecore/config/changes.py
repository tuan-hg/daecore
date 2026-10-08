"""Validate effective configuration and classify a saved authority's changes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from daecore.config.authority import (
    GLOBAL_CONFIG_FILENAME,
    AuthorityConfigError,
    AuthorityDocument,
    _fail,
    _global_corpus_policy_payload,
    _identity,
    geometry_identity,
    setup_identity,
    validate_against_registry,
    workspace_policy_hash,
)
from daecore.config.loader import config_from_authority
from daecore.config.schema import ConfigError, build_setup_config


@dataclass(frozen=True)
class ChangeSet:
    """What one stable save of the authority file obliges the daemon to do."""

    semantic_noop: bool
    changed_workspaces: tuple[str, ...]
    global_corpus_change: bool
    staged_refresh: bool
    staged_restart: bool
    staged_setup: bool


def semantic_group_identities(doc: AuthorityDocument, registry=None) -> dict[str, str]:
    """Return normalized identities for each non-workspace response class.

    The effective dataclasses are the authority: omitted defaults and explicit
    defaults compare equal, and every supported value is parsed by the same
    code used at runtime before an observer may call a save valid.
    """
    try:
        cfg = config_from_authority(
            doc,
            validate_registry=False,
            registry=registry,
        )
        setup = build_setup_config(
            doc.raw.get('setup') or {},
            approval_source=doc.path or Path(GLOBAL_CONFIG_FILENAME),
        )
    except AuthorityConfigError:
        raise
    except (ConfigError, TypeError, ValueError) as exc:
        raise _fail(doc.path, str(exc)) from exc

    process_stable = {
        'live_reindex': asdict(cfg.live_reindex),
        'daemon': asdict(cfg.daemon),
        'posture': asdict(cfg.posture),
        'mcp': asdict(cfg.mcp),
        'memory': asdict(cfg.memory),
        'maintenance': asdict(cfg.maintenance),
    }
    return {
        'geometry': geometry_identity(
            index_path=cfg.index_path,
            embedder_model=cfg.embedder_model,
            reranker_model=cfg.reranker_model,
        ),
        'global_corpus': _identity(_global_corpus_policy_payload(doc)),
        'process_stable': _identity(process_stable),
        'setup': setup_identity(setup),
    }


def validate_authority_document(doc: AuthorityDocument, registry) -> None:
    """Validate one document exactly as runtime consumers will interpret it."""
    try:
        validate_against_registry(doc, registry)
        # Registry signatures deliberately use a MISSING sentinel for an
        # offline root. Validate every stanza separately so an offline
        # workspace cannot make an unhashable policy the last-valid authority
        # and fail only when the root returns.
        for workspace_id in sorted(doc.stanzas):
            workspace_policy_hash(doc, workspace_id)
        semantic_group_identities(doc, registry)
    except AuthorityConfigError:
        raise
    except (ConfigError, TypeError, ValueError) as exc:
        raise _fail(doc.path, str(exc)) from exc


def classify_change(
    old_doc: AuthorityDocument, new_doc: AuthorityDocument, registry
) -> ChangeSet:
    """Classify a validated save relative to the previously applied document.

    Only registered workspaces participate in the per-workspace diff — an
    unknown stanza never reaches here (registry validation rejects it first).
    A workspace with a stanza on one side only counts as changed.
    """
    changed: list[str] = []
    for entry in sorted(registry.workspaces, key=lambda e: e.workspace_id):
        ws_id = entry.workspace_id
        in_old = ws_id in old_doc.stanzas
        in_new = ws_id in new_doc.stanzas
        if in_old != in_new:
            changed.append(ws_id)
            continue
        if not in_new:
            continue
        if workspace_policy_hash(old_doc, ws_id) != workspace_policy_hash(
            new_doc, ws_id
        ):
            changed.append(ws_id)

    old_groups = semantic_group_identities(old_doc, registry)
    new_groups = semantic_group_identities(new_doc, registry)
    global_corpus = old_groups['global_corpus'] != new_groups['global_corpus']
    staged_refresh = old_groups['geometry'] != new_groups['geometry']
    staged_restart = old_groups['process_stable'] != new_groups['process_stable']
    staged_setup = old_groups['setup'] != new_groups['setup']

    semantic_noop = not (
        changed
        or global_corpus
        or staged_refresh
        or staged_restart
        or staged_setup
    )
    return ChangeSet(
        semantic_noop=semantic_noop,
        changed_workspaces=tuple(changed),
        global_corpus_change=global_corpus,
        staged_refresh=staged_refresh,
        staged_restart=staged_restart,
        staged_setup=staged_setup,
    )
