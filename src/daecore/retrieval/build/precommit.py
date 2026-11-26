"""Checks a candidate must pass immediately before replacing the served generation."""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from daecore.chunk_identity import canonical_json, sha256_text
from daecore.config import (
    AuthorityConfigError,
    Config,
    config_from_authority,
    load_authority,
    validate_authority_document,
    workspace_policy_hash,
)
from daecore.observability.event_log import append_reindex_event
from daecore.retrieval.build.contract import BuildSemanticContract
from daecore.retrieval.build.identity import BuildIdentityError

if TYPE_CHECKING:
    from daecore.retrieval.build.ledger_candidate import CandidateWorkspace


def _entry_digest(entry) -> str:
    fields = asdict(entry)
    # An integer and an equal float are the same missing-since time across a registry round trip.
    fields['missing_since'] = entry.missing_since.as_integer_ratio()
    return sha256_text(canonical_json(fields))


@dataclass(frozen=True)
class ConfigRevision:
    """The authority inputs a build used, retained with a candidate that can outlive its builder.

    A synthetic root has no authority signature of its own. A resolved workspace can still pin its policy.
    """

    authority_pinned: bool
    authority_signature: str | None
    registry_signature: str | None
    policies: dict[str, str | None]
    entries: dict[str, str | None]

    def includes_entry(self, entry) -> bool:
        """Whether this is the exact registration (including availability) the build saw."""
        return entry is not None and self.entries.get(entry.workspace_id) == _entry_digest(entry)

    @classmethod
    def capture(cls, root_config: Config, policies: dict[str, str | None], *, registry, entries=None) -> ConfigRevision:
        authority_pinned = root_config.authority_geometry_hash is not None
        signature = root_config.registry_signature if authority_pinned else None
        if not authority_pinned and not any(value is not None for value in policies.values()):
            return cls(False, None, None, {}, {})
        if entries is None:
            entries = {} if registry is None else {key: registry.get(key) for key in policies}
        return cls(authority_pinned, signature, registry.signature() if registry is not None else None, policies,
                   {key: _entry_digest(entry) if entry is not None else None for key, entry in entries.items()})

    @classmethod
    def from_configs(cls, root_config: Config, registry, configs: Iterable[Config]) -> ConfigRevision:
        return cls.capture(root_config, {cfg.workspace_id: cfg.policy_hash for cfg in configs if cfg.workspace_id},
                           registry=registry)

    @classmethod
    def from_ledger_workspaces(cls, root_config: Config, workspaces: Iterable[CandidateWorkspace]) -> ConfigRevision:
        """Keep the entries that supplied the build's files, including the availability revision it saw."""
        from daecore.workspace.registry import load_registry

        ready = [ws for ws in workspaces if ws.config is not None]
        return cls.capture(root_config, {ws.workspace_id: ws.policy.policy_hash for ws in ready},
                           registry=load_registry(), entries={ws.workspace_id: ws.entry for ws in ready})


def _withheld(reason: str, scope: str = '*') -> str:
    append_reindex_event('config_publication_withheld', 'warn', scope=scope, reason=reason)
    return reason


def check(target: Path, revision: ConfigRevision, *, precommit_validator: Callable[[Path], None] | None = None,
          semantic_contract: tuple[str, Callable[[], BuildSemanticContract]] | None = None) -> str | None:
    """Let the caller veto, then recheck semantic inputs and return any configuration withhold reason."""
    if precommit_validator is not None:
        precommit_validator(target)
    if semantic_contract is not None:
        sealed, current = semantic_contract
        if current().sha256 != sealed:
            raise BuildIdentityError("build semantic inputs changed after candidate admission; "
                                     "retry the refresh against one stable artifact set")
    if not revision.authority_pinned and not revision.policies:
        return None
    from daecore.workspace.registry import load_registry

    try:
        doc = load_authority('exact')
        registry = load_registry()
        validate_authority_document(doc, registry)
        current = config_from_authority(doc, registry=registry)
    except (AuthorityConfigError, OSError, ValueError):
        return _withheld('global-config-invalid')
    if ((revision.registry_signature is not None and revision.registry_signature != registry.signature())
            or (revision.authority_signature is not None and revision.authority_signature != current.registry_signature)):
        return _withheld('config-revision-advanced')
    for key, sampled in revision.entries.items():
        entry = registry.get(key)
        if (entry is None or entry.disabled or entry.availability not in {'available', 'catchup'}
                or _entry_digest(entry) != sampled):
            return _withheld('workspace-availability-changed', key)
    for key, policy in revision.policies.items():
        if policy is None:
            continue
        try:
            live = workspace_policy_hash(doc, key)
        except AuthorityConfigError:
            live = None
        if policy != live:
            return _withheld('config-revision-advanced', key)
    return None


__all__ = ['ConfigRevision', 'check']
