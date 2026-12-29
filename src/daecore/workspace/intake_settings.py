"""The section ``daecore add`` writes into the settings file for a new workspace, and the rules it gives it."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace

from daecore.exception_text import SINCE_REVIEW

EVIDENCE_HINT = '# Evidence: daecore sources --workspace '


@dataclass(frozen=True)
class ReviewLines:
    """The literal ignore table shown for a new workspace and appended on approval."""
    patterns: tuple[str, ...]
    day: str

    def block(self, workspace_id: str) -> str:
        return '\n'.join((f'# Document review, {self.day}', f'[workspace."{workspace_id}".ignore]',
                          'patterns = [', *(f'    {toml_string(p)},' for p in self.patterns), ']'))


def toml_string(value: str) -> str:
    # Keep literal filenames legible while making control and bidi characters
    # valid TOML escapes. Terminal rendering must show exactly the saved bytes.
    return ''.join(c if c.isprintable() else f'\\u{ord(c):04x}' if ord(c) <= 0xffff else f'\\U{ord(c):08x}'
                   for c in json.dumps(value, ensure_ascii=False))


def prospective_workspace_policy(document, workspace_id: str, ignore_patterns: tuple[str, ...] = ()):
    """The rules this workspace has once it is added: its section's, or those of the section ``add`` would write."""
    from daecore.config import WorkspaceStanza, resolve_workspace_policy

    if workspace_id not in document.stanzas:
        section = WorkspaceStanza(workspace_id, ignore_patterns=ignore_patterns)
        document = replace(document, stanzas={**document.stanzas, workspace_id: section})
    return resolve_workspace_policy(document, workspace_id)


def settings_sha256(payload: bytes | None) -> str | None:
    """The identity a review keeps of the settings file, None for one that does not exist."""
    return None if payload is None else hashlib.sha256(payload).hexdigest()


def settings_change(payload: bytes | None, reviewed_sha256: str | None) -> str | None:
    """What happened to the settings file since the review, if anything."""
    if (payload is None) != (reviewed_sha256 is None):
        return f"Daecore's settings file was {SINCE_REVIEW['existence']}"
    if settings_sha256(payload) != reviewed_sha256:
        return f"Daecore's settings file was {SINCE_REVIEW['content']}"
    return None


def with_workspace_section(payload: bytes, entry, registry, review: ReviewLines | None = None) -> bytes:
    """The settings file with a section for this workspace, valid beside the registry that will hold it."""
    from daecore.config import (
        authority_config_path,
        parse_authority_document,
        validate_authority_document,
    )

    if payload and not payload.endswith(b'\n'):
        payload += b'\n'
    extended = payload + _section(entry, registry, review).encode('utf-8')
    validate_authority_document(parse_authority_document(extended, source=authority_config_path()), registry)
    return extended


def heading(entry, registry) -> tuple[str, str]:
    """The comment above a workspace's section, which names its folder for a person who reads the file."""
    from daecore.workspace.scope import selector_argument

    label = json.dumps(f'{entry.display_name} — {entry.root_path}', ensure_ascii=False)[1:-1].replace('\x7f', '\\u007f')
    selector = selector_argument(entry, registry)
    if any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in selector):
        selector = entry.workspace_id
    return f'# {label}', f'{EVIDENCE_HINT}{selector}'


def _section(entry, registry, review: ReviewLines | None) -> str:
    lines = ['', *heading(entry, registry), f'[workspace."{entry.workspace_id}"]']
    if review:
        lines += ['', review.block(entry.workspace_id)]
    return '\n'.join(lines) + '\n'


def perform_workspace_intake(plan):
    """Register the approved workspace and write its section as one recoverable unit. Returns the updated registry."""
    from daecore.config import (
        authority_config_path,
        packaged_authority_template_bytes,
        parse_authority_document,
        workspace_policy_hash,
    )
    from daecore.workspace.config_transaction import read_if_present, run_intake_transaction

    def compose(registry) -> bytes:
        active = authority_config_path()
        payload = read_if_present(active)
        if change := settings_change(payload, plan.authority_hash):
            raise ValueError(change)
        extended = with_workspace_section(packaged_authority_template_bytes() if payload is None else payload,
                                          plan.entry, registry, plan.review)
        written = workspace_policy_hash(parse_authority_document(extended, source=active), plan.entry.workspace_id)
        if written != plan.workspace_config.policy_hash:
            raise ValueError("the workspace's indexing rules changed since the review")
        return extended

    return run_intake_transaction(plan.entry, expected_registry=plan.registry, compose_authority=compose)


__all__ = [
    'EVIDENCE_HINT',
    'ReviewLines',
    'heading',
    'perform_workspace_intake',
    'prospective_workspace_policy',
    'settings_change',
    'settings_sha256',
    'toml_string',
    'with_workspace_section',
]
