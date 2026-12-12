"""JSON-pointer + sentinel-key merge engine.

Target: the JSON-shaped user-scope host configs (`~/.claude.json`,
`~/.cursor/mcp.json`, `~/.cursor/hooks.json`, Copilot's `mcp-config.json`)
and any future JSON host file that adopts the sentinel-key convention.

Ownership model: each Daecore-owned object is written with a
`_daecore_owned` sentinel string, and the engine upserts by that sentinel
rather than by array index — adjacent user-authored entries are never
reordered or dropped. The sentinel is a breadcrumb, not the source of
truth: hosts that re-serialize their config through a typed schema
(Claude Code does this to `~/.claude.json`) strip unknown keys from array
entries, so every plan-time judgement — no-op detection, the owned
content hash, customization verdicts — is made on the sentinel-less
canonical form, locating entries by sentinel when it survived and by
structural identity against the template otherwise. A host rewrite that
only removed the markers therefore changes no verdict and triggers no
rewrite-war with the host.

Patch file shape:

    {
      "_daecore_setup_version": "<v>",
      "patches": [
        {
          "op": "upsert-by-sentinel" | "remove-by-sentinel" | "ensure-value",
          "path": "/mcpServers/daecore",
          "sentinel": "claude.mcp.daecore@1",
          "value": { "_daecore_owned": "claude.mcp.daecore@1", ... }
        }
      ]
    }
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from daecore.sentinel.hashing import compute_content_hash

from ._json_patch_identity import strip_owned_sentinels
from ._json_patch_operations import apply_document_patches
from ._json_patch_ownership import (
    find_markerless_conflicts,
    ownership_hash_matches,
    project_strings,
    projection_with_repairable_nulls,
    proven_markerless_key_values,
    prune_owned_entries,
    recorded_content_hash,
    template_owned_projection,
)
from ._json_patch_values import (
    MISSING,
    SENTINEL_KEY,
    SETUP_CONTENT_HASH_KEY,
    SETUP_HASH_BASIS,
    SETUP_HASH_BASIS_KEY,
    SETUP_STRINGS_KEY,
    SETUP_TEMPLATE_HASH_KEY,
    SETUP_VERSION_KEY,
    canonical_json,
    parse_patch_template,
    peek_pointer_value,
    unescape_pointer,
)
from ._publish import publish_text, render_diff
from .syntax import JSON, DocumentSyntax
from .types import MergeAction, MergePlan, SetupError, require_setup_write_authority


def removal_projection(doc: dict, retired: list[dict]) -> dict:
    """What pruning removes, even for entries no template declares. Preserve array order at each
    path, ignore object-key order and include whether each recorded instruction is actually present."""
    strings = {}
    project_strings(doc, retired, strings)
    return {
        'entries': sorted((row for row in retired if row['op'] != 'upsert-string'),
                          key=lambda row: (row['path'], row['op'])),
        'strings': strings,
    }


class JsonPatchEngine:
    """Apply sentinel-aware patches to a JSON document.

    Each managed file has one artifact owner. Non-empty string ownership
    markers identify its entries even after their declarations retire;
    unmarked user and third-party peers survive reconciliation.
    """

    name = 'json-patch'

    def __init__(self, syntax: DocumentSyntax = JSON):
        self.syntax = syntax

    def plan(
        self,
        existing: str | None,
        template: str,
        version: str,
        *,
        template_hash: str,
    ) -> MergePlan:
        return _JsonPlan(
            existing, template, version, template_hash=template_hash, syntax=self.syntax,
        ).build()

    def entry_digest(self, existing: str | None, template: str) -> str | None:
        """A digest of Daecore's entry in ``existing`` as it stands, ``None`` when it holds none: what a
        review approves in a file other programs also write."""
        if existing is None:
            return None
        try:
            base = self.syntax.loads(existing)
        except ValueError as exc:
            raise SetupError(f'Existing host file is not valid {self.syntax.label}: {getattr(exc, "msg", exc)}') from exc
        if not isinstance(base, dict):
            return None
        patches = parse_patch_template(template)
        owned = template_owned_projection(base, patches)
        retired = prune_owned_entries(copy.deepcopy(base), patches)
        stamps = {key: base[key] for key in (SETUP_VERSION_KEY, SETUP_TEMPLATE_HASH_KEY, SETUP_CONTENT_HASH_KEY,
                                             SETUP_HASH_BASIS_KEY, SETUP_STRINGS_KEY) if key in base}
        if not owned and not stamps and not retired:
            return None
        return compute_content_hash(canonical_json({
            'owned': owned, 'stamps': stamps, 'retired': removal_projection(base, retired),
        }))

    def apply(self, path: Path, plan: MergePlan, *, preimage: str | None) -> None:
        if not plan.is_writable or plan.payload is None:
            return
        require_setup_write_authority()
        publish_text(path, plan.payload, preimage=preimage)


class _JsonPlan:
    """Judge ownership before applying or rendering a proposed host update."""

    def __init__(self, existing, template, version, *, template_hash, syntax):
        self.existing = existing
        self.template = template
        self.version = version
        self.template_hash = template_hash
        self.syntax = syntax

    def build(self) -> MergePlan:
        self._decode()
        self._inspect_ownership()
        self._compare_installed_content()
        conflict = self._conflict_plan()
        if conflict is not None:
            return conflict
        self._render_proposal()
        unchanged = self._unchanged_plan()
        if unchanged is not None:
            return unchanged
        action, rationale = self._select_action()
        return MergePlan(
            action=action,
            target_path=Path('<unbound>'),
            payload=self.new_text,
            diff_preview=render_diff(self.existing_text, self.new_text),
            rationale=rationale,
            metadata={
                'installed_hash': self.installed_hash,
                'patch_count': len(self.patches),
            },
        )

    def _decode(self) -> None:
        self.patches = parse_patch_template(self.template)

        if self.existing is None:
            self.base: dict[str, Any] = {}
        else:
            try:
                self.base = self.syntax.loads(self.existing)
            except ValueError as exc:
                raise SetupError(
                    f'Existing host file is not valid {self.syntax.label}: {getattr(exc, "msg", exc)}'
                ) from exc
            if not isinstance(self.base, dict):
                raise SetupError(f'Existing host {self.syntax.label} must be an object at root.')

    def _inspect_ownership(self) -> None:
        # Judge the CURRENT on-disk owned surface before re-applying the
        # patch. Customisation detection needs the pre-patch state —
        # otherwise reapplying the patch silently undoes the user edit.
        # The projection is template-driven and sentinel-less so a host
        # that stripped the in-band markers still reads as unmodified.
        self.current_owned_projection = template_owned_projection(self.base, self.patches)
        expected_doc: dict[str, Any] = {}
        apply_document_patches(expected_doc, self.patches)
        self.expected_owned_projection = template_owned_projection(expected_doc, self.patches)

        self.new_doc = copy.deepcopy(self.base)
        self.retired = prune_owned_entries(self.new_doc, self.patches)

    def _compare_installed_content(self) -> None:
        # Retired marked entries still participate in the original installed
        # hash. Dropping or moving a declaration must not hide an edit or make
        # an untouched predecessor look customized.
        retired_keys = [
            tuple(unescape_pointer(part) for part in patch['path'].split('/')[1:])
            for patch in self.retired if patch['op'] == 'upsert-by-key'
        ]
        previous_patches = [
            patch for patch in self.patches
            if not any(
                tuple(unescape_pointer(part) for part in patch['path'].split('/')[1:])
                [:len(parent)] == parent
                for parent in retired_keys
            )
        ]
        comparison_projection = projection_with_repairable_nulls(
            template_owned_projection(self.base, [*previous_patches, *self.retired]),
            self.base,
            previous_patches,
            self.expected_owned_projection,
        )
        self.current_owned_hash = (
            compute_content_hash(canonical_json(comparison_projection))
            if comparison_projection else None
        )
        if self.retired:
            # A marked entry no patch declares may lie outside the installed
            # hash. A matching current-declaration hash proves the rest is
            # untouched; equality with the new template alone proves no such
            # thing when the edits are confined to a retired entry.
            declared_projection = projection_with_repairable_nulls(
                self.current_owned_projection, self.base, self.patches, self.expected_owned_projection,
            )
            declared_hash = (
                compute_content_hash(canonical_json(declared_projection))
                if declared_projection else None
            )
            if ownership_hash_matches(self.base, declared_hash):
                self.current_owned_hash = declared_hash

    def _conflict_plan(self) -> MergePlan | None:
        markerless_key_conflicts = tuple(
            pointer for pointer in find_markerless_conflicts(
                self.base, self.patches, current_owned_hash=self.current_owned_hash,
            )
            if peek_pointer_value(self.new_doc, pointer) is not MISSING
        )
        if markerless_key_conflicts:
            joined = ', '.join(markerless_key_conflicts)
            return MergePlan(
                action=MergeAction.ORPHAN_FILE_NO_MARKER,
                target_path=Path('<unbound>'),
                rationale=(
                    f'Existing unowned JSON key(s) {joined} conflict with the '
                    'Daecore template; refusing to replace them. Setup replaces '
                    'only content Daecore owns.'
                ),
            )
        return None

    def _render_proposal(self) -> None:
        apply_document_patches(self.new_doc, self.patches)

        self.new_doc[SETUP_VERSION_KEY] = self.version
        self.new_doc[SETUP_TEMPLATE_HASH_KEY] = self.template_hash
        self.new_doc[SETUP_HASH_BASIS_KEY] = SETUP_HASH_BASIS
        self.installed_hash = recorded_content_hash(self.new_doc, self.patches)
        self.new_doc[SETUP_CONTENT_HASH_KEY] = self.installed_hash

        self.new_text = self.syntax.dumps(self.new_doc, existing=self.existing)
        self.existing_text = '' if self.existing is None else self.existing

    def _unchanged_plan(self) -> MergePlan | None:
        # Sentinel-less equality: `new_doc` always carries in-band markers
        # (the upsert re-adds them), but the host may have stripped them
        # from `base`. Comparing the marked forms would make every plan a
        # rewrite on such hosts — write, host strips, write again, forever.
        if not self.retired and self.existing is not None and canonical_json(
            strip_owned_sentinels(self.base)
        ) == canonical_json(strip_owned_sentinels(self.new_doc)):
            return MergePlan(
                action=MergeAction.NOOP,
                target_path=Path('<unbound>'),
                payload=None,
                rationale='settings.json already carries the current Daecore patches.',
            )
        return None

    def _select_action(self) -> tuple[MergeAction, str]:
        stamped_content_hash = self.base.get(SETUP_CONTENT_HASH_KEY)
        recorded_template_hash = self.base.get(SETUP_TEMPLATE_HASH_KEY)
        recorded_hash_basis = self.base.get(SETUP_HASH_BASIS_KEY)

        if self.existing is None:
            action = MergeAction.CREATE
            rationale = 'No settings.json present; creating with Daecore patches.'
        elif self.base.get(SETUP_VERSION_KEY) is None:
            action = MergeAction.MERGE_KEYS
            rationale = 'Daecore patches absent; inserting alongside existing entries.'
        elif recorded_hash_basis != SETUP_HASH_BASIS:
            # Daecore maintains the entries its stamps own, so a missing or
            # unknown hash basis never blocks restoring them; it only means
            # the difference cannot be told apart from an older template.
            action = MergeAction.STALE_REFRESH
            if self.current_owned_projection == self.expected_owned_projection:
                rationale = (
                    'Daecore ownership metadata names no supported hash basis, '
                    'but the owned entries match the current template; '
                    'refreshing metadata without treating the file as edited.'
                )
            else:
                rationale = (
                    'Daecore ownership metadata names no supported hash basis '
                    "and the owned entries differ from the current template; restoring Daecore's entries."
                )
        elif (
            not isinstance(stamped_content_hash, str)
            or not isinstance(recorded_template_hash, str)
        ):
            action = MergeAction.STALE_REFRESH
            if self.current_owned_projection == self.expected_owned_projection:
                rationale = (
                    'Daecore ownership metadata is incomplete, but the owned '
                    'entries match the current template; repairing metadata.'
                )
            else:
                rationale = (
                    'Daecore ownership metadata is incomplete and the owned entries '
                    "differ from the current template; restoring Daecore's entries."
                )
        elif (
            stamped_content_hash != self.current_owned_hash
        ):
            if self.retired or self.current_owned_projection != self.expected_owned_projection:
                action = MergeAction.STALE_REFRESH
                rationale = (
                    'Daecore-owned entries changed after their installed '
                    "content hash was recorded; restoring Daecore's entries."
                )
            else:
                action = MergeAction.STALE_REFRESH
                rationale = (
                    'Daecore-owned entries match the current template; refreshing '
                    'ownership hash metadata.'
                )
        else:
            action = MergeAction.STALE_REFRESH
            rationale = 'Older Daecore template recorded; refreshing patches in place.'
        return action, rationale


__all__ = [
    'JsonPatchEngine', 'SENTINEL_KEY', 'SETUP_CONTENT_HASH_KEY', 'SETUP_HASH_BASIS',
    'SETUP_HASH_BASIS_KEY', 'SETUP_STRINGS_KEY', 'SETUP_TEMPLATE_HASH_KEY', 'SETUP_VERSION_KEY',
    'apply_document_patches', 'canonical_json', 'proven_markerless_key_values',
    'prune_owned_entries', 'recorded_content_hash', 'removal_projection',
]
