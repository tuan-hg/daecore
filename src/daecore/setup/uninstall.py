"""Remove what `daecore setup` wrote into the agents' own files.

Daecore owns its sentinel-marked payload only and unwires the same install
targets as `daecore setup`. Foreign entries in shared host files are never
touched. The installation authority is removed by home reduction
(`uninstall_home`), not by host-wiring cleanup.

Host-wiring removal encodes each target as an `UninstallItem` with an
`engine`-shaped remover (`'delete-file'`, `'json-remove-by-sentinel'`,
`'json-remove-by-key'`, `'markdown-remove-section'`, `'toml-remove-blocks'`);
the CLI iterates the plan and applies each item.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

from daecore import exception_text
from daecore._atomic_file import publish_bytes
from daecore.exception_text import SINCE_REVIEW
from daecore.operation_files import PreimageChanged, require_preimage
from daecore.sentinel.header import parse_header_ownership
from daecore.sentinel.types import SentinelKey
from daecore.setup.hosts import shares_file
from daecore.setup.merge._publish import StaleTarget, write_latest
from daecore.setup.merge.json_patch import (
    SETUP_CONTENT_HASH_KEY,
    SETUP_HASH_BASIS_KEY,
    SETUP_TEMPLATE_HASH_KEY,
    SETUP_VERSION_KEY,
    apply_document_patches,
    canonical_json,
    proven_markerless_key_values,
    prune_owned_entries,
    removal_projection,
)
from daecore.setup.merge.markdown_section import MarkdownSectionEngine
from daecore.setup.merge.syntax import syntax_of
from daecore.setup.merge.toml_block import TomlBlockEngine
from daecore.setup.merge.types import SetupError
from daecore.setup.merge.whole_file_sentinel import SUFFIX_COMMENT_PREFIX
from daecore.setup.uninstall_types import UninstallItem, UninstallReport


def build_uninstall_plan() -> list[UninstallItem]:
    """Enumerate every Daecore-owned removal target.

    All supported host integration is user-scoped, so the host-wiring rows
    are derived from the host inventory and uninstall unwinds precisely
    what setup installs, plus every target setup recorded that no current
    row declares any longer. Reducing the installation home is the caller's
    next step, not a separate target set.
    """
    return resolve_uninstall_plan(_user_scope_targets())


def resolve_uninstall_plan(items: list[UninstallItem]) -> list[UninstallItem]:
    """Resolve every host target into an exact, immutable removal payload."""
    return [
        item if item.planned_status != 'unresolved' else review_removal(item)[0]
        for item in items
    ]


def _whole_file_owner(path: Path, text: str) -> SentinelKey | None:
    """The owner key a whole file's ownership line names, read the way setup
    reads it before overwriting; None when no well-formed line exists, so a
    file that only quotes the marker is never treated as Daecore's."""
    if path.suffix == '.md':
        from daecore.sentinel.frontmatter import read_frontmatter

        parsed = read_frontmatter(text).ownership
        return None if parsed is None else parsed[0]
    prefix = SUFFIX_COMMENT_PREFIX.get(path.suffix)
    if prefix is None:
        return None
    parsed = parse_header_ownership(text, comment_prefix=prefix)
    return None if parsed is None else parsed[0]


def review_removal(item: UninstallItem) -> tuple[UninstallItem, bytes | None]:
    """Plan from one read. Setup renders its retirement diff against these same bytes."""
    try:
        if 'shared.skill.daecore-management@1' in item.sentinels:
            from daecore.setup.merge.skill_file import validate_skill_path

            validate_skill_path(item.target_path)
        existing_bytes = item.target_path.read_bytes()
    except FileNotFoundError:
        existing_bytes = None
    except OSError as exc:
        return replace(
            item,
            planned_status='error',
            planned_detail=exception_text.reason(exc),
            preimage_exists=True,
            reviewed_entry=None,
            payload=None,
            unlink=False,
        ), None

    return resolve_removal(item, existing_bytes), existing_bytes


def recheck_removal(item: UninstallItem, current: bytes | None) -> UninstallItem:
    """Replan a shared target on newer bytes. Only the approved content may be removed."""
    latest = resolve_removal(item, current)
    if latest.planned_status == 'error':
        raise SetupError(f'uninstall target could not be planned: {latest.planned_detail}')
    if latest.planned_status == 'removed' and (
        not item.reviewed_entry or latest.reviewed_entry != item.reviewed_entry
    ):
        raise StaleTarget('entry')
    return latest


def resolve_removal(item: UninstallItem, existing_bytes: bytes | None) -> UninstallItem:
    """Freeze the removal of Daecore's content from these bytes of the target, and their preimage."""
    item = replace(item, payload=None, unlink=False, reviewed_entry=None)
    if existing_bytes is None:
        return replace(item, planned_status='noop', planned_detail='file absent',
                       preimage_exists=False, preimage_hash=None)
    preimage_hash = hashlib.sha256(existing_bytes).hexdigest()
    try:
        existing = existing_bytes.decode('utf-8')
        if item.kind == 'delete-file':
            owner = _whole_file_owner(item.target_path, existing)
            if owner is None or owner not in {SentinelKey.parse(sentinel.rsplit('@', 1)[0])
                                              for sentinel in item.sentinels}:
                return replace(
                    item,
                    planned_status='skip',
                    planned_detail=(
                        'no ownership line names the sentinel '
                        f'{", ".join(item.sentinels) or "of a Daecore owner"}; refusing to delete'
                    ),
                    preimage_exists=True,
                    preimage_hash=preimage_hash,
                )
            return replace(
                item,
                planned_status='removed',
                planned_detail='unlinked',
                preimage_exists=True,
                preimage_hash=preimage_hash,
                unlink=True,
            )
        if syntax_of(item.kind) is not None:
            payload, removed, detail, unlink = _plan_json_remove(item, existing)
        else:
            if item.kind in ('markdown-remove-section', 'markdown-remove-section-keep-file'):
                engine = MarkdownSectionEngine(section=item.md_section or 'daecore-continuity')
                text, removed = engine.plan_removal(existing)
                detail = 'section stripped' if removed is not None else 'section absent'
            elif item.kind == 'toml-remove-blocks':
                text, removed = TomlBlockEngine().plan_removal(existing, sentinels=item.sentinels)
                detail = 'owned blocks stripped' if removed is not None else 'block(s) absent'
            else:
                raise SetupError(f'unknown kind {item.kind!r}')
            # A shared Markdown file the host created survives even if the section was its last content.
            unlink = removed is not None and not text.strip() and item.kind != 'markdown-remove-section-keep-file'
            payload = text.encode('utf-8') if removed is not None else None
        digest = hashlib.sha256(removed.encode('utf-8')).hexdigest() if removed is not None else None
    except Exception as exc:  # noqa: BLE001 - planning fails closed per target
        return replace(
            item,
            planned_status='error',
            planned_detail=exception_text.reason(exc),
            preimage_exists=True,
            preimage_hash=preimage_hash,
        )

    return replace(
        item,
        planned_status='removed' if removed is not None else 'noop',
        planned_detail=f'{detail}; empty file removed' if unlink else detail,
        preimage_exists=True,
        preimage_hash=preimage_hash,
        reviewed_entry=digest,
        payload=None if unlink else payload,
        unlink=unlink,
    )


def _plan_json_remove(
    item: UninstallItem,
    existing: str,
) -> tuple[bytes | None, str | None, str, bool]:
    """Return the payload, canonical removed values, description and whether removal emptied the file."""
    syntax = syntax_of(item.kind)
    try:
        before_doc = syntax.loads(existing)
    except ValueError as exc:
        raise SetupError(f'Existing host file is not valid {syntax.label}: {exc}') from exc
    if not isinstance(before_doc, dict):
        raise SetupError(f'Existing host {syntax.label} must be an object at root.')

    markerless_values = (
        proven_markerless_key_values(
            before_doc,
            list(zip(item.json_paths, item.sentinels, strict=True)),
        )
        if item.kind.endswith('-remove-by-key')
        else {}
    )
    result = copy.deepcopy(before_doc)
    retired = prune_owned_entries(result, [])
    # Only exact stamp-proven markerless keys need pointer operations. The
    # generic sweep above needs neither retired paths nor retired sentinels.
    apply_document_patches(result, [
        {
            'op': 'remove-by-key', 'path': path,
            'sentinel': value['_daecore_owned'], 'value': value,
        }
        for path, value in markerless_values.items()
    ])
    setup_stamp_keys = {
        SETUP_VERSION_KEY,
        SETUP_TEMPLATE_HASH_KEY,
        SETUP_CONTENT_HASH_KEY,
        SETUP_HASH_BASIS_KEY,
    }
    # Metadata alone is still owned residue. Do not stamp removal results.
    for key in setup_stamp_keys:
        result.pop(key, None)
    result = syntax.forget(result)
    if before_doc == result:
        return None, None, 'no daecore entries found', False
    before_entries = {
        key: value for key, value in before_doc.items()
        if key not in setup_stamp_keys
    }
    detail = (
        'removed Daecore-owned entries' if before_entries != result
        else 'removed Daecore setup metadata'
    )
    payload = syntax.dumps(result, existing=existing).encode('utf-8')
    husk = _json_contentless(result, before_doc) and not syntax.keeps_file(existing)
    removed = canonical_json({
        **removal_projection(before_doc, retired),
        'markerless': markerless_values,
        'stamps': {key: value for key, value in before_doc.items()
                   if key.startswith('_daecore_setup_') and key not in result},
    })
    return payload, removed, detail, husk


def _json_contentless(value: Any, before: Any) -> bool:
    """True when only containers emptied by removal remain.

    A container that was already empty is foreign content. Every scalar
    and nonempty array also preserves the file. Removal never adds keys,
    so each surviving dictionary entry has an exact preimage counterpart.
    """
    if isinstance(value, dict):
        return bool(before) if not value else all(
            _json_contentless(entry, before[key]) for key, entry in value.items()
        )
    if isinstance(value, list):
        return not value and bool(before)
    return False


def _user_scope_targets() -> list[UninstallItem]:
    """One removal item per host-inventory artifact row and per retired target.

    The install and removal facts are the same declaration
    (`daecore.setup.hosts`), so this cannot drift from what setup writes; a
    target only an earlier version wrote is removed with the rules setup
    recorded for it.
    """
    from daecore.setup.record import declared_targets, read_record, retired_targets

    out: list[UninstallItem] = []
    for target in (*declared_targets(), *retired_targets(read_record())):
        removal = target.removal
        out.append(UninstallItem(
            target_path=target.target_path,
            kind=removal.kind,
            sentinels=list(removal.sentinels),
            json_paths=list(removal.json_paths),
            md_section=removal.md_section,
            rationale=target.rationale,
        ))
    return out


def apply_uninstall(
    items: list[UninstallItem],
    *,
    dry_run: bool = False,
) -> list[UninstallReport]:
    """Apply each `UninstallItem`. Returns one report per item.

    `dry_run=True` evaluates the action's effect (would-remove? noop?
    error?) without touching disk.
    """
    resolved = resolve_uninstall_plan(items)
    stale = validate_uninstall_plan(resolved)
    if stale:
        stale_by_path = {report.item.target_path: report for report in stale}
        return [
            stale_by_path.get(item.target_path) or UninstallReport(
                item=item,
                status='skip',
                detail='approved uninstall plan was not applied because a target is stale',
            )
            for item in resolved
        ]
    return [_apply_one(item, dry_run=dry_run) for item in resolved]


def validate_uninstall_plan(items: list[UninstallItem]) -> list[UninstallReport]:
    """Validate every target preimage before any host mutation begins."""
    failures: list[UninstallReport] = []
    for item in items:
        if item.planned_status == 'unresolved':
            failures.append(UninstallReport(
                item=item,
                status='error',
                detail='uninstall target was not resolved before approval',
            ))
            continue
        if item.planned_status == 'error':
            failures.append(UninstallReport(
                item=item,
                status='error',
                detail=f'uninstall target could not be planned: {item.planned_detail}',
            ))
            continue
        try:
            if 'shared.skill.daecore-management@1' in item.sentinels:
                from daecore.setup.merge.skill_file import validate_skill_path

                validate_skill_path(item.target_path)
            current = item.target_path.read_bytes()
        except FileNotFoundError:
            current = None
        except OSError as exc:
            failures.append(UninstallReport(
                item=item,
                status='error',
                detail=f'could not validate approved target: {exception_text.reason(exc)}',
            ))
            continue
        exists = current is not None
        if exists != item.preimage_exists:
            failures.append(UninstallReport(
                item=item,
                status='error',
                detail=SINCE_REVIEW['existence'],
            ))
            continue
        actual_hash = hashlib.sha256(current).hexdigest() if current is not None else None
        if actual_hash == item.preimage_hash:
            continue
        if current is not None and shares_file(item.kind):
            try:
                recheck_removal(item, current)
            except StaleTarget as exc:
                detail = SINCE_REVIEW[exc.subject]
            except SetupError as exc:
                detail = str(exc)
            else:
                continue
        else:
            detail = SINCE_REVIEW['content']
        failures.append(UninstallReport(item=item, status='error', detail=detail))
    return failures


def _publish_removal(item: UninstallItem) -> None:
    """Remove Daecore's content from one target over exactly the bytes its plan read."""
    try:
        if item.unlink:
            if 'shared.skill.daecore-management@1' in item.sentinels:
                from daecore.setup.merge.skill_file import validate_skill_path

                validate_skill_path(item.target_path)
            require_preimage(item.target_path, item.preimage_hash)
            item.target_path.unlink()
        else:
            publish_bytes(item.target_path, item.payload, replaces=item.preimage_hash)
    except PreimageChanged as exc:
        raise StaleTarget(exc.subject) from exc


def _apply_one(item: UninstallItem, *, dry_run: bool) -> UninstallReport:
    if item.planned_status == 'noop' and shares_file(item.kind) and not dry_run:
        # Check that no entry appeared after the review found none.
        return _remove_on_latest(item)
    if item.planned_status != 'removed':
        return UninstallReport(
            item=item,
            status=item.planned_status,
            detail=item.planned_detail,
        )
    if dry_run:
        return UninstallReport(
            item=item,
            status='removed',
            detail=f'dry-run: would {item.planned_detail}',
        )
    if not item.unlink and item.payload is None:
        return UninstallReport(
            item=item,
            status='error',
            detail='could not publish the approved uninstall payload',
        )
    return _remove_on_latest(item)


def _remove_on_latest(item: UninstallItem) -> UninstallReport:
    # Validation ran for the whole plan before the first write; each write
    # compares its own target again so a save made since then is kept.
    try:
        if shares_file(item.kind):
            written = write_latest(_removal_on_latest(item), attempts=_LOST_SWAPS)
        else:
            written = write_latest(lambda: lambda: _publish_removal(item))
    except StaleTarget as exc:
        return UninstallReport(
            item=item,
            status='error',
            detail=SINCE_REVIEW[exc.subject],
        )
    except SetupError as exc:
        return UninstallReport(item=item, status='error', detail=str(exc))
    except OSError as exc:
        return UninstallReport(
            item=item,
            status='error',
            detail=exception_text.reason(exc),
        )
    if not written:
        return UninstallReport(item=item, status='noop', detail=(
            item.planned_detail if item.planned_status == 'noop' else "nothing of Daecore's was left"))
    return UninstallReport(item=item, status='removed', detail=item.planned_detail)


_LOST_SWAPS = 3


def _removal_on_latest(item: UninstallItem):
    """Remove Daecore's content from the latest bytes of a file other programs also write."""
    def settle():
        try:
            current = item.target_path.read_bytes()
        except FileNotFoundError:
            if item.preimage_exists:
                raise StaleTarget('existence') from None
            return None
        if not item.preimage_exists:
            raise StaleTarget('existence')
        if hashlib.sha256(current).hexdigest() == item.preimage_hash:
            latest = item
        else:
            latest = recheck_removal(item, current)
        if latest.planned_status in ('noop', 'skip'):
            return None
        return lambda: _publish_removal(latest)
    return settle
