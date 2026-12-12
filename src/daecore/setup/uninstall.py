"""`daecore uninstall` — remove the Daecore system; preserve the memory bundle.

`daecore uninstall` removes the ENTIRE Daecore system by default — the
sentinel-marked host wiring, the side-by-side runtime, the index, model
caches, config/registry, and backups — leaving only the *orphaned memory
bundle* under `~/.daecore/`: the encrypted store(s), the sealed-key material
(`.keystore/`, whose on-disk key is the only copy of the SQLCipher key on the
OS-sealed-storage branch), and an `orphaned.json` manifest. The OS credential
store is left intact so the bundle stays decryptable, and a later
`daecore setup` auto-adopts it. `--purge` additionally removes the bundle and
this home's key material — nothing of this home survives.

Two removal surfaces live here:

- Host-wiring removal (`build_uninstall_plan` / `apply_uninstall`): Daecore
  owns its sentinel-marked payload only and unwires the same install targets
  as `daecore setup`. Foreign entries in shared host files are never touched.
  The installation authority is removed by home reduction, not by host-wiring
  cleanup.
- Home reduction (`reduce_home_to_bundle` / `remove_bundle_payload` /
  `remove_bundle_custody` / `remove_home_root`): preserve-by-allowlist over the
  home, keyed on the shared
  store-recognition set (`daecore.paths.memory_store_dirs`) so the reducer can
  never delete a layout the presence probe calls a store.

Host-wiring removal encodes each target as an `UninstallItem` with an
`engine`-shaped remover (`'delete-file'`, `'json-remove-by-sentinel'`,
`'json-remove-by-key'`, `'markdown-remove-section'`, `'toml-remove-blocks'`);
the CLI iterates the plan and applies each item.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore._atomic_file import publish_bytes
from daecore.exception_text import SINCE_REVIEW
from daecore.filesystem_walk import physical_path
from daecore.operation_files import PreimageChanged, require_preimage
from daecore.paths import home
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
    proven_markerless_key_values,
    prune_owned_entries,
)
from daecore.setup.merge.markdown_section import MarkdownSectionEngine
from daecore.setup.merge.syntax import syntax_of
from daecore.setup.merge.toml_block import TomlBlockEngine
from daecore.setup.merge.types import SetupError
from daecore.setup.merge.whole_file_sentinel import SUFFIX_COMMENT_PREFIX

# === Orphaned memory bundle ===
# `daecore uninstall` removes the entire system EXCEPT the orphaned memory
# bundle, which `daecore setup` later auto-adopts. The bundle is exactly:
# the recognised memory store(s), the sealed-key material, and this manifest.
BUNDLE_MANIFEST_FILENAME = 'orphaned.json'
MANIFEST_SCHEMA = 1
# `.keystore/` holds the on-disk sealed master key on the OS-sealed-storage
# branch. There it is the ONLY copy of the SQLCipher key, so deleting it would
# orphan `store.enc` permanently — it MUST be preserved alongside the store.
_KEYSTORE_DIRNAME = '.keystore'
_PROJECTS_DIRNAME = 'projects'
_RUNTIME_DIRNAME = 'runtime'


@dataclass
class UninstallItem:
    """One target-file removal action.

    `kind` selects the removal strategy:
        delete-file               — unlink a whole file whose ownership line names a sentinel
        json-remove-by-sentinel   — every marked JSON object
        json-remove-by-key        — marked objects and stamp-proven declared keys
        markdown-remove-section   — `<!-- daecore-setup:begin/end -->` section
        toml-remove-blocks        — `# _daecore_owned: <s>` blocks
    """

    target_path: Path
    kind: str
    sentinels: list[str] = field(default_factory=list)
    # Declared JSON pointers also permit exact stamp-proven markerless removal.
    json_paths: list[str] = field(default_factory=list)
    # For markdown: the section name in `MarkdownSectionEngine(section=...)`.
    md_section: str | None = None
    # Human-readable rationale shown in --dry-run output.
    rationale: str = ''
    # Concrete action resolved before approval. ``unresolved`` is accepted only
    # as a construction state; :func:`resolve_uninstall_plan` replaces it.
    planned_status: str = 'unresolved'
    planned_detail: str = ''
    preimage_exists: bool | None = None
    preimage_hash: str | None = None
    # Daecore's entry as the review read it, for a file others also write; see ``_entry_digest``.
    reviewed_entry: str | None = None
    # The removal recipe above survives resolution and journal replay. Its
    # outcome is separate: publish payload bytes or unlink the target.
    payload: bytes | None = None
    unlink: bool = False


@dataclass
class UninstallReport:
    """Result of running an `UninstallItem`."""

    item: UninstallItem
    status: str  # 'removed' | 'noop' | 'skip' | 'warn' | 'deferred' | 'error'
    detail: str = ''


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
        item if item.planned_status != 'unresolved' else _resolve_uninstall_item(item)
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


def _resolve_uninstall_item(item: UninstallItem) -> UninstallItem:
    """Read one target once and freeze its removal result and preimage."""
    item = replace(item, payload=None, unlink=False)
    try:
        if 'shared.skill.daecore-management@1' in item.sentinels:
            from daecore.setup.merge.skill_file import validate_skill_path

            validate_skill_path(item.target_path)
        existing_bytes = item.target_path.read_bytes()
    except FileNotFoundError:
        return replace(
            item,
            planned_status='noop',
            planned_detail='file absent',
            preimage_exists=False,
            preimage_hash=None,
        )
    except OSError as exc:
        return replace(
            item,
            planned_status='error',
            planned_detail=exception_text.reason(exc),
            preimage_exists=True,
        )

    return replace(resolve_removal(item, existing_bytes), reviewed_entry=_entry_digest(item, existing_bytes))


def _entry_digest(item: UninstallItem, existing_bytes: bytes) -> str | None:
    """Daecore's entry in these bytes as setup's review reads it: a Markdown section or TOML blocks, which
    need nothing but the file. ``None`` when the bytes hold none or are not text, and for JSON, whose entry
    setup reads through the template an uninstall no longer has."""
    try:
        text = existing_bytes.decode('utf-8')
    except UnicodeDecodeError:
        return None
    if item.kind in ('markdown-remove-section', 'markdown-remove-section-keep-file'):
        return MarkdownSectionEngine(section=item.md_section or 'daecore-continuity').entry_digest(text, '')
    if item.kind == 'toml-remove-blocks':
        return TomlBlockEngine().entry_digest(text, '')
    return None


def resolve_removal(item: UninstallItem, existing_bytes: bytes) -> UninstallItem:
    """Freeze the removal of Daecore's content from these bytes of the target, and their preimage."""
    item = replace(item, payload=None, unlink=False)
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
            payload, removed, detail, husk = _plan_json_remove(
                item,
                existing,
            )
            if removed and husk:
                # Only containers emptied by this removal remain. Existing
                # empty user containers and every scalar preserve the file.
                return replace(
                    item,
                    unlink=True,
                    planned_status='removed',
                    planned_detail=f'{detail}; empty file removed',
                    preimage_exists=True,
                    preimage_hash=preimage_hash,
                )
        elif item.kind in ('markdown-remove-section', 'markdown-remove-section-keep-file'):
            eng = MarkdownSectionEngine(
                section=item.md_section or 'daecore-continuity',
            )
            new_text, removed = eng.remove(existing)
            if removed and not new_text.strip() and item.kind == 'markdown-remove-section':
                # Nothing but the Daecore section lived here — the file was
                # created by setup, so removal deletes it instead of leaving
                # an empty husk behind. Any user content, however small,
                # preserves the file.
                return replace(
                    item,
                    unlink=True,
                    planned_status='removed',
                    planned_detail='section stripped; empty file removed',
                    preimage_exists=True,
                    preimage_hash=preimage_hash,
                )
            payload = new_text.encode('utf-8') if removed else None
            detail = 'section stripped' if removed else 'section absent'
        elif item.kind == 'toml-remove-blocks':
            eng = TomlBlockEngine()
            new_text, removed = eng.remove(existing, sentinels=item.sentinels)
            if removed and not new_text.strip():
                # Same husk rule as the markdown branch: only the Daecore
                # blocks lived here, so removal deletes the file instead of
                # leaving an empty shell behind.
                return replace(
                    item,
                    unlink=True,
                    planned_status='removed',
                    planned_detail='blocks stripped; empty file removed',
                    preimage_exists=True,
                    preimage_hash=preimage_hash,
                )
            payload = new_text.encode('utf-8') if removed else None
            detail = 'owned blocks stripped' if removed else 'block(s) absent'
        else:
            return replace(
                item,
                planned_status='error',
                planned_detail=f'unknown kind {item.kind!r}',
                preimage_exists=True,
                preimage_hash=preimage_hash,
            )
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
        planned_status='removed' if removed else 'noop',
        planned_detail=detail,
        preimage_exists=True,
        preimage_hash=preimage_hash,
        payload=payload,
    )


def _plan_json_remove(
    item: UninstallItem,
    existing: str,
) -> tuple[bytes | None, bool, str, bool]:
    """Resolve a JSON removal without retaining a live merge-engine callback.

    Returns ``(payload, removed, detail, husk)``; ``husk`` is True when the
    post-removal document carries no content at all, so the caller deletes
    the file instead of writing back an empty shell.
    """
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
    prune_owned_entries(result, [])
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
        return None, False, 'no daecore entries found', False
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
    return payload, True, detail, husk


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
            # Another program saved a file that also holds Daecore's entry: the removal is made again on
            # what it saved, so only a version Daecore cannot read stops the plan.
            latest = resolve_removal(item, current)
            if latest.planned_status != 'error':
                continue
            detail = f'uninstall target could not be planned: {latest.planned_detail}'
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
        # An app can save Daecore's entry back into its file after the review found none.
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
    return UninstallReport(item=item, status='removed', detail=(
        item.planned_detail if item.planned_status == 'removed' else "removed Daecore's entry saved back into it"))


_LOST_SWAPS = 3


def _removal_on_latest(item: UninstallItem):
    """Remove Daecore's content from the latest bytes of a file other programs also write."""
    def settle():
        try:
            current = item.target_path.read_bytes()
        except FileNotFoundError:
            return None  # Nothing of Daecore's is left.
        if hashlib.sha256(current).hexdigest() == item.preimage_hash:
            latest = item
        elif item.reviewed_entry is not None and _entry_digest(item, current) != item.reviewed_entry:
            # Only Daecore's entry was approved: an edit inside it since is the user's, never removed unseen.
            raise StaleTarget('entry')
        else:
            latest = resolve_removal(item, current)
        if latest.planned_status in ('noop', 'skip'):
            return None
        if latest.planned_status != 'removed':
            raise SetupError(f'uninstall target could not be planned: {latest.planned_detail}')
        return lambda: _publish_removal(latest)
    return settle


# === Orphaned memory bundle: reduce / count / manifest / purge ===

# UNAMBIGUOUS Daecore-authored names: their mere presence proves the directory
# is a Daecore home. The reducer deletes every entry it does not recognise, so
# before it sweeps ANYTHING the directory must prove ownership — a mistyped or
# repurposed DAECORE_HOME pointing at an unrelated directory must never have its
# contents destroyed. Deliberately EXCLUDES generic names (`config.toml`,
# `runtime/`) that collide with countless unrelated projects; those are
# content-verified separately so a bare look-alike cannot authorise the sweep.
# Bare-name ownership markers: a Daecore-SPECIFIC filename whose mere existence
# is proof enough. Deliberately NARROW — generic names that collide with
# unrelated projects (a Java `.keystore` file, a foreign `orphaned.json`, an
# encrypted `meta.enc`, a `runtime/current` pointer) are content- or
# structure-verified below, never trusted by name alone.
_OWNERSHIP_MARKERS: tuple[str, ...] = (
    'daemon_events.jsonl',    # daemon event log — a Daecore-specific filename
)


def _is_daecore_registry_config(path: Path) -> bool:
    """True only when ``path`` is a Daecore registry ``workspaces.toml``.

    A file merely named ``workspaces.toml`` must never satisfy the ownership gate.
    Daecore's registry carries ``registry_version`` and/or a ``[[workspaces]]``
    array of ``workspace_id`` entries — a signature no unrelated file shares.
    """
    import tomllib
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    if 'registry_version' in data:
        return True
    workspaces = data.get('workspaces')
    return isinstance(workspaces, list) and any(
        isinstance(w, dict) and 'workspace_id' in w for w in workspaces
    )


def _is_daecore_runtime(path: Path) -> bool:
    """True only when ``path`` is Daecore's side-by-side runtime root.

    Requires a versioned ``daecore-*`` runtime directory — the Daecore-specific
    naming. A directory merely named ``runtime`` holding a bare ``current``
    pointer must NOT satisfy the gate (``current`` is a common marker name), so a
    foreign ``runtime/current`` layout can never authorise the sweep.
    """
    try:
        if not file_probe.path_is_dir(path):
            return False
        return any(
            file_probe.path_is_dir(child) and child.name.startswith('daecore-')
            for child in path.iterdir()
        )
    except OSError:
        return False


def _is_daecore_keystore(path: Path) -> bool:
    """True when ``path`` is Daecore's ``.keystore`` DIRECTORY holding sealed key
    material — never a bare FILE named ``.keystore`` (the default Java/Android
    keystore filename), which must not authorise the destructive sweep."""
    try:
        if not file_probe.path_is_dir(path):
            return False
        from daecore.security.key_material import owns_keystore_dir

        return owns_keystore_dir(path)
    except OSError:
        return False


def _is_daecore_manifest(path: Path) -> bool:
    """True when ``path`` is a Daecore ``orphaned.json`` bundle manifest — it
    parses as JSON carrying the Daecore manifest ``schema`` marker. A foreign
    file that merely shares the name never qualifies."""
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get('schema') == MANIFEST_SCHEMA


def _daecore_store_present(target: Path) -> bool:
    """True when ``target`` holds a Daecore-authored memory store.

    Authorising the destructive sweep requires Daecore-specific evidence:
    an encrypted ``store.enc`` below ``projects/``.
    """
    try:
        projects_root = target / 'projects'
        return file_probe.path_is_dir(projects_root) and any(
            file_probe.path_is_dir(child) and file_probe.path_is_file(child / 'store.enc')
            for child in projects_root.iterdir()
        )
    except OSError:
        return False


def _looks_like_daecore_home(target: Path) -> bool:
    """True when ``target`` carries a Daecore-authored artifact.

    Every admission is either an UNAMBIGUOUS Daecore-specific name (existence is
    proof) or CONTENT/STRUCTURE-verified. Generic names that collide with
    unrelated projects — ``config.toml``, ``runtime/``, ``index.db``, a bare
    ``memory/*.jsonl``, a Java ``.keystore`` FILE, a foreign ``orphaned.json``,
    an encrypted ``meta.enc`` — never authorise by mere existence, so a mistyped
    DAECORE_HOME cannot authorise the destructive sweep of an unrelated
    directory.
    """
    try:
        for name in _OWNERSHIP_MARKERS:
            if file_probe.path_exists(target / name):
                return True
        if _daecore_store_present(target):
            return True
        if _is_daecore_registry_config(target / 'workspaces.toml'):
            return True
        if _is_daecore_keystore(target / _KEYSTORE_DIRNAME):
            return True
        if _is_daecore_manifest(target / BUNDLE_MANIFEST_FILENAME):
            return True
        return _is_daecore_runtime(target / _RUNTIME_DIRNAME)
    except OSError:
        return False


def _dangerous_root_reason(target: Path) -> str | None:
    """Reason ``target`` is a location no uninstall may sweep, or None.

    Applies even to a directory that carries ownership markers: if Daecore
    was ever (mis)configured to use the user home or a workspace root AS its
    home, its markers land next to everything the user owns — sweeping
    "unrecognised" entries there is exactly the disaster this refuses.
    """
    try:
        resolved = target.resolve()
    except OSError as exc:
        return f'cannot resolve {target} ({exception_text.reason(exc)})'
    if resolved.parent == resolved:
        return 'refusing to operate on a filesystem root'
    # Refuse a target that CONTAINS the user home or the cwd, not only one equal
    # to them. An ancestor sweep is the disaster: if DAECORE_HOME was pointed at a
    # monorepo/workspace root above the cwd (or above home), reducing "target"
    # would recursively delete the live repository and its siblings. `X.is_relative_to(resolved)`
    # is True when `resolved` is `X` itself OR any ancestor of `X`, so it covers
    # both the equality and the ancestor case in one check.
    for name, anchor in (('user home directory', Path.home), ('current working directory', Path.cwd)):
        try:
            protected = anchor()
            # A named user profile may not exist yet. Keep its path protected.
            protected = protected.resolve(strict=file_probe.path_exists(protected))
        except (OSError, RuntimeError) as exc:
            return f'cannot resolve the {name} ({exception_text.reason(exc)})'
        if protected.is_relative_to(resolved):
            return f'refusing to operate on the {name} or an ancestor of it'
    return None


def _refuse_home_reduction(target: Path) -> str | None:
    """Reason the reducer must NOT sweep ``target``, or None to proceed.

    Two independent blast-radius gates: dangerous roots are refused
    unconditionally, and any other directory must carry a Daecore ownership
    marker before its unrecognised entries may be deleted. A marker-less
    directory with nothing to delete passes (an empty or never-provisioned
    home reduces to a no-op, not an error).
    """
    reason = _dangerous_root_reason(target)
    if reason is not None:
        return reason
    if _looks_like_daecore_home(target):
        return None
    try:
        has_entries = any(target.iterdir())
    except OSError as exc:
        return f'cannot enumerate {target} ({exception_text.reason(exc)})'
    if has_entries:
        return (
            f'{target} contains no Daecore-authored artifact (config, runtime, '
            'index, store, or key material) — refusing to remove its contents'
        )
    return None


def preflight_home_reduction(target: Path) -> str | None:
    """Return a blast-radius refusal before an uninstall approval boundary.

    The destructive reducers retain their own fail-closed checks. This public
    read-only probe lets the command validate the exact same target before it
    asks for approval or stops the daemon.
    """
    if not file_probe.path_exists(target):
        return None
    return _refuse_home_reduction(target)


@dataclass(frozen=True)
class HomeSafetyProof:
    """Frozen filesystem identity for a destructive home operation.

    The ownership predicates prove that a path is eligible at one instant;
    this proof additionally binds approval to the same directory entry and,
    for purge, the same recognised store directories. It intentionally does
    not hash mutable store contents, which the running daemon may update before
    the maintenance lease is acquired.
    """

    target: Path
    resolved_target: Path
    target_identity: tuple[int, int, int, int] | None
    includes_stores: bool
    store_identities: tuple[tuple[str, Path, tuple[int, int, int, int]], ...]


def _filesystem_identity(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat(follow_symlinks=False)
    return (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mode)


def freeze_home_safety(
    target: Path, *, include_stores: bool = False,
) -> HomeSafetyProof:
    """Capture the path identities that one approved destructive plan owns."""
    from daecore.paths import memory_store_dirs

    target = Path(target)
    exists = file_probe.path_exists(target) or _is_fs_link(target)
    resolved = target.resolve(strict=False)
    target_identity = _filesystem_identity(target) if exists else None
    stores: list[tuple[str, Path, tuple[int, int, int, int]]] = []
    if exists and include_stores:
        for store in sorted(memory_store_dirs(target)):
            stores.append((
                str(store.relative_to(target)),
                store.resolve(strict=False),
                _filesystem_identity(store),
            ))
    return HomeSafetyProof(
        target=target,
        resolved_target=resolved,
        target_identity=target_identity,
        includes_stores=include_stores,
        store_identities=tuple(stores),
    )


def revalidate_home_safety(proof: HomeSafetyProof) -> str | None:
    """Return why a frozen destructive target is no longer the approved one."""
    try:
        current = freeze_home_safety(
            proof.target,
            include_stores=proof.includes_stores,
        )
    except OSError as exc:
        return (
            f'cannot revalidate {proof.target} '
            f'({exception_text.reason(exc)})'
        )
    if current.resolved_target != proof.resolved_target:
        return f'{proof.target} resolves to a different location after approval'
    if current.target_identity != proof.target_identity:
        return f'{proof.target} was replaced after approval'
    if current.store_identities != proof.store_identities:
        return f'{proof.target}: its memory store changed since the review'
    refusal = preflight_home_reduction(proof.target)
    if refusal is not None:
        return refusal
    return None


def _is_fs_link(path: Path) -> bool:
    """True when ``path`` is itself a filesystem link — a symlink on any
    platform or a Windows directory junction. Anything true here must be
    removed AS a link (delete the link entry, never the tree it points at):
    a linked directory can target a location outside the Daecore home, so
    recursing through it would delete files this process does not own.
    """
    return file_probe.path_is_symlink(path) or file_probe.path_is_junction(path)


def _same_entry(entry: Path, named: Path) -> bool:
    """Whether ``entry`` is the file or folder Daecore opens as ``named``.

    Windows resolves a path to its name's case on disk, so resolved paths compare there. Elsewhere a
    resolved path keeps the case it was given, and on a case-insensitive macOS volume a folder named in
    another case is still the one Daecore opens, so file identity decides.
    """
    if entry.resolve() == named.resolve():
        return True
    if os.name == 'nt':
        return False
    entry_stat, named_stat = file_probe.path_stat(entry), file_probe.path_stat(named)
    return entry_stat is not None and named_stat is not None and os.path.samestat(entry_stat, named_stat)


def _remove_path(path: Path, *, dry_run: bool, bundle_payload: bool = False) -> UninstallReport:
    """Remove one non-bundle home artifact (file or dir tree), best-effort.

    A busy or ACL-denied path reports ``error`` rather than raising, so the
    reduce pass finishes and the receipt shows exactly what could not go.
    A symlink or junction is unlinked as a link — the target tree is never
    entered (``os.unlink`` removes directory links on Windows without
    touching their contents).
    """
    item = UninstallItem(
        target_path=path,
        kind='remove-non-bundle',
        rationale='Non-bundle home artifact (index, model cache, config/registry, backups, logs, assurance state)',
    )
    try:
        linked = _is_fs_link(path)
        if not linked and not file_probe.path_exists(path):
            return UninstallReport(item=item, status='noop', detail='absent')
        if dry_run:
            return UninstallReport(item=item, status='removed', detail=f'dry-run: would remove {path}')
        linked_store = path.resolve(strict=True) if bundle_payload and linked else None
        if not linked and file_probe.path_is_dir(path):
            shutil.rmtree(physical_path(path))
        else:
            path.unlink()
    except (OSError, RuntimeError) as exc:
        return UninstallReport(item=item, status='error', detail=exception_text.reason(exc))
    if linked_store is not None:
        return UninstallReport(
            item=UninstallItem(
                target_path=path, kind='purge-store-residue',
                rationale='linked store: contents survive at the physical location',
            ),
            status='warn',
            detail=f'removed the link only; store contents at {linked_store} were left on disk — remove them manually',
        )
    return UninstallReport(item=item, status='removed', detail=f'removed {path}')


def reduce_home_to_bundle(
    daecore_home: Path | None = None,
    *,
    dry_run: bool = False,
    remove_runtime: Callable[[Path], UninstallReport] | None = None,
) -> list[UninstallReport]:
    """Reduce the Daecore home to the orphaned memory bundle.

    Preserve exactly three things: every recognised memory store
    (``paths.memory_store_dirs`` — the SHARED store-recognition set, so the
    reducer can never eat a layout the presence probe calls a store), the
    sealed-key material (``.keystore/`` — where a sealing provider owns this
    home, the only copy of the store's key), and the ``orphaned.json`` manifest. Everything else
    under the home is removed: index, model caches, config/registry, backups,
    logs, and the assurance store.

    Preserve-by-ALLOWLIST, not delete-by-denylist: an unrecognised top-level
    entry is deleted, but any recognised store is preserved wholesale, so a new
    encrypted store layout is never silently destroyed.

    ``runtime/`` is routed through ``remove_runtime`` (the busy-interpreter-
    tolerant remover injected by the CLI) instead of a blind ``rmtree`` that
    would choke on the Windows venv this process may be running from.

    Links bound the blast radius: a symlink or junction is only ever removed
    AS a link, and nothing is deleted whose physical location resolves outside
    the home. A linked ``projects/`` root (whose children live elsewhere) is
    preserved wholesale with a loud skip rather than swept through.

    Ownership bounds it further: the sweep refuses dangerous roots and any
    directory carrying no Daecore-authored artifact (see
    :func:`_refuse_home_reduction`) — deleting the unrecognised contents of a
    directory that was never a Daecore home is data destruction, not cleanup.
    A refusal returns one ``error`` report and touches nothing.
    """
    from daecore.paths import memory_store_dirs

    target = daecore_home if daecore_home is not None else home()
    reports: list[UninstallReport] = []
    if not file_probe.path_exists(target):
        return reports

    refusal = _refuse_home_reduction(target)
    if refusal is not None:
        return [UninstallReport(
            item=UninstallItem(
                target_path=target,
                kind='refuse-home-reduction',
                rationale='blast-radius guard: ownership / dangerous-root check',
            ),
            status='error',
            detail=refusal,
        )]

    from daecore.memory.canonical.erasure_ledger import ERASURE_LEDGER_FILENAME

    physical_home = target.resolve()
    stores = memory_store_dirs(target)
    runtime_root = target / _RUNTIME_DIRNAME
    # The erasure authority travels with the memory it fences. The preserved
    # store carries a monotone erasure-generation floor; deleting the ledger here
    # would hand re-adoption a store that proves erasures happened next to an
    # installation that cannot, and every owned-memory publication path would
    # then fail closed forever. Pending requests live in this same encrypted
    # authority and therefore survive the orphan interval with it.
    spine = (
        target / _KEYSTORE_DIRNAME,
        target / BUNDLE_MANIFEST_FILENAME,
        target / ERASURE_LEDGER_FILENAME,
        target / f'{ERASURE_LEDGER_FILENAME}-wal',
        target / f'{ERASURE_LEDGER_FILENAME}-shm',
    )
    # Every entry is matched as Daecore opens it (_same_entry), so under a case
    # variation the reducer cannot diverge from memory_store_dirs and delete a
    # store the presence probe would preserve.
    projects_root = target / _PROJECTS_DIRNAME

    for entry in sorted(target.iterdir()):
        resolved = entry.resolve()
        if any(_same_entry(entry, named) for named in spine):
            continue  # sealed key material, manifest, erasure authority — the bundle's spine
        if _same_entry(entry, runtime_root):
            reports.append(
                remove_runtime(entry) if remove_runtime is not None
                else _remove_path(entry, dry_run=dry_run)
            )
            continue
        if any(_same_entry(entry, store) for store in stores):
            continue  # an encrypted store — preserve wholesale
        if _same_entry(entry, projects_root) and file_probe.path_is_dir(entry):
            if _is_fs_link(entry):
                # A linked projects root — its children live outside the
                # physical home, so sweeping through it would delete files
                # beyond this uninstall's blast radius. Preserve it wholesale
                # and say so; any recognised stores behind it stay intact.
                reports.append(UninstallReport(
                    item=UninstallItem(
                        target_path=entry,
                        kind='preserve-linked-path',
                        rationale='projects root is a link; children resolve outside the home',
                    ),
                    status='skip',
                    detail=f'link to {resolved}; stray children left untouched',
                ))
                continue
            # Preserve the recognised per-project stores; sweep stray children.
            for child in sorted(entry.iterdir()):
                child_resolved = child.resolve()
                if any(_same_entry(child, store) for store in stores):
                    continue
                if not _is_fs_link(child) and not child_resolved.is_relative_to(physical_home):
                    # A real directory resolving outside the physical home
                    # (a mount point, an unrecognised reparse form) — refuse
                    # rather than reach past the blast radius. A link is fine
                    # here: _remove_path deletes the link entry only.
                    reports.append(UninstallReport(
                        item=UninstallItem(
                            target_path=child,
                            kind='preserve-linked-path',
                            rationale='resolves outside the Daecore home',
                        ),
                        status='skip',
                        detail=f'resolves to {child_resolved}, outside the home; refusing to remove',
                    ))
                    continue
                reports.append(_remove_path(child, dry_run=dry_run))
            continue
        reports.append(_remove_path(entry, dry_run=dry_run))
    return reports


def remove_bundle_payload(
    daecore_home: Path | None = None,
    *,
    dry_run: bool = False,
) -> list[UninstallReport]:
    """Delete encrypted payload bytes while their key still exists.

    This is the irreversible first half of purge. It removes every recognised
    memory store and the erasure authority, but deliberately leaves key
    material and the manifest untouched. A failed payload removal therefore
    cannot strand surviving ciphertext without its only key.

    A store directory that is itself a link (the operator relocated it by
    symlink/junction) is unlinked as a link — the contents at the physical
    location are NOT deleted through it; the report says so loudly. The purge
    contract is that nothing of this home survives. Linked store bytes require
    manual removal; purge then stays incomplete and keeps their key.
    """
    from daecore.paths import memory_store_dirs

    target = daecore_home if daecore_home is not None else home()
    reports: list[UninstallReport] = []
    if not file_probe.path_exists(target):
        return reports
    from daecore.memory.canonical.erasure_ledger import ERASURE_LEDGER_FILENAME

    targets: list[Path] = list(memory_store_dirs(target))
    # The encrypted erasure authority was preserved with the memory spine;
    # purge means nothing of this home survives.
    targets.extend(
        path for path in (
            target / ERASURE_LEDGER_FILENAME,
            target / f'{ERASURE_LEDGER_FILENAME}-wal',
            target / f'{ERASURE_LEDGER_FILENAME}-shm',
        ) if file_probe.path_exists(path)
    )
    for path in targets:
        reports.append(_remove_path(path, dry_run=dry_run, bundle_payload=True))
    return reports


def remove_bundle_custody(
    daecore_home: Path | None = None,
    *,
    dry_run: bool = False,
) -> list[UninstallReport]:
    """Remove the owned custody directory and orphan manifest after keys.

    The caller may reach this only after payload absence is proven and the
    frozen key-deletion plan completed. Ownership is verified from content,
    never from the two filenames alone.
    """
    target = Path(daecore_home if daecore_home is not None else home())
    if not file_probe.path_exists(target):
        return []
    targets: list[Path] = []
    keystore = target / _KEYSTORE_DIRNAME
    if file_probe.path_exists(keystore) and _is_daecore_keystore(keystore):
        targets.append(keystore)
    manifest = target / BUNDLE_MANIFEST_FILENAME
    if file_probe.path_exists(manifest) and _is_daecore_manifest(manifest):
        targets.append(manifest)
    return [_remove_path(path, dry_run=dry_run) for path in targets]


def remove_home_root(
    daecore_home: Path | None = None, *, dry_run: bool = False, keep_runtime: bool = False,
) -> UninstallReport:
    """`--purge` final step: remove the (bundle-stripped) home directory itself
    so nothing of this home survives, including the now-empty ``projects/``
    and the home dir. Best-effort: a busy runtime remnant on
    Windows reports ``error`` with
    the pipx hint rather than raising. It runs only after payload absence,
    exact key deletion, and custody-directory removal have been proved, so a
    failure here is residual empty-home/runtime cleanup rather than stranded
    ciphertext.

    ``keep_runtime`` leaves the runtime and so the home for the launcher,
    which removes both once this process has exited.
    """
    target = daecore_home if daecore_home is not None else home()
    item = UninstallItem(
        target_path=target,
        kind='remove-home-root',
        rationale='Daecore home directory (final --purge wipe)',
    )
    if not file_probe.path_exists(target):
        return UninstallReport(item=item, status='noop', detail='absent')
    # Dangerous-root guard only: by the time this final wipe runs, the reduce
    # and bundle passes have already removed the ownership markers, so the
    # marker gate cannot apply here — but a home that IS the filesystem root,
    # the user home, or the cwd must still never be rmtree'd.
    danger = _dangerous_root_reason(target)
    if danger is not None:
        return UninstallReport(item=item, status='error', detail=danger)
    if dry_run:
        return UninstallReport(item=item, status='removed', detail=f'dry-run: would remove {target}')
    if keep_runtime:
        failed = [
            report.detail for entry in target.iterdir() if entry.name.casefold() != _RUNTIME_DIRNAME
            if (report := _remove_path(entry, dry_run=False)).status == 'error'
        ]
        if failed:
            return UninstallReport(item=item, status='error', detail='; '.join(failed))
        return UninstallReport(item=item, status='deferred', detail=f'{target} goes when this command exits')
    try:
        shutil.rmtree(physical_path(target))
    except OSError as exc:
        return UninstallReport(
            item=item, status='error',
            detail=(
                f'{exception_text.reason(exc)} -- a runtime file is still in use (likely the '
                'running interpreter). Review the retained path after Daecore processes exit'
            ),
        )
    return UninstallReport(item=item, status='removed', detail=f'removed {target}')


@dataclass(frozen=True)
class BundleStoreProof:
    """One encrypted store proved readable through the product schema."""

    relative_path: str
    physical_path: Path
    identity: tuple[int, int, int, int]
    record_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            'relative_path': self.relative_path,
            'physical_path': str(self.physical_path),
            'identity': list(self.identity),
            'record_count': self.record_count,
        }


@dataclass(frozen=True)
class BundleAdoptionProof:
    """Read-only proof that a later install can adopt the preserved bundle."""

    home: Path
    home_id: str | None
    provider: str | None
    stores: tuple[BundleStoreProof, ...]
    erasure_present: bool
    erasure_marker_count: int

    @property
    def record_count(self) -> int:
        return sum(store.record_count for store in self.stores)

    def as_dict(self) -> dict[str, Any]:
        return {
            'home': str(self.home),
            'home_id': self.home_id,
            'provider': self.provider,
            'stores': [store.as_dict() for store in self.stores],
            'erasure_present': self.erasure_present,
            'erasure_marker_count': self.erasure_marker_count,
            'record_count': self.record_count,
        }


def _bundle_file_identity(path: Path) -> tuple[int, int, int, int]:
    stat_result = path.stat()
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
    )


def prove_bundle_adoptable(
    daecore_home: Path | None = None, *, config: Any = None,
) -> BundleAdoptionProof:
    """Prove every preserved encrypted authority is readable and current.

    A standard uninstall promises that a later install can adopt the bundle.
    That promise is load-bearing: an unavailable key, corrupt SQLCipher page,
    or unsupported store schema refuses before any host or home mutation.
    Empty homes are valid and need no key.
    """
    from daecore.memory.canonical.erasure_ledger import (
        ErasureAuthority,
        erasure_ledger_path,
    )
    from daecore.memory.canonical.store_schema import validate_encrypted_schema
    from daecore.paths import memory_store_dirs
    from daecore.security.key_material import (
        derive_project_key,
        home_identity,
        resolve_master,
    )
    from daecore.storage.database import open_encrypted_db, verify_page_integrity

    target = Path(daecore_home if daecore_home is not None else home())
    store_dirs = tuple(sorted(memory_store_dirs(target)))
    erasure_path = erasure_ledger_path(target)
    erasure_present = file_probe.path_is_file(erasure_path)
    try:
        home_id = home_identity(create=False, home=target)
    except Exception as exc:
        raise RuntimeError(f'home identity is not readable: {exc}') from exc
    if not store_dirs and not erasure_present:
        return BundleAdoptionProof(
            target.resolve(strict=False), home_id, None, (), False, 0,
        )

    try:
        master = resolve_master(config=config, home=target)
    except Exception as exc:
        raise RuntimeError(
            f'the encrypted memory bundle cannot resolve its key: '
            f'{exception_text.reason(exc)}'
        ) from exc

    proved: list[BundleStoreProof] = []
    for store_dir in store_dirs:
        store_path = store_dir / 'store.enc'
        connection = None
        try:
            connection = open_encrypted_db(
                store_path,
                derive_project_key(master.key, store_dir.name),
                mode='recovery-ro',
            )
            if not verify_page_integrity(connection):
                raise RuntimeError('SQLCipher page integrity check failed')
            validate_encrypted_schema(connection)
            row = connection.execute('SELECT COUNT(*) FROM records').fetchone()
            count = int(row[0])
        except Exception as exc:
            raise RuntimeError(
                f'encrypted memory store {store_path} is not adoptable: '
                f'{exception_text.reason(exc)}'
            ) from exc
        finally:
            if connection is not None:
                connection.close()
        proved.append(BundleStoreProof(
            relative_path=str(store_dir.relative_to(target)),
            physical_path=store_dir.resolve(strict=False),
            identity=_bundle_file_identity(store_path),
            record_count=count,
        ))

    marker_count = 0
    if erasure_present:
        authority = None
        try:
            authority = ErasureAuthority.open(
                target,
                master_key=master.key,
                create=False,
                read_only=True,
            )
            marker_count = authority.marker_count()
        except Exception as exc:
            raise RuntimeError(
                f'erasure authority {erasure_path} is not adoptable: '
                f'{exception_text.reason(exc)}'
            ) from exc
        finally:
            if authority is not None:
                authority.close()

    return BundleAdoptionProof(
        target.resolve(strict=False),
        home_id,
        master.provider.value,
        tuple(proved),
        erasure_present,
        marker_count,
    )


def write_orphaned_manifest(
    daecore_home: Path | None = None,
    *,
    version: str,
    record_count: int | None,
    dry_run: bool = False,
    created_at: str | None = None,
) -> tuple[bool, str]:
    """Write ``<home>/orphaned.json``; return ``(ok, detail)``.

    Call LAST, after the reducer, so the reduce pass can never delete the
    manifest it just wrote. ``created_at`` is injectable for deterministic
    tests; production stamps UTC now.
    """
    target = daecore_home if daecore_home is not None else home()
    manifest_path = target / BUNDLE_MANIFEST_FILENAME
    if dry_run:
        return (True, f'dry-run: would write {BUNDLE_MANIFEST_FILENAME}')
    if created_at is None:
        from daecore.time_utils import utc_now
        created_at = utc_now().isoformat()
    payload = {
        'schema': MANIFEST_SCHEMA,
        'daecore_version': version,
        'created_at': created_at,
        'record_count': record_count,
    }
    try:
        target.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    except OSError as exc:
        return (False, exception_text.reason(exc))
    return (True, f'wrote {BUNDLE_MANIFEST_FILENAME}')


def read_orphaned_manifest(daecore_home: Path | None = None) -> dict | None:
    """Only absence permits setup to skip verification of a retained bundle."""
    from daecore.file_read import read_bounded_regular

    target = daecore_home if daecore_home is not None else home()
    path = target / BUNDLE_MANIFEST_FILENAME
    try:
        data = json.loads(read_bounded_regular(path, max_bytes=65536).decode('utf-8'))
    except FileNotFoundError:
        return None
    if (not isinstance(data, dict) or type(data.get('schema')) is not int or data['schema'] != MANIFEST_SCHEMA
            or not isinstance(data.get('daecore_version'), str) or not data['daecore_version']
            or not isinstance(data.get('created_at'), str) or not data['created_at']
            or 'record_count' not in data
            or (data['record_count'] is not None and (type(data['record_count']) is not int or data['record_count'] < 0))):
        raise ValueError('invalid retained memory manifest')
    return data


def delete_orphaned_manifest(daecore_home: Path | None = None) -> bool:
    """Remove the manifest once install has adopted the bundle. Best-effort."""
    target = daecore_home if daecore_home is not None else home()
    path = target / BUNDLE_MANIFEST_FILENAME
    try:
        path.unlink()
        return True
    except OSError:
        return False
