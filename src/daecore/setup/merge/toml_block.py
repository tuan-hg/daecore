"""TOML sentinel-anchored block upsert engine.

Ownership marker `# _daecore_owned: <sentinel>` precedes each owned
table. Upsert keys on the sentinel rather than the table path so
renames don't duplicate entries. The standard TOML parser validates output;
line-based splicing preserves comments and ownership boundaries verbatim.
"""
from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.sentinel.marker import parse_marker

from ._publish import publish_text, render_diff
from .types import (
    MergeAction,
    MergePlan,
    SetupError,
    require_setup_write_authority,
)

SENTINEL_RE = re.compile(r'^\s*#\s*_daecore_owned:\s*(?P<sentinel>[A-Za-z0-9_.@-]+)\s*$')
TEMPLATE_MARKER_RE = re.compile(
    r'^\s*#\s*daecore-setup-template:\s*(?P<body>.+?)\s*$'
)
TABLE_HEADER_RE = re.compile(
    r'^\s*\[(?P<array>\[)?(?P<table>[^\]]+)\](?(array)\])\s*(?:#.*)?$'
)


@dataclass(frozen=True)
class SentinelBlock:
    """One owned block: sentinel comment + its table + body, plus boundary indices."""

    sentinel: str
    start_line: int  # inclusive — the `_daecore_owned:` line
    end_line: int    # exclusive — first line NOT in the block
    text: str        # the full block as a single string, ending in `\n`


class TomlBlockEngine:
    """TOML engine — sentinel-comment-anchored block upsert; preserves user tables.

    ``retired_sentinels`` name owned blocks an earlier template shipped outside
    the namespaces this one owns, and ``retired_tables`` unmarked tables (as
    dotted keys) that no longer configure anything; a plan removes both.
    """

    name = 'toml-block'

    def __init__(self, *, retired_sentinels=(), retired_tables=()) -> None:
        self._retired_sentinels = frozenset(_sentinel_base(sentinel) for sentinel in retired_sentinels)
        self._retired_tables = frozenset(tuple(table.split('.')) for table in retired_tables)

    def plan(
        self,
        existing: str | None,
        template: str,
        version: str,
        *,
        template_hash: str,
    ) -> MergePlan:
        template = normalise_newlines(template).rstrip('\n') + '\n'
        template_blocks = _scan_sentinel_blocks(template)
        if not template_blocks:
            raise SetupError(
                'TOML template carries no `# _daecore_owned: <sentinel>` blocks; '
                'cannot derive ownership boundaries.'
            )

        rendered_owned = ''.join(block.text for block in template_blocks)
        installed_hash = compute_content_hash(rendered_owned)
        marker_line = self._render_marker_line(version, template_hash, installed_hash)
        owned_servers = _owned_mcp_server_names(template_blocks)

        if existing is None:
            payload = marker_line + '\n\n' + rendered_owned
            self._validate_toml(payload)
            self._assert_host_safe(payload, owned_servers)
            return MergePlan(
                action=MergeAction.CREATE,
                target_path=Path('<unbound>'),
                payload=payload,
                diff_preview=render_diff('', payload),
                rationale='File absent; writing fresh Daecore TOML blocks.',
            )

        existing_text = normalise_newlines(existing).rstrip('\n') + '\n'
        existing_block_sequence = _scan_sentinel_blocks(existing_text)
        existing_blocks = {b.sentinel: b for b in existing_block_sequence}
        existing_marker = _scan_template_marker(existing_text)

        new_text, spliced_block_text = _splice_blocks(
            existing_text, template_blocks, marker_line,
            retired_sentinels=self._retired_sentinels, retired_tables=self._retired_tables,
        )
        new_owned_hash = compute_content_hash(spliced_block_text)

        self._validate_toml(new_text)
        # Host-safety guard: never emit a payload that would leave a Daecore MCP
        # server transport-less (that state bricks the host's config parse).
        self._assert_host_safe(new_text, owned_servers)

        # If the CURRENT on-disk config already cannot launch the host — a
        # Daecore MCP server has sub-tables but no transport (e.g. the base
        # [mcp_servers.daecore] table went missing while .env / .tools remain) —
        # that is damage, NOT user customization. Heal it via a refresh that
        # APPLIES under --yes, overriding the customized-skip path; the spliced
        # payload restores the missing block(s).
        existing_broken = _mcp_servers_without_transport(existing_text, owned_servers)
        if existing_broken:
            # A base table that is PRESENT but transport-less (its `command`
            # rendered to '') cannot be repaired by appending — it must be
            # REPLACED. Fall back to the full splice (which re-stamps present
            # owned blocks to template) for that case; the full payload was
            # already validated + host-safe-checked above. A base that is
            # entirely MISSING (only orphaned .env / .tools sub-tables remain) is
            # healed by the MINIMAL splice: append the missing block and leave
            # present, healthy siblings (a hand-edited .env) exactly as on disk.
            any_present_broken = any(
                _base_table_present(existing_text, server) for server in existing_broken
            )
            if any_present_broken:
                heal_text, heal_owned = new_text, spliced_block_text
                heal_rationale = (
                    'Host config unusable: Daecore MCP server(s) '
                    f'{", ".join(existing_broken)} present but transport-less; '
                    'healing by restoring the template block(s) to make the host '
                    'launch again.'
                )
            else:
                # MISSING base (only orphaned .env / .tools remain) → MINIMAL heal:
                # append the missing block, leaving present healthy siblings
                # exactly as on disk. The marker keeps the TEMPLATE hash so a
                # hand-edited surviving sibling is correctly classified CUSTOMIZED
                # on the next run (protected + prompted, never silently reset).
                # That marker-vs-on-disk mismatch is deliberate, not incoherence:
                # plan.metadata['installed_hash'] is advisory and unread; the
                # embedded marker is the sole input to the next run's classifier.
                heal_text, heal_owned = _splice_blocks(
                    existing_text, template_blocks, marker_line, replace_present=False,
                    retired_sentinels=self._retired_sentinels, retired_tables=self._retired_tables,
                )
                heal_rationale = (
                    'Host config unusable: Daecore MCP server(s) '
                    f'{", ".join(existing_broken)} have no transport; healing to '
                    'restore host launch (existing owned blocks preserved).'
                )
            self._validate_toml(heal_text)
            self._assert_host_safe(heal_text, owned_servers)
            return MergePlan(
                action=MergeAction.STALE_REFRESH,
                target_path=Path('<unbound>'),
                payload=heal_text,
                diff_preview=render_diff(existing_text, heal_text),
                rationale=heal_rationale,
                metadata={'installed_hash': compute_content_hash(heal_owned)},
            )

        retired_present = _retired_present(
            existing_text, existing_block_sequence, self._retired_sentinels, self._retired_tables,
        )
        if (
            not retired_present
            and existing_marker is not None
            and existing_marker.matches_template(template_hash)
            and existing_marker.installed_hash == new_owned_hash
            and existing_marker.installed_hash == compute_content_hash(
                ''.join(existing_blocks[b.sentinel].text for b in template_blocks
                        if b.sentinel in existing_blocks)
            )
        ):
            return MergePlan(
                action=MergeAction.NOOP,
                target_path=Path('<unbound>'),
                payload=None,
                rationale='Codex TOML already matches the current Daecore template.',
            )

        # CUSTOMIZED detection: the recorded INSTALLED_HASH must match the
        # owned blocks on disk. The template that recorded it may have
        # shipped blocks this one renamed or dropped, so each rendering a
        # template can have written is tried: the blocks this template
        # ships, in its order; every owned-namespace block on disk in file
        # order; and those together with the retired blocks an earlier
        # template also shipped. A user edit matches none.
        if existing_marker is not None and existing_marker.installed_hash is not None and existing_blocks:
            namespaces = _owned_namespaces(template_blocks)
            untouched = {
                compute_content_hash(''.join(
                    existing_blocks[b.sentinel].text for b in template_blocks if b.sentinel in existing_blocks
                )),
                compute_content_hash(''.join(
                    block.text for block in existing_block_sequence
                    if _in_owned_namespace(block.sentinel, namespaces)
                )),
                compute_content_hash(''.join(
                    block.text for block in existing_block_sequence
                    if _in_owned_namespace(block.sentinel, namespaces)
                    or _sentinel_base(block.sentinel) in self._retired_sentinels
                )),
            }
            if existing_marker.installed_hash not in untouched:
                return MergePlan(
                    action=MergeAction.CUSTOMIZED,
                    target_path=Path('<unbound>'),
                    payload=new_text,
                    diff_preview=render_diff(existing_text, new_text),
                    rationale=(
                        'Daecore-owned TOML blocks have been edited since install. '
                        'Run `daecore setup --refresh-templates` to resolve (prompts first).'
                    ),
                )

        if not existing_blocks:
            action = MergeAction.MERGE_KEYS
            rationale = 'No Daecore blocks present; inserting alongside existing tables.'
        else:
            action = MergeAction.STALE_REFRESH
            rationale = 'Older Daecore template recorded; refreshing TOML blocks.'

        return MergePlan(
            action=action,
            target_path=Path('<unbound>'),
            payload=new_text,
            diff_preview=render_diff(existing_text, new_text),
            rationale=rationale,
            metadata={'installed_hash': new_owned_hash},
        )

    def apply(self, path: Path, plan: MergePlan) -> None:
        if not plan.is_writable or plan.payload is None:
            return
        require_setup_write_authority()
        publish_text(path, plan.payload)

    def remove(self, existing: str, sentinels: list[str]) -> tuple[str, bool]:
        """Strip Daecore-owned blocks for the requested sentinels, host-safely.

        Returns `(new_text, was_removed)`. Idempotent — returns
        `(existing, False)` when there is nothing owned to strip.

        HOST-SAFETY: removing a Daecore MCP *server* removes its ENTIRE owned
        subtree, not only the requested base sentinel. The base
        `[mcp_servers.daecore]` block carries the transport (`command`); its
        `.env` / `.tools.*` siblings are SEPARATE owned blocks. Stripping only the
        base would orphan the siblings transport-less, and Codex rejects the
        WHOLE config with "invalid transport" — the exact brick an uninstall must
        never produce. So the removal EXPANDS to every owned block in the same
        `mcp_servers.<server>` namespace as any requested sentinel, and a final
        structural sweep drops any non-sentinel sub-table a user hand-added under
        a removed server. The result can never leave a targeted server present
        but transport-less. The template-marker line is dropped once no owned
        blocks remain.
        """
        existing_text = normalise_newlines(existing).rstrip('\n') + '\n'
        existing_blocks = _scan_sentinel_blocks(existing_text)
        target_sentinels = set(sentinels)
        targeted_servers = _servers_from_sentinels(target_sentinels)

        # Expand the removal to the whole owned subtree of each targeted server
        # so a stripped base never orphans its transport-less siblings.
        expanded = set(target_sentinels)
        for block in existing_blocks:
            server = _sentinel_server(block.sentinel)
            if server is not None and server in targeted_servers:
                expanded.add(block.sentinel)
        to_remove = [b for b in existing_blocks if b.sentinel in expanded]

        if not to_remove:
            # No owned sentinel block to strip. A hand-added, non-sentinel
            # sub-table under a targeted server could still dangle transport-less;
            # sweep it structurally, else the config is untouched.
            if targeted_servers and _mcp_servers_without_transport(
                existing_text, targeted_servers
            ):
                return _finalize_removal(
                    _strip_mcp_server_tables(existing_text, targeted_servers)
                ), True
            return existing, False

        lines = existing_text.splitlines(keepends=True)
        # Excise in reverse line order so earlier indices stay stable.
        for block in sorted(to_remove, key=lambda b: b.start_line, reverse=True):
            end = block.end_line
            # Eat trailing blank line to avoid double blanks.
            if end < len(lines) and lines[end].strip() == '':
                end += 1
            del lines[block.start_line:end]
        result = ''.join(lines)

        # Post-condition: no targeted server may survive present-but-transport-
        # less. A non-sentinel orphan sub-table can outlive the sentinel strip;
        # sweep the whole owned server subtree structurally so nothing dangles.
        if targeted_servers and _mcp_servers_without_transport(result, targeted_servers):
            result = _strip_mcp_server_tables(result, targeted_servers)

        return _finalize_removal(result), True

    @staticmethod
    def _render_marker_line(
        version: str,
        template_hash: str,
        installed_hash: str,
    ) -> str:
        return (
            f'# daecore-setup-template: v{version} sha:{template_hash} '
            f'content_hash:{installed_hash}'
        )

    def _validate_toml(self, text: str) -> None:
        try:
            # Arrays of hook tables may be separated by unrelated user tables.
            # tomlkit rejects some valid repetitions; no round-trip writer is
            # needed here, so validate against the standard TOML grammar.
            tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            raise SetupError(
                f'Generated TOML failed validation: {exc}',
            ) from exc

    def _assert_host_safe(self, text: str, owned_servers: set[str]) -> None:
        """Refuse to emit a payload that bricks the host's config parse.

        A stdio/http MCP server with no ``command`` and no ``url`` has no
        transport; the host (Codex) rejects the WHOLE config with "invalid
        transport", so the CLI cannot launch at all. Setup must never write
        such a state — a Daecore host adapter that cannot fully wire a server
        must fail LOUD and leave the host untouched, not commit a partial block.
        """
        broken = _mcp_servers_without_transport(text, owned_servers)
        if broken:
            raise SetupError(
                'Refusing to write a Codex config that would leave Daecore MCP '
                f'server(s) {", ".join(broken)} without a transport (no '
                'command / url); that state prevents the host CLI from '
                'launching. Setup aborted this host without modifying it. This '
                'indicates a Daecore template/merge fault, not a user error.',
            )


def _scan_sentinel_blocks(text: str) -> list[SentinelBlock]:
    """Return every `# _daecore_owned: ...` block in shipped order.

    Ordinary table blocks end at a blank, next sentinel or non-child table;
    this preserves existing unmarked user sub-tables after a blank. An owned
    array element also owns its children across formatting blanks until the
    next sentinel or sibling/non-child table. Its trailing blank/comment
    lines stay outside ownership so a following user group keeps its preface.
    """
    lines = text.splitlines(keepends=True)
    blocks: list[SentinelBlock] = []
    i = 0
    while i < len(lines):
        match = SENTINEL_RE.match(lines[i].rstrip('\n'))
        if not match:
            i += 1
            continue
        sentinel = match.group('sentinel')
        start = i
        j = i + 1
        owned_table: str | None = None
        owned_array = False
        owned_array_path: tuple[str, ...] | None = None
        while j < len(lines):
            if not lines[j].strip() and not owned_array:
                break
            if SENTINEL_RE.match(lines[j].rstrip('\n')):
                break  # next sentinel
            table_match = TABLE_HEADER_RE.match(lines[j].rstrip('\n'))
            if owned_array_path is not None:
                path = _toml_header_path(lines[j])
                if path is not None and not (
                    len(path) > len(owned_array_path) and path[:len(owned_array_path)] == owned_array_path
                ):
                    break
            elif table_match:
                table = table_match.group('table').strip()
                if owned_table is None:
                    owned_table = table
                    owned_array = table_match.group('array') is not None
                    if owned_array:
                        owned_array_path = _toml_header_path(lines[j])
                elif not table.startswith(owned_table + '.'):
                    break  # next non-child table
            j += 1
        end = j
        while owned_array and end > start + 1 and (
            not lines[end - 1].strip() or lines[end - 1].lstrip().startswith('#')
        ):
            end -= 1
        block_text = ''.join(lines[start:end])
        if not block_text.endswith('\n'):
            block_text += '\n'
        blocks.append(
            SentinelBlock(
                sentinel=sentinel,
                start_line=start,
                end_line=end,
                text=block_text,
            )
        )
        i = j
    return blocks


def _toml_header_path(line: str) -> tuple[str, ...] | None:
    """Compare array ownership by TOML keys, including quoted keys and dots."""
    if not line.lstrip().startswith('['):
        return None
    try:
        node = tomllib.loads(line)
    except tomllib.TOMLDecodeError:
        return None
    path: list[str] = []
    while isinstance(node, dict) and len(node) == 1:
        key, node = next(iter(node.items()))
        path.append(key)
        if isinstance(node, list) and len(node) == 1:
            node = node[0]
    return tuple(path) if path and node == {} else None


def _scan_template_marker(text: str):
    for line in text.splitlines():
        m = TEMPLATE_MARKER_RE.match(line)
        if m:
            return parse_marker(m.group('body'))
    return None


def _splice_blocks(
    existing: str,
    template_blocks: list[SentinelBlock],
    marker_line: str,
    *,
    replace_present: bool = True,
    retired_sentinels: frozenset[str] = frozenset(),
    retired_tables: frozenset[tuple[str, ...]] = frozenset(),
) -> tuple[str, str]:
    """Splice template blocks into `existing` by sentinel; return (new_text, owned_text).

    `owned_text` is the concatenated final-state of every Daecore-owned
    block (in shipped order, not on-disk order) — used to compute the
    INSTALLED_HASH that the marker line records.

    ``replace_present=False`` is the MINIMAL-HEAL mode: present owned blocks are
    left exactly as they are on disk (preserving any user edits) and only the
    MISSING template blocks are appended. The default full splice re-stamps
    present blocks to template content; the heal path uses the minimal mode so
    restoring a missing transport block never silently reverts a user's edit to
    a surviving sibling (e.g. a hand-set value in the `.env` block).
    """
    lines = existing.splitlines(keepends=True)
    template_by_sentinel = {b.sentinel: b for b in template_blocks}

    # Strip the previous template marker line and any trailing blank line
    # so the new marker can be re-anchored cleanly.
    marker_idx = _find_template_marker_line(lines)
    if marker_idx is not None:
        end = marker_idx + 1
        # Eat trailing blank line so the spacing stays one separator deep.
        if end < len(lines) and lines[end].strip() == '':
            end += 1
        del lines[marker_idx:end]

    lines = _replace_legacy_table_collisions(lines, template_blocks)
    lines = _prune_stale_owned_blocks(lines, template_blocks, retired_sentinels)
    lines = _strip_retired_tables(lines, retired_tables)

    # Re-scan blocks after marker deletion (indices shift).
    existing_after_marker = _scan_sentinel_blocks(''.join(lines))
    existing_index_after = {b.sentinel: b for b in existing_after_marker}

    # Replace existing blocks in place (shipped order — but only sentinels
    # already present; the rest are appended below).
    new_text_lines = list(lines)
    # Walk replacements in reverse line order to keep earlier indices stable.
    replacements = sorted(
        [
            (existing_index_after[s].start_line, existing_index_after[s].end_line, template_by_sentinel[s])
            for s in template_by_sentinel
            if s in existing_index_after
        ],
        key=lambda triple: triple[0],
        reverse=True,
    )
    if replace_present:
        for start, end, block in replacements:
            # Preserve a single newline boundary at the end of the spliced block.
            new_block_lines = block.text.splitlines(keepends=True)
            new_text_lines[start:end] = new_block_lines

    # Determine which sentinels are still missing — they need to be appended.
    spliced = ''.join(new_text_lines)
    spliced_index = {b.sentinel: b for b in _scan_sentinel_blocks(spliced)}
    appended: list[str] = []
    for block in template_blocks:
        if block.sentinel not in spliced_index:
            appended.append(block.text)

    if appended:
        if not spliced.endswith('\n'):
            spliced += '\n'
        if not spliced.endswith('\n\n'):
            spliced += '\n'
        spliced += '\n'.join(b.rstrip('\n') for b in appended) + '\n'

    # Prepend marker line + blank separator.
    final = marker_line + '\n\n' + spliced.lstrip('\n')
    # Re-collect owned blocks in shipped order from the final text.
    final_index = {b.sentinel: b for b in _scan_sentinel_blocks(final)}
    owned_text = ''.join(
        final_index[b.sentinel].text for b in template_blocks if b.sentinel in final_index
    )
    return final, owned_text


def _replace_legacy_table_collisions(
    lines: list[str],
    template_blocks: list[SentinelBlock],
) -> list[str]:
    """Migrate pre-sentinel Daecore TOML tables in place.

    Old setup builds and hand-written examples created
    `[mcp_servers.daecore]` without an ownership comment. Appending the
    modern sentinel block would produce duplicate TOML tables, so exact
    table-name collisions are replaced before the normal sentinel splice
    runs. Unrelated user tables remain untouched.
    """
    template_by_table: dict[str, SentinelBlock] = {}
    for block in template_blocks:
        table = _first_table_name(block.text)
        if table is not None and (
            table == 'mcp_servers' or table.startswith('mcp_servers.')
        ):
            template_by_table[table] = block
    if not template_by_table:
        return lines

    text = ''.join(lines)
    owned_ranges = [
        range(block.start_line, block.end_line)
        for block in _scan_sentinel_blocks(text)
    ]
    replacements: list[tuple[int, int, SentinelBlock]] = []
    for idx, raw in enumerate(lines):
        table = _table_name_from_line(raw)
        if table is None or table not in template_by_table:
            continue
        if any(idx in owned_range for owned_range in owned_ranges):
            continue
        replacements.append((idx, _table_end(lines, idx + 1), template_by_table[table]))

    if not replacements:
        return lines

    updated = list(lines)
    for start, end, block in sorted(replacements, key=lambda item: item[0], reverse=True):
        updated[start:end] = block.text.splitlines(keepends=True)
    return updated


def _first_table_name(text: str) -> str | None:
    for line in text.splitlines():
        table = _table_name_from_line(line)
        if table is not None:
            return table
    return None


def _table_name_from_line(line: str) -> str | None:
    match = TABLE_HEADER_RE.match(line.rstrip('\n'))
    if not match:
        return None
    return match.group('table').strip()


def _table_end(lines: list[str], start: int) -> int:
    idx = start
    while idx < len(lines):
        if TABLE_HEADER_RE.match(lines[idx].rstrip('\n')):
            break
        idx += 1
    return idx


def _owned_mcp_server_names(blocks: list[SentinelBlock]) -> set[str]:
    """Server names defined by ``[mcp_servers.<NAME>...]`` tables in `blocks`.

    Derived from the template so the transport check stays data-driven rather
    than hard-coding a server name. Codex is the only TOML host today, so in
    practice this returns ``{'daecore'}`` — but nothing here assumes that.
    """
    names: set[str] = set()
    for block in blocks:
        for line in block.text.splitlines():
            table = _table_name_from_line(line)
            if table and (table == 'mcp_servers' or table.startswith('mcp_servers.')):
                parts = table.split('.')
                if len(parts) >= 2 and parts[1]:
                    names.add(parts[1])
    return names


def _sentinel_server(sentinel: str) -> str | None:
    """The mcp server name a sentinel governs, e.g.
    ``codex.mcp_servers.daecore.env@1`` -> ``daecore``. None when the sentinel is
    not an ``mcp_servers`` block."""
    base = sentinel.rsplit('@', 1)[0]
    parts = base.split('.')
    if 'mcp_servers' in parts:
        idx = parts.index('mcp_servers')
        if idx + 1 < len(parts) and parts[idx + 1]:
            return parts[idx + 1]
    return None


def _servers_from_sentinels(sentinels) -> set[str]:
    """The set of mcp server names the requested sentinels target."""
    return {s for s in (_sentinel_server(x) for x in sentinels) if s}


def _base_table_present(text: str, server: str) -> bool:
    """True when the exact base table ``[mcp_servers.<server>]`` is in `text`.

    Distinguishes a base block that is PRESENT-but-transport-less (a ``command``
    that rendered to ``''`` — must be REPLACED to heal) from one that is entirely
    MISSING (only orphaned ``.env`` / ``.tools`` sub-tables remain — healed by
    APPENDING the missing block)."""
    target = f'mcp_servers.{server}'
    return any(_table_name_from_line(line) == target for line in text.splitlines())


def _strip_mcp_server_tables(text: str, server_names: set[str]) -> str:
    """Structurally delete every ``[mcp_servers.<s>]`` / ``[mcp_servers.<s>.*]``
    table for each ``s`` in `server_names` — the host-safety net for
    :meth:`TomlBlockEngine.remove`.

    After the owned SENTINEL blocks are stripped, a hand-added (non-sentinel)
    sub-table under a removed server would otherwise dangle transport-less.
    Table-header removal drops it so no targeted server survives without a
    transport. Exact server-name match (``mcp_servers.daecore`` and
    ``mcp_servers.daecore.*``, never ``mcp_servers.daecore_other``)."""
    if not server_names:
        return text
    targets = {f'mcp_servers.{s}' for s in server_names}
    lines = text.splitlines(keepends=True)
    spans: list[tuple[int, int]] = []
    idx = 0
    while idx < len(lines):
        table = _table_name_from_line(lines[idx])
        if table is not None and (
            table in targets or any(table.startswith(t + '.') for t in targets)
        ):
            end = _table_end(lines, idx + 1)
            spans.append((idx, end))
            idx = end
        else:
            idx += 1
    for start, end in sorted(spans, reverse=True):
        stop = end
        if stop < len(lines) and lines[stop].strip() == '':
            stop += 1
        del lines[start:stop]
    return ''.join(lines)


def _finalize_removal(text: str) -> str:
    """Drop the orphaned template marker (once no owned blocks remain) and
    collapse trailing blank-line drift left by excised owned blocks."""
    if not _scan_sentinel_blocks(text):
        lines = text.splitlines(keepends=True)
        marker_idx = _find_template_marker_line(lines)
        if marker_idx is not None:
            end = marker_idx + 1
            if end < len(lines) and lines[end].strip() == '':
                end += 1
            del lines[marker_idx:end]
        text = ''.join(lines)
    while text.endswith('\n\n\n'):
        text = text[:-1]
    return text


def _mcp_servers_without_transport(text: str, names: set[str]) -> list[str]:
    """Return which of `names` are present-but-transport-less in `text`.

    A host cannot launch a stdio/http MCP server that has no ``command`` and no
    ``url``; Codex rejects the WHOLE config with "invalid transport". That is
    the exact state a partial write leaves behind — ``[mcp_servers.daecore.env]``
    and ``[mcp_servers.daecore.tools.*]`` present, but the base
    ``[mcp_servers.daecore]`` table (which carries ``command``) missing.

    Present-but-transport-less is the failure. A server that is ENTIRELY absent
    is "not installed", not broken, and is not returned. An unparseable document
    is treated as broken for every requested name (the host cannot load it
    either).
    """
    if not names:
        return []
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError:  # host cannot load it; treat as broken
        return sorted(names)
    servers = doc.get('mcp_servers')
    if servers is None:
        return []
    broken: list[str] = []
    for name in sorted(names):
        try:
            cfg = servers.get(name)
        except (AttributeError, TypeError):
            cfg = None
        if cfg is None:
            continue  # entirely absent -> not installed, not broken
        try:
            cmd = cfg.get('command')
            url = cfg.get('url')
        except (AttributeError, TypeError):
            cmd = url = None
        # An EMPTY command/url is no transport either — a template variable that
        # rendered to '' is the exact fault _assert_host_safe exists to catch.
        has_transport = bool(
            (cmd is not None and str(cmd).strip())
            or (url is not None and str(url).strip())
        )
        if not has_transport:
            broken.append(name)
    return broken


def _in_owned_namespace(sentinel: str, namespaces: set[str]) -> bool:
    """Whether a version-stripped sentinel lies within one of the owned roots."""
    base = sentinel.rsplit('@', 1)[0]
    return any(base == ns or base.startswith(ns + '.') for ns in namespaces)


def _owned_namespaces(template_blocks: list[SentinelBlock]) -> set[str]:
    """Version-stripped sentinel roots the template owns.

    For Codex this is ``{'codex.mcp_servers.daecore'}`` — every shipped block
    (base table, ``.env``, ``.tools.*``) collapses to that server root. Used to
    bound stale-block pruning to Daecore's OWN namespace so user tables and
    foreign sentinels are never removed.
    """
    roots: set[str] = set()
    for block in template_blocks:
        base = block.sentinel.rsplit('@', 1)[0]
        parts = base.split('.')
        if 'mcp_servers' in parts:
            idx = parts.index('mcp_servers')
            if idx + 1 < len(parts):
                roots.add('.'.join(parts[: idx + 2]))
                continue
        roots.add(base)
    return roots


def _prune_stale_owned_blocks(
    lines: list[str],
    template_blocks: list[SentinelBlock],
    retired_sentinels: frozenset[str] = frozenset(),
) -> list[str]:
    """Drop Daecore-owned sentinel blocks no longer shipped by the template.

    Older template versions registered per-tool tables (e.g.
    ``[mcp_servers.daecore.tools.recall_lessons]``) that later editions dropped.
    Upsert-by-sentinel only touches sentinels it still ships, so those retired
    blocks accumulate as a palimpsest across updates — the drift that made the
    on-disk owned-hash diverge from the recorded marker in the first place.

    Only SENTINEL-MARKED blocks whose version-stripped sentinel lies within a
    template-owned namespace but is not itself shipped, or names a retired
    block, are removed. Blocks the template still ships, foreign sentinels,
    and unmarked user tables are all left untouched.
    """
    template_sentinels = {block.sentinel for block in template_blocks}
    namespaces = _owned_namespaces(template_blocks)
    if not namespaces:
        return lines
    stale = [
        block for block in _scan_sentinel_blocks(''.join(lines))
        if block.sentinel not in template_sentinels and (
            _in_owned_namespace(block.sentinel, namespaces)
            or _sentinel_base(block.sentinel) in retired_sentinels
        )
    ]
    if not stale:
        return lines
    pruned = list(lines)
    for block in sorted(stale, key=lambda b: b.start_line, reverse=True):
        end = block.end_line
        # Eat one trailing blank line so pruning does not leave double blanks.
        if end < len(pruned) and pruned[end].strip() == '':
            end += 1
        del pruned[block.start_line:end]
    return pruned


def _sentinel_base(sentinel: str) -> str:
    return sentinel.rsplit('@', 1)[0]


def _retired_table_at(line: str, retired_tables: frozenset[tuple[str, ...]]) -> bool:
    match = TABLE_HEADER_RE.match(line.rstrip('\n'))
    return bool(match) and match.group('array') is None and _toml_header_path(line) in retired_tables


def _retired_present(
    text: str,
    blocks: list[SentinelBlock],
    retired_sentinels: frozenset[str],
    retired_tables: frozenset[tuple[str, ...]],
) -> bool:
    return (any(_sentinel_base(block.sentinel) in retired_sentinels for block in blocks)
            or any(_retired_table_at(line, retired_tables) for line in text.splitlines()))


def _strip_retired_tables(lines: list[str], retired_tables: frozenset[tuple[str, ...]]) -> list[str]:
    """Drop each retired unmarked table: its header and body, up to the next
    table header or ownership comment. Blank and comment lines that end the
    body stay, since they preface whatever follows."""
    if not retired_tables:
        return lines
    kept = list(lines)
    index = 0
    while index < len(kept):
        if not _retired_table_at(kept[index], retired_tables):
            index += 1
            continue
        end = index + 1
        while end < len(kept) and not (
            TABLE_HEADER_RE.match(kept[end].rstrip('\n')) or SENTINEL_RE.match(kept[end].rstrip('\n'))
        ):
            end += 1
        while end > index + 1 and (not kept[end - 1].strip() or kept[end - 1].lstrip().startswith('#')):
            end -= 1
        if end < len(kept) and not kept[end].strip():
            end += 1  # One separator blank goes with the table.
        del kept[index:end]
    return kept


def _find_template_marker_line(lines: list[str]) -> int | None:
    for idx, raw in enumerate(lines):
        if TEMPLATE_MARKER_RE.match(raw.rstrip('\n')):
            return idx
    return None
