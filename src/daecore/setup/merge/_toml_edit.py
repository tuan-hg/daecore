"""TOML block edits and ownership-preserving removal rules."""
from __future__ import annotations

import tomllib
from collections.abc import Iterable

from daecore.sentinel.hashing import compute_content_hash

from . import _toml_structure as structure
from .types import SetupError


def removal_reassigns(
    lines: list[str], values: frozenset[int], end: int, array_path: tuple[str, ...] | None = None,
) -> bool:
    """Whether deleting a span that ends at ``end`` would hand what follows it to another table.

    To TOML every comment, an ownership comment included, is only a comment, so the first
    statement after the span must be a header or the end of the file. A removed array element's
    descendants, up to the array's next element, would join the element before it.
    """
    statements = (
        line_no for line_no in range(end, len(lines))
        if line_no in values or (lines[line_no].strip() and not lines[line_no].lstrip().startswith('#'))
    )
    for position, line_no in enumerate(statements):
        header = None if line_no in values else structure.parse_header(lines[line_no])
        if header is None:
            if position == 0:
                return True
            continue
        if array_path is None:
            return False
        path, is_array = header
        if is_array and path == array_path:
            return False
        if path[:len(array_path)] == array_path:
            return True
    return False


def refuse_reassigning_removal(lines: list[str], spans: list[tuple[int, int, tuple[str, ...] | None]]) -> None:
    values = structure.value_lines(lines)
    if any(removal_reassigns(lines, values, end, array_path) for _start, end, array_path in spans):
        raise SetupError(
            'Removing Daecore content here would move settings it does not own into another '
            'TOML table; nothing was changed.',
        )


def block_span(block: structure.SentinelBlock) -> tuple[int, int, tuple[str, ...] | None]:
    headers = structure.headers(block.text)
    array_path = headers[0][1] if headers and headers[0][2] else None
    return block.start_line, block.end_line, array_path


def template_blocks(template: str) -> list[structure.SentinelBlock]:
    """The owned blocks a template ships; every table in it must be owned.

    A table outside every block would be neither written nor recognized, so a
    template that has one is refused rather than silently partly installed.
    """
    blocks = structure.scan_sentinel_blocks(template)
    if not blocks:
        raise SetupError(
            'TOML template carries no `# _daecore_owned: <sentinel>` blocks; '
            'cannot derive ownership boundaries.'
        )
    owned = [range(block.start_line, block.end_line) for block in blocks]
    stray = [path for index, path, _array in structure.headers(template) if not any(index in block for block in owned)]
    if stray:
        raise SetupError(
            'TOML template table(s) '
            f'{", ".join(".".join(path) for path in stray)} have no ownership comment; '
            'give each table its own `# _daecore_owned:` line.'
        )
    return blocks


def owned_hash(blocks: Iterable[structure.SentinelBlock]) -> str:
    """The installed-content hash of owned blocks, in sentinel order.

    A host may reorder its tables, and a later template may add, rename or
    drop blocks; neither changes this hash of an untouched install.
    """
    return compute_content_hash(''.join(block.text for block in sorted(blocks, key=lambda block: block.sentinel)))


def splice_blocks(
    existing: str,
    template_blocks: list[structure.SentinelBlock],
    marker_line: str,
    *,
    replace_present: bool = True,
    production_tools: frozenset[str] | None = None,
) -> tuple[str, str]:
    """Splice template blocks into `existing` by sentinel; return (new_text, owned_hash).

    Daecore content the template does not ship is pruned first, so
    `owned_hash` — the INSTALLED_HASH the marker line records — covers
    exactly the template's blocks as the new text holds them.

    ``replace_present=False`` is the MINIMAL-HEAL mode: present owned blocks are
    left exactly as they are on disk (preserving any user edits) and only the
    MISSING template blocks are appended. The default full splice re-stamps
    present blocks to template content; the heal path uses the minimal mode so
    restoring a missing transport block never silently reverts a user's edit to
    a surviving sibling (e.g. a hand-set value in the `.env` block).
    """
    lines = structure.physical_lines(existing)
    template_by_sentinel = {b.sentinel: b for b in template_blocks}

    # Strip the previous template marker line and any trailing blank line
    # so the new marker can be re-anchored cleanly.
    marker_idx = structure.find_template_marker_line(lines)
    if marker_idx is not None:
        end = marker_idx + 1
        # Eat trailing blank line so the spacing stays one separator deep.
        if end < len(lines) and lines[end].strip() == '':
            end += 1
        del lines[marker_idx:end]

    lines = replace_legacy_table_collisions(lines, template_blocks)
    lines, _removed = prune_stale(lines, template_blocks, production_tools)

    # Re-scan blocks after marker deletion (indices shift).
    existing_after_marker = structure.scan_sentinel_blocks(''.join(lines))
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
            new_text_lines[start:end] = structure.physical_lines(block.text)

    # Determine which sentinels are still missing — they need to be appended.
    spliced = ''.join(new_text_lines)
    spliced_index = {b.sentinel: b for b in structure.scan_sentinel_blocks(spliced)}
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
    final_index = {b.sentinel: b for b in structure.scan_sentinel_blocks(final)}
    return final, owned_hash(final_index.values())


def replace_legacy_table_collisions(
    lines: list[str],
    template_blocks: list[structure.SentinelBlock],
) -> list[str]:
    """Migrate pre-sentinel Daecore TOML tables in place.

    Old setup builds and hand-written examples created
    `[mcp_servers.daecore]` without an ownership comment. Appending the
    modern sentinel block would produce duplicate TOML tables, so exact
    table-name collisions are replaced before the normal sentinel splice
    runs. Planning does that silently only for content equal to the template;
    any other collision needs an approved refresh (``unproven_collisions``).
    Unrelated user tables remain untouched.
    """
    replacements = unmarked_collisions(lines, template_blocks)
    if not replacements:
        return lines

    updated = list(lines)
    for _path, start, end, block in sorted(replacements, key=lambda item: item[1], reverse=True):
        updated[start:end] = structure.physical_lines(block.text)
    return updated


def unmarked_collisions(
    lines: list[str],
    template_blocks: list[structure.SentinelBlock],
) -> list[tuple[tuple[str, ...], int, int, structure.SentinelBlock]]:
    """Each unowned MCP server table the template also ships: its path, span and template block."""
    template_by_path: dict[tuple[str, ...], structure.SentinelBlock] = {}
    for block in template_blocks:
        headers = structure.headers(block.text)
        if headers and headers[0][1][0] == 'mcp_servers':
            template_by_path[headers[0][1]] = block
    if not template_by_path:
        return []

    values = structure.value_lines(lines)
    owned_ranges = [
        range(block.start_line, block.end_line)
        for block in structure.scan_sentinel_blocks(''.join(lines))
    ]
    collisions = []
    for idx, raw in enumerate(lines):
        header = None if idx in values else structure.parse_header(raw)
        if header is None or header[1] or header[0] not in template_by_path:
            continue
        if any(idx in owned_range for owned_range in owned_ranges):
            continue
        collisions.append((header[0], *structure.table_span(lines, idx, values), template_by_path[header[0]]))
    return collisions


def unproven_collisions(lines: list[str], template_blocks: list[structure.SentinelBlock]) -> list[str]:
    """Unowned tables that a migration would replace but that differ from the template.

    Only content equal to the template is provably Daecore's. A tool-approval table
    the host writes under the server stays the documented exception.
    """
    unproven = []
    for path, start, end, block in unmarked_collisions(lines, template_blocks):
        if len(path) == 4 and path[2] == 'tools':
            continue
        if tomllib.loads(''.join(lines[start:end])) != tomllib.loads(block.text):
            unproven.append('[' + '.'.join(path) + ']')
    return unproven


def drop_spans(lines: list[str], spans: list[tuple[int, int]]) -> list[str]:
    """`lines` without the given non-overlapping spans; each takes one
    separating blank line with it so removal never leaves double blanks."""
    kept = list(lines)
    for start, end in sorted(spans, reverse=True):
        if end < len(kept) and kept[end].strip() == '':
            end += 1
        del kept[start:end]
    return kept


def owned_mcp_server_names(blocks: list[structure.SentinelBlock]) -> set[str]:
    """Server names defined by ``[mcp_servers.<NAME>...]`` tables in `blocks`.

    Derived from the template so the transport check stays data-driven rather
    than hard-coding a server name. Codex is the only TOML host today, so in
    practice this returns ``{'daecore'}`` — but nothing here assumes that.
    """
    return {
        path[1]
        for block in blocks
        for _index, path, _array in structure.headers(block.text)
        if len(path) >= 2 and path[0] == 'mcp_servers'
    }


def sentinel_server(sentinel: str) -> str | None:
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


def servers_from_sentinels(sentinels) -> set[str]:
    """The set of mcp server names the requested sentinels target."""
    return {s for s in (sentinel_server(x) for x in sentinels) if s}


def base_table_present(text: str, server: str) -> bool:
    """True when the exact base table ``[mcp_servers.<server>]`` is in `text`.

    Distinguishes a base block that is PRESENT-but-transport-less (a ``command``
    that rendered to ``''`` — must be REPLACED to heal) from one that is entirely
    MISSING (only orphaned ``.env`` / ``.tools`` sub-tables remain — healed by
    APPENDING the missing block)."""
    return any(
        path == ('mcp_servers', server) and not is_array
        for _index, path, is_array in structure.headers(text)
    )


def strip_mcp_server_tables(text: str, server_names: set[str]) -> tuple[str, list[str]]:
    """Structurally delete every ``[mcp_servers.<s>]`` / ``[mcp_servers.<s>.*]``
    table for each ``s`` in `server_names` — the host-safety net for
    :meth:`TomlBlockEngine.remove` and for pruning a server only an earlier
    template named.

    A table a host or user added under such a server would otherwise dangle
    transport-less once its owned blocks are gone. Headers are matched by
    their parsed key path, so ``mcp_servers."daecore"`` and spaced dots match
    too, and ``mcp_servers.daecore_other`` never does. Return the tables being
    removed alongside the text that remains so the review covers those too."""
    if not server_names:
        return text, []
    lines = structure.physical_lines(text)
    values = structure.value_lines(lines)
    spans = [
        structure.table_span(lines, index, values)
        for index, path, _array in structure.headers(text)
        if len(path) >= 2 and path[0] == 'mcp_servers' and path[1] in server_names
    ]
    return ''.join(drop_spans(lines, spans)), [''.join(lines[start:end]) for start, end in spans]


def finalize_removal(text: str) -> str:
    """Drop the orphaned template marker (once no owned blocks remain) and
    collapse trailing blank-line drift left by excised owned blocks."""
    if not structure.scan_sentinel_blocks(text):
        lines = structure.physical_lines(text)
        marker_idx = structure.find_template_marker_line(lines)
        if marker_idx is not None:
            end = marker_idx + 1
            if end < len(lines) and lines[end].strip() == '':
                end += 1
            del lines[marker_idx:end]
        text = ''.join(lines)
    while text.endswith('\n\n\n'):
        text = text[:-1]
    return text


def mcp_servers_without_transport(text: str, names: set[str]) -> list[str]:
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


def prune_stale(
    lines: list[str],
    template_blocks: list[structure.SentinelBlock],
    production_tools: frozenset[str] | None,
) -> tuple[list[str], list[str]]:
    """Drop the Daecore content the current template does not ship.

    That is every SENTINEL-MARKED block whose sentinel the template lacks —
    an earlier template's per-tool table or hook, whatever its namespace —
    and, when ``production_tools`` is given, every unmarked table under an
    owned MCP server's ``tools`` naming a tool Daecore does not serve: Codex
    writes such a table when a user approves a tool for good, and for a tool
    that no longer exists it approves nothing. A server only an earlier
    template named, left without a transport once its blocks go, loses the
    tables a host wrote under it. Shipped blocks, approvals for served tools
    and all other user tables and comments are left untouched. Return the
    unmarked tables removed as well, so approval covers them too.
    """
    blocks = structure.scan_sentinel_blocks(''.join(lines))
    shipped = {block.sentinel for block in template_blocks}
    stale = [block for block in blocks if block.sentinel not in shipped]
    spans = [block_span(block) for block in stale]
    servers = owned_mcp_server_names(template_blocks)
    if production_tools is not None:
        values = structure.value_lines(lines)
        owned = [range(block.start_line, block.end_line) for block in blocks]
        for index, path, is_array in structure.headers(''.join(lines)):
            if (not is_array and not any(index in block_range for block_range in owned)
                    and len(path) >= 4 and path[0] == 'mcp_servers' and path[1] in servers
                    and path[2] == 'tools' and path[3] not in production_tools):
                spans.append((*structure.table_span(lines, index, values), None))
    if not spans:
        return lines, []
    refuse_reassigning_removal(lines, spans)
    removed = [''.join(lines[start:end]) for start, end, _path in spans[len(stale):]]
    pruned = ''.join(drop_spans(lines, [(start, end) for start, end, _array_path in spans]))
    retired = servers_from_sentinels(block.sentinel for block in stale) - servers
    broken = mcp_servers_without_transport(pruned, retired)
    if broken:
        pruned, dependent = strip_mcp_server_tables(pruned, set(broken))
        removed.extend(dependent)
    return structure.physical_lines(pruned), removed
