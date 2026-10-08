"""TOML sentinel-anchored block upsert engine.

Ownership marker `# _daecore_owned: <sentinel>` precedes each owned
table. Upsert keys on the sentinel rather than the table path so
renames don't duplicate entries. The standard TOML parser validates output;
line-based splicing preserves comments and ownership boundaries verbatim.

Every owned block in a file belongs to the one artifact row that manages the
file, so a block the current template does not ship is stale and is pruned.
Only a well-formed `<key>@<version>` marker opens a block; any other line
naming `_daecore_owned:` is a comment that still ends the block above it, so
neither it nor the table it introduces is ever taken for Daecore's.
Text is split into lines only at line feeds, a table header is recognized by
parsing it, and a line that continues a value (a multi-line string, or an
array or inline table spanning lines) is never read as a table header,
ownership comment or template marker, whatever its text.
"""
from __future__ import annotations

import re
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.sentinel.marker import parse_marker
from daecore.sentinel.ownership import parse_ownership_line

from ._publish import publish_text, render_diff
from .types import (
    MergeAction,
    MergePlan,
    SetupError,
    require_setup_write_authority,
)

# Any line naming ownership bounds a block; only a parsed one opens a block.
_OWNERSHIP_COMMENT_RE = re.compile(r'^\s*#\s*_daecore_owned:')
TEMPLATE_MARKER_RE = re.compile(
    r'^\s*#\s*daecore-setup-template:\s*(?P<body>.+?)\s*$'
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

    ``production_tools`` names the tools Daecore's MCP server serves. A table
    a host or user wrote under that server's ``tools`` for any other name
    configures nothing, so a plan prunes it with the stale owned blocks;
    ``None`` leaves such tables alone.
    """

    name = 'toml-block'

    def __init__(self, *, production_tools: Iterable[str] | None = None) -> None:
        self._production_tools = None if production_tools is None else frozenset(production_tools)

    def plan(
        self,
        existing: str | None,
        template: str,
        version: str,
        *,
        template_hash: str,
    ) -> MergePlan:
        template = normalise_newlines(template).rstrip('\n') + '\n'
        template_blocks = _template_blocks(template)
        installed_hash = _owned_hash(template_blocks)
        marker_line = self._render_marker_line(version, template_hash, installed_hash)
        owned_servers = _owned_mcp_server_names(template_blocks)

        if existing is None:
            payload = marker_line + '\n\n' + ''.join(block.text for block in template_blocks)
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
        existing_blocks = {b.sentinel: b for b in _scan_sentinel_blocks(existing_text)}
        existing_marker = _scan_template_marker(existing_text)

        new_text, new_owned_hash = _splice_blocks(
            existing_text, template_blocks, marker_line, production_tools=self._production_tools,
        )

        self._validate_toml(new_text)
        # Host-safety guard: never emit a payload that would leave a Daecore MCP
        # server transport-less (that state bricks the host's config parse) —
        # including a server only an earlier template's blocks named.
        self._assert_host_safe(new_text, owned_servers | _servers_from_sentinels(existing_blocks))

        # Only content equal to the template is provably Daecore's, whether or
        # not the host can load the file, so no heal replaces anything else.
        unproven = _unproven_collisions(_lines(existing_text), template_blocks)
        if unproven:
            return MergePlan(
                action=MergeAction.CUSTOMIZED,
                target_path=Path('<unbound>'),
                payload=new_text,
                diff_preview=render_diff(existing_text, new_text),
                rationale=(
                    f'Unmarked {", ".join(unproven)} differs from the Daecore template, so it is not '
                    'provably Daecore\'s. Run `daecore setup --refresh-templates` to replace it (prompts first).'
                ),
            )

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
                heal_text, heal_owned_hash = new_text, new_owned_hash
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
                heal_text, heal_owned_hash = _splice_blocks(
                    existing_text, template_blocks, marker_line, replace_present=False,
                    production_tools=self._production_tools,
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
                metadata={'installed_hash': heal_owned_hash},
            )

        lines = _lines(existing_text)
        stale = _prune_stale(lines, template_blocks, self._production_tools) != lines
        on_disk_hash = _owned_hash(existing_blocks.values())
        if (
            not stale
            and existing_marker is not None
            and existing_marker.matches_template(template_hash)
            and existing_marker.installed_hash == new_owned_hash == on_disk_hash
        ):
            return MergePlan(
                action=MergeAction.NOOP,
                target_path=Path('<unbound>'),
                payload=None,
                rationale='Codex TOML already matches the current Daecore template.',
            )

        # CUSTOMIZED detection: the recorded INSTALLED_HASH covers every owned
        # block the install wrote, in sentinel order, so it still matches after
        # the host reorders tables or a later template adds, renames or drops
        # blocks. Only an edit inside an owned block changes it.
        if (
            existing_marker is not None
            and existing_marker.installed_hash is not None
            and existing_blocks
            and existing_marker.installed_hash != on_disk_hash
        ):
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
            rationale = (
                'Removing Daecore content the current template does not ship; refreshing TOML blocks.'
                if stale else 'Older Daecore template recorded; refreshing TOML blocks.'
            )

        return MergePlan(
            action=action,
            target_path=Path('<unbound>'),
            payload=new_text,
            diff_preview=render_diff(existing_text, new_text),
            rationale=rationale,
            metadata={'installed_hash': new_owned_hash},
        )

    def apply(self, path: Path, plan: MergePlan, *, preimage: str | None) -> None:
        if not plan.is_writable or plan.payload is None:
            return
        require_setup_write_authority()
        publish_text(path, plan.payload, preimage=preimage)

    def remove(self, existing: str, sentinels: list[str]) -> tuple[str, bool]:
        """Strip every Daecore-owned block, host-safely.

        Returns `(new_text, was_removed)`. Idempotent — returns
        `(existing, False)` when there is nothing owned to strip.

        Every owned block in the file belongs to the artifact being removed,
        including any an earlier template shipped, so all of them go.

        HOST-SAFETY: the base `[mcp_servers.<server>]` block carries the
        transport (`command`). A table a host or user added under that server
        — a Codex tool approval, a hand-added sub-table — would be left
        transport-less, and Codex rejects the WHOLE config with "invalid
        transport", the exact brick an uninstall must never produce. So every
        table goes from each server that `sentinels` or a removed block names
        and that would otherwise be left present but transport-less; a healthy
        server keeps its tables. When that still leaves a server without a
        transport, removal refuses rather than write it. The template-marker
        line is dropped once no owned blocks remain.
        """
        existing_text = normalise_newlines(existing).rstrip('\n') + '\n'
        blocks = _scan_sentinel_blocks(existing_text)
        servers = _servers_from_sentinels([*sentinels, *(block.sentinel for block in blocks)])

        lines = _lines(existing_text)
        _refuse_reassigning_removal(lines, [_block_span(block) for block in blocks])
        result = existing_text
        if blocks:
            result = ''.join(_drop_spans(lines, [(b.start_line, b.end_line) for b in blocks]))
        broken = _mcp_servers_without_transport(result, servers)
        if broken:
            result = _strip_mcp_server_tables(result, set(broken))
            stranded = _mcp_servers_without_transport(result, servers)
            if stranded:
                raise SetupError(
                    f'Removing Daecore would leave MCP server(s) {", ".join(stranded)} without a '
                    'transport, defined outside their own table headers; nothing was changed.',
                )
        if not blocks and not broken:
            return existing, False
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


def _lines(text: str) -> list[str]:
    """The physical lines of LF-normalised text, each keeping its LF.

    ``str.splitlines`` also breaks at characters TOML allows inside a string
    (U+0085, U+2028, U+2029), which would expose string content as lines.
    """
    lines = [line + '\n' for line in text.split('\n')]
    if lines[-1] == '\n':
        lines.pop()
    else:
        lines[-1] = lines[-1][:-1]
    return lines


def _value_lines(lines: list[str]) -> frozenset[int]:
    """Indices of lines that continue a value rather than start a statement.

    Such a line begins inside a multi-line string or inside an array or
    inline table opened on an earlier line, so it is never a table header,
    ownership comment or template marker, whatever its text. Strings and
    comments are skipped while counting brackets.
    """
    continued: set[int] = set()
    depth = 0
    string: str | None = None
    for index, line in enumerate(lines):
        if string is not None or depth:
            continued.add(index)
        position, size = 0, len(line)
        while position < size:
            if string is not None:
                if string == '"""' and line[position] == '\\':
                    position += 2  # An escape, including an escaped quote.
                elif line.startswith(string, position):
                    # Up to two quotes before the closing delimiter belong to
                    # the string, so the whole run of quotes ends it.
                    while position < size and line[position] == string[0]:
                        position += 1
                    string = None
                else:
                    position += 1
                continue
            char = line[position]
            if char == '#':
                break
            if line.startswith(('"""', "'''"), position):
                string = line[position:position + 3]
                position += 3
            elif char == '"':
                position += 1
                while position < size and line[position] not in '"\n':
                    position += 2 if line[position] == '\\' else 1
                position += 1
            elif char == "'":
                end = line.find("'", position + 1)
                position = size if end < 0 else end + 1
            else:
                if char in '[{':
                    depth += 1
                elif char in ']}' and depth:
                    depth -= 1
                position += 1
    return frozenset(continued)


def _header(line: str) -> tuple[tuple[str, ...], bool] | None:
    """The key path a table header line opens, and whether it opens an array
    table; None for any other line. Parsing the line, rather than matching
    brackets, reads quoted keys, spacing and dots the way the host does."""
    stripped = line.strip()
    if not stripped.startswith('['):
        return None
    path = _toml_header_path(stripped)
    return None if path is None else (path, stripped.startswith('[['))


def _headers(text: str) -> list[tuple[int, tuple[str, ...], bool]]:
    """Every table header in `text` as (line index, key path, is array)."""
    lines = _lines(text)
    values = _value_lines(lines)
    found = []
    for index, line in enumerate(lines):
        header = None if index in values else _header(line)
        if header is not None:
            found.append((index, *header))
    return found


def _sentinel(line: str) -> str | None:
    """The `<key>@<version>` a well-formed ownership comment names, else None."""
    ownership = parse_ownership_line(line.rstrip('\n'), comment_prefix='#')
    return None if ownership is None else f'{ownership[0]}@{ownership[1]}'


def _scan_sentinel_blocks(text: str) -> list[SentinelBlock]:
    """Return every `# _daecore_owned: ...` block in file order.

    An ordinary block is its ownership comment, its one table and that
    table's keys: as in TOML, the table runs past blank lines to the next
    table header or ownership comment. A table a host or user adds right
    after it, child or not, stays theirs, and no key of the owned table is
    left behind to join the table before it on removal. An owned array
    element also owns its child tables until the next sentinel or
    sibling/non-child table. Trailing blank/comment lines stay outside
    ownership so a following user group keeps its preface, except that an
    ordinary table keeps the comments attached to its last line. A line that
    continues a value belongs to the block it is in.
    """
    lines = _lines(text)
    values = _value_lines(lines)
    blocks: list[SentinelBlock] = []
    i = 0
    while i < len(lines):
        sentinel = None if i in values else _sentinel(lines[i])
        if sentinel is None:
            i += 1
            continue
        start = i
        j = i + 1
        owned_table = False
        owned_array_path: tuple[str, ...] | None = None
        while j < len(lines):
            if j in values:
                j += 1
                continue
            if not lines[j].strip() and not owned_table:
                break  # an ownership comment that no table follows owns nothing more
            if _OWNERSHIP_COMMENT_RE.match(lines[j]):
                break  # next ownership comment, well-formed or not
            header = _header(lines[j])
            if header is not None:
                path, is_array = header
                if owned_array_path is not None:
                    if not (len(path) > len(owned_array_path) and path[:len(owned_array_path)] == owned_array_path):
                        break  # next sibling or non-child table
                elif owned_table:
                    break  # an ordinary block holds one table
                else:
                    owned_table = True
                    if is_array:
                        owned_array_path = path
            j += 1
        end = j
        while owned_table and end > start + 1 and end - 1 not in values and (
            not lines[end - 1].strip() or lines[end - 1].lstrip().startswith('#')
        ):
            end -= 1
        if owned_array_path is None:
            # Comments on the lines right after an ordinary table's last statement
            # stay with it up to the first blank, as they always have, so an
            # unchanged block keeps the owned-content hash recorded at install.
            while end < j and lines[end].strip():
                end += 1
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


def _removal_reassigns(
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
        header = None if line_no in values else _header(lines[line_no])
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


def _refuse_reassigning_removal(lines: list[str], spans: list[tuple[int, int, tuple[str, ...] | None]]) -> None:
    values = _value_lines(lines)
    if any(_removal_reassigns(lines, values, end, array_path) for _start, end, array_path in spans):
        raise SetupError(
            'Removing Daecore content here would move settings it does not own into another '
            'TOML table; nothing was changed.',
        )


def _block_span(block: SentinelBlock) -> tuple[int, int, tuple[str, ...] | None]:
    headers = _headers(block.text)
    array_path = headers[0][1] if headers and headers[0][2] else None
    return block.start_line, block.end_line, array_path


def _template_blocks(template: str) -> list[SentinelBlock]:
    """The owned blocks a template ships; every table in it must be owned.

    A table outside every block would be neither written nor recognized, so a
    template that has one is refused rather than silently partly installed.
    """
    blocks = _scan_sentinel_blocks(template)
    if not blocks:
        raise SetupError(
            'TOML template carries no `# _daecore_owned: <sentinel>` blocks; '
            'cannot derive ownership boundaries.'
        )
    owned = [range(block.start_line, block.end_line) for block in blocks]
    stray = [path for index, path, _array in _headers(template) if not any(index in block for block in owned)]
    if stray:
        raise SetupError(
            'TOML template table(s) '
            f'{", ".join(".".join(path) for path in stray)} have no ownership comment; '
            'give each table its own `# _daecore_owned:` line.'
        )
    return blocks


def _owned_hash(blocks: Iterable[SentinelBlock]) -> str:
    """The installed-content hash of owned blocks, in sentinel order.

    A host may reorder its tables, and a later template may add, rename or
    drop blocks; neither changes this hash of an untouched install.
    """
    return compute_content_hash(''.join(block.text for block in sorted(blocks, key=lambda block: block.sentinel)))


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
    lines = _lines(text)
    index = _find_template_marker_line(lines)
    if index is None:
        return None
    return parse_marker(TEMPLATE_MARKER_RE.match(lines[index].rstrip('\n')).group('body'))


def _splice_blocks(
    existing: str,
    template_blocks: list[SentinelBlock],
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
    lines = _lines(existing)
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
    lines = _prune_stale(lines, template_blocks, production_tools)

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
            new_text_lines[start:end] = _lines(block.text)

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
    final_index = {b.sentinel: b for b in _scan_sentinel_blocks(final)}
    return final, _owned_hash(final_index.values())


def _replace_legacy_table_collisions(
    lines: list[str],
    template_blocks: list[SentinelBlock],
) -> list[str]:
    """Migrate pre-sentinel Daecore TOML tables in place.

    Old setup builds and hand-written examples created
    `[mcp_servers.daecore]` without an ownership comment. Appending the
    modern sentinel block would produce duplicate TOML tables, so exact
    table-name collisions are replaced before the normal sentinel splice
    runs. Planning does that silently only for content equal to the template;
    any other collision needs an approved refresh (``_unproven_collisions``).
    Unrelated user tables remain untouched.
    """
    replacements = _unmarked_collisions(lines, template_blocks)
    if not replacements:
        return lines

    updated = list(lines)
    for _path, start, end, block in sorted(replacements, key=lambda item: item[1], reverse=True):
        updated[start:end] = _lines(block.text)
    return updated


def _unmarked_collisions(
    lines: list[str],
    template_blocks: list[SentinelBlock],
) -> list[tuple[tuple[str, ...], int, int, SentinelBlock]]:
    """Each unowned MCP server table the template also ships: its path, span and template block."""
    template_by_path: dict[tuple[str, ...], SentinelBlock] = {}
    for block in template_blocks:
        headers = _headers(block.text)
        if headers and headers[0][1][0] == 'mcp_servers':
            template_by_path[headers[0][1]] = block
    if not template_by_path:
        return []

    values = _value_lines(lines)
    owned_ranges = [
        range(block.start_line, block.end_line)
        for block in _scan_sentinel_blocks(''.join(lines))
    ]
    collisions = []
    for idx, raw in enumerate(lines):
        header = None if idx in values else _header(raw)
        if header is None or header[1] or header[0] not in template_by_path:
            continue
        if any(idx in owned_range for owned_range in owned_ranges):
            continue
        collisions.append((header[0], *_table_span(lines, idx, values), template_by_path[header[0]]))
    return collisions


def _unproven_collisions(lines: list[str], template_blocks: list[SentinelBlock]) -> list[str]:
    """Unowned tables that a migration would replace but that differ from the template.

    Only content equal to the template is provably Daecore's. A tool-approval table
    the host writes under the server stays the documented exception.
    """
    unproven = []
    for path, start, end, block in _unmarked_collisions(lines, template_blocks):
        if len(path) == 4 and path[2] == 'tools':
            continue
        if tomllib.loads(''.join(lines[start:end])) != tomllib.loads(block.text):
            unproven.append('[' + '.'.join(path) + ']')
    return unproven


def _table_span(lines: list[str], start: int, values: frozenset[int]) -> tuple[int, int]:
    """One table's header and body: up to the next table header or ownership
    comment, less the blank and comment lines that end it, since those preface
    whatever follows."""
    end = start + 1
    while end < len(lines) and (end in values or not (
        _header(lines[end]) is not None or _OWNERSHIP_COMMENT_RE.match(lines[end])
    )):
        end += 1
    while end > start + 1 and end - 1 not in values and (
        not lines[end - 1].strip() or lines[end - 1].lstrip().startswith('#')
    ):
        end -= 1
    return start, end


def _drop_spans(lines: list[str], spans: list[tuple[int, int]]) -> list[str]:
    """`lines` without the given non-overlapping spans; each takes one
    separating blank line with it so removal never leaves double blanks."""
    kept = list(lines)
    for start, end in sorted(spans, reverse=True):
        if end < len(kept) and kept[end].strip() == '':
            end += 1
        del kept[start:end]
    return kept


def _owned_mcp_server_names(blocks: list[SentinelBlock]) -> set[str]:
    """Server names defined by ``[mcp_servers.<NAME>...]`` tables in `blocks`.

    Derived from the template so the transport check stays data-driven rather
    than hard-coding a server name. Codex is the only TOML host today, so in
    practice this returns ``{'daecore'}`` — but nothing here assumes that.
    """
    return {
        path[1]
        for block in blocks
        for _index, path, _array in _headers(block.text)
        if len(path) >= 2 and path[0] == 'mcp_servers'
    }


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
    return any(
        path == ('mcp_servers', server) and not is_array
        for _index, path, is_array in _headers(text)
    )


def _strip_mcp_server_tables(text: str, server_names: set[str]) -> str:
    """Structurally delete every ``[mcp_servers.<s>]`` / ``[mcp_servers.<s>.*]``
    table for each ``s`` in `server_names` — the host-safety net for
    :meth:`TomlBlockEngine.remove` and for pruning a server only an earlier
    template named.

    A table a host or user added under such a server would otherwise dangle
    transport-less once its owned blocks are gone. Headers are matched by
    their parsed key path, so ``mcp_servers."daecore"`` and spaced dots match
    too, and ``mcp_servers.daecore_other`` never does."""
    if not server_names:
        return text
    lines = _lines(text)
    values = _value_lines(lines)
    spans = [
        _table_span(lines, index, values)
        for index, path, _array in _headers(text)
        if len(path) >= 2 and path[0] == 'mcp_servers' and path[1] in server_names
    ]
    return ''.join(_drop_spans(lines, spans))


def _finalize_removal(text: str) -> str:
    """Drop the orphaned template marker (once no owned blocks remain) and
    collapse trailing blank-line drift left by excised owned blocks."""
    if not _scan_sentinel_blocks(text):
        lines = _lines(text)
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


def _prune_stale(
    lines: list[str],
    template_blocks: list[SentinelBlock],
    production_tools: frozenset[str] | None,
) -> list[str]:
    """Drop the Daecore content the current template does not ship.

    That is every SENTINEL-MARKED block whose sentinel the template lacks —
    an earlier template's per-tool table or hook, whatever its namespace —
    and, when ``production_tools`` is given, every unmarked table under an
    owned MCP server's ``tools`` naming a tool Daecore does not serve: Codex
    writes such a table when a user approves a tool for good, and for a tool
    that no longer exists it approves nothing. A server only an earlier
    template named, left without a transport once its blocks go, loses the
    tables a host wrote under it. Shipped blocks, approvals for served tools
    and all other user tables and comments are left untouched.
    """
    blocks = _scan_sentinel_blocks(''.join(lines))
    shipped = {block.sentinel for block in template_blocks}
    stale = [block for block in blocks if block.sentinel not in shipped]
    spans = [_block_span(block) for block in stale]
    servers = _owned_mcp_server_names(template_blocks)
    if production_tools is not None:
        values = _value_lines(lines)
        owned = [range(block.start_line, block.end_line) for block in blocks]
        for index, path, is_array in _headers(''.join(lines)):
            if (not is_array and not any(index in block_range for block_range in owned)
                    and len(path) >= 4 and path[0] == 'mcp_servers' and path[1] in servers
                    and path[2] == 'tools' and path[3] not in production_tools):
                spans.append((*_table_span(lines, index, values), None))
    if not spans:
        return lines
    _refuse_reassigning_removal(lines, spans)
    pruned = ''.join(_drop_spans(lines, [(start, end) for start, end, _array_path in spans]))
    retired = _servers_from_sentinels(block.sentinel for block in stale) - servers
    broken = _mcp_servers_without_transport(pruned, retired)
    return _lines(_strip_mcp_server_tables(pruned, set(broken)) if broken else pruned)


def _find_template_marker_line(lines: list[str]) -> int | None:
    values = _value_lines(lines)
    for idx, raw in enumerate(lines):
        if idx not in values and TEMPLATE_MARKER_RE.match(raw.rstrip('\n')):
            return idx
    return None
