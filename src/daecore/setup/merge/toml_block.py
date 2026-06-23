"""TOML sentinel-anchored block upsert engine.

Ownership marker `# _daecore_owned: <sentinel>` precedes each owned
table. Upsert keys on the sentinel rather than the table path so
renames don't duplicate entries. tomlkit validates input + output;
splice is line-based because preceding-trivia association is lossy
through tomlkit's writer.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash
from daecore.sentinel.hashing import normalise_newlines
from daecore.sentinel.marker import parse_marker

from .types import DetectionResult, MergeAction, MergePlan, SetupError

SENTINEL_RE = re.compile(r'^\s*#\s*_daecore_owned:\s*(?P<sentinel>[A-Za-z0-9_.@-]+)\s*$')
TEMPLATE_MARKER_RE = re.compile(
    r'^\s*#\s*daecore-setup-template:\s*(?P<body>.+?)\s*$'
)
TABLE_HEADER_RE = re.compile(r'^\s*\[(?!\[)(?P<table>[^\]]+)\]\s*(?:#.*)?$')


@dataclass(frozen=True)
class SentinelBlock:
    """One owned block: sentinel comment + its table + body, plus boundary indices."""

    sentinel: str
    start_line: int  # inclusive — the `_daecore_owned:` line
    end_line: int    # exclusive — first line NOT in the block
    text: str        # the full block as a single string, ending in `\n`


def _try_import_tomlkit():
    """Defer the import so the engine module can load even without the dep installed.

    `daecore setup` declares `tomlkit` in its install requirements, so
    deferring just keeps the failure mode tidy when adopters
    accidentally use the engine in isolation.
    """
    try:
        import tomlkit  # noqa: WPS433 — runtime import is the contract here
    except ImportError as exc:  # pragma: no cover — depends on install
        raise SetupError(
            'tomlkit is required for the Codex / TOML host adapter. '
            'Reinstall daecore with `pip install daecore[setup]` or '
            '`pip install tomlkit` directly.',
        ) from exc
    return tomlkit


class TomlBlockEngine:
    """TOML engine — sentinel-comment-anchored block upsert; preserves user tables."""

    name = 'toml-block'

    def detect(self, path: Path) -> DetectionResult:
        if not path.exists():
            return DetectionResult(present=False)
        text = normalise_newlines(path.read_text(encoding='utf-8'))
        try:
            _try_import_tomlkit().parse(text)
        except Exception as exc:  # tomlkit raises various subclasses
            raise SetupError(
                f'Failed to parse TOML at {path}: {exc}',
            ) from exc

        blocks = _scan_sentinel_blocks(text)
        marker = _scan_template_marker(text)
        if not blocks:
            return DetectionResult(present=True)
        owned_text = ''.join(block.text for block in blocks)
        return DetectionResult(
            present=True,
            installed_version=marker.version if marker else None,
            installed_hash=compute_content_hash(owned_text),
            template_hash_recorded=marker.template_hash if marker else None,
        )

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

        if existing is None:
            payload = marker_line + '\n\n' + rendered_owned
            self._validate_toml(payload)
            return MergePlan(
                action=MergeAction.CREATE,
                target_path=Path('<unbound>'),
                payload=payload,
                diff_preview=_unified_diff('', payload),
                rationale='File absent; writing fresh Daecore TOML blocks.',
            )

        existing_text = normalise_newlines(existing).rstrip('\n') + '\n'
        existing_blocks = {b.sentinel: b for b in _scan_sentinel_blocks(existing_text)}
        existing_marker = _scan_template_marker(existing_text)

        new_text, spliced_block_text = _splice_blocks(
            existing_text, template_blocks, marker_line
        )
        new_owned_hash = compute_content_hash(spliced_block_text)

        self._validate_toml(new_text)

        if (
            existing_marker is not None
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

        # CUSTOMIZED detection: recorded INSTALLED_HASH does not match
        # the current concatenated owned-block hash → user edited.
        if existing_marker is not None and existing_marker.installed_hash is not None:
            current_owned_hash = compute_content_hash(
                ''.join(existing_blocks[b.sentinel].text for b in template_blocks
                        if b.sentinel in existing_blocks)
            ) if existing_blocks else ''
            if (
                current_owned_hash
                and current_owned_hash != existing_marker.installed_hash
            ):
                return MergePlan(
                    action=MergeAction.CUSTOMIZED,
                    target_path=Path('<unbound>'),
                    payload=new_text,
                    diff_preview=_unified_diff(existing_text, new_text),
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
            diff_preview=_unified_diff(existing_text, new_text),
            rationale=rationale,
            metadata={'installed_hash': new_owned_hash},
        )

    def apply(self, path: Path, plan: MergePlan) -> None:
        if plan.action == MergeAction.NOOP or plan.payload is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.daecore-tmp')
        tmp.write_text(plan.payload, encoding='utf-8', newline='\n')
        tmp.replace(path)

    def remove(self, existing: str, sentinels: list[str]) -> tuple[str, bool]:
        """Strip every Daecore-owned block whose sentinel is in `sentinels`.

        Returns `(new_text, was_removed)`. Idempotent — if none of the
        requested sentinels are present, returns `(existing, False)`
        without modifying the text. Also strips the template-marker line
        when no Daecore-owned blocks remain (the marker is meaningless
        without at least one owned block).
        """
        existing_text = normalise_newlines(existing).rstrip('\n') + '\n'
        existing_blocks = _scan_sentinel_blocks(existing_text)
        target_sentinels = {s for s in sentinels}
        to_remove = [b for b in existing_blocks if b.sentinel in target_sentinels]
        if not to_remove:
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
        # If no Daecore-owned blocks remain at all, drop the template-marker
        # line too — it has nothing left to describe.
        if not _scan_sentinel_blocks(result):
            result_lines = result.splitlines(keepends=True)
            marker_idx = _find_template_marker_line(result_lines)
            if marker_idx is not None:
                end = marker_idx + 1
                if end < len(result_lines) and result_lines[end].strip() == '':
                    end += 1
                del result_lines[marker_idx:end]
            result = ''.join(result_lines)

        # Collapse trailing whitespace drift across repeated removals.
        while result.endswith('\n\n\n'):
            result = result[:-1]
        return result, True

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
            _try_import_tomlkit().parse(text)
        except Exception as exc:
            raise SetupError(
                f'Generated TOML failed validation: {exc}',
            ) from exc


def _scan_sentinel_blocks(text: str) -> list[SentinelBlock]:
    """Return every `# _daecore_owned: ...` block in shipped order.

    Boundary rule: a block starts at its `_daecore_owned:` line and ends
    at the first blank line that follows, OR at the next `_daecore_owned:`
    line (back-to-back blocks with no separator), OR at the next table
    header after this block's own table header, OR at EOF. This matches
    the template shape — one sentinel comment per table — while also
    tolerating configs where a following user table lacks a blank separator.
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
        seen_table_header = False
        while j < len(lines):
            stripped = lines[j].strip()
            if not stripped:
                break  # blank line ends the block
            if SENTINEL_RE.match(lines[j].rstrip('\n')):
                break  # next sentinel
            if TABLE_HEADER_RE.match(lines[j].rstrip('\n')):
                if seen_table_header:
                    break  # next non-sentinel table
                seen_table_header = True
            j += 1
        block_text = ''.join(lines[start:j])
        if not block_text.endswith('\n'):
            block_text += '\n'
        blocks.append(
            SentinelBlock(
                sentinel=sentinel,
                start_line=start,
                end_line=j,
                text=block_text,
            )
        )
        i = j
    return blocks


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
) -> tuple[str, str]:
    """Splice template blocks into `existing` by sentinel; return (new_text, owned_text).

    `owned_text` is the concatenated final-state of every Daecore-owned
    block (in shipped order, not on-disk order) — used to compute the
    INSTALLED_HASH that the marker line records.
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
        if table is not None:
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


def _find_template_marker_line(lines: list[str]) -> int | None:
    for idx, raw in enumerate(lines):
        if TEMPLATE_MARKER_RE.match(raw.rstrip('\n')):
            return idx
    return None


def _unified_diff(before: str, after: str) -> str:
    diff = difflib.unified_diff(
        before.splitlines(keepends=False),
        after.splitlines(keepends=False),
        fromfile='before',
        tofile='after',
        n=3,
        lineterm='',
    )
    return '\n'.join(diff)
