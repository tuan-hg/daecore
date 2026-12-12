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

import tomllib
from collections.abc import Iterable
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines

from . import _toml_edit as edit
from . import _toml_structure as structure
from ._publish import publish_text, render_diff
from .types import MergeAction, MergePlan, SetupError, require_setup_write_authority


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
        template_blocks = edit.template_blocks(template)
        installed_hash = edit.owned_hash(template_blocks)
        marker_line = self._render_marker_line(version, template_hash, installed_hash)
        owned_servers = edit.owned_mcp_server_names(template_blocks)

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
        self._validate_toml(existing_text, existing=True)
        existing_blocks = {b.sentinel: b for b in structure.scan_sentinel_blocks(existing_text)}
        existing_marker = structure.scan_template_marker(existing_text)

        new_text, new_owned_hash = edit.splice_blocks(
            existing_text, template_blocks, marker_line, production_tools=self._production_tools,
        )

        self._validate_toml(new_text)
        # Host-safety guard: never emit a payload that would leave a Daecore MCP
        # server transport-less (that state bricks the host's config parse) —
        # including a server only an earlier template's blocks named.
        self._assert_host_safe(new_text, owned_servers | edit.servers_from_sentinels(existing_blocks))

        # Only content equal to the template is provably Daecore's, whether or
        # not the host can load the file, so no heal replaces anything else.
        unproven = edit.unproven_collisions(structure.physical_lines(existing_text), template_blocks)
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

        healing = self._healing_plan(existing_text, template_blocks, marker_line,
                                     owned_servers, (new_text, new_owned_hash))
        if healing is not None:
            return healing

        lines = structure.physical_lines(existing_text)
        pruned, _removed = edit.prune_stale(lines, template_blocks, self._production_tools)
        stale = pruned != lines
        on_disk_hash = edit.owned_hash(existing_blocks.values())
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

        # Edit detection: the recorded INSTALLED_HASH covers every owned block
        # the install wrote, in sentinel order, so it still matches after the
        # host reorders tables or a later template adds, renames or drops
        # blocks. Only an edit inside an owned block changes it, and Daecore
        # maintains its owned blocks, so the current rendering replaces it.
        if (
            existing_marker is not None
            and existing_marker.installed_hash is not None
            and existing_blocks
            and existing_marker.installed_hash != on_disk_hash
        ):
            return MergePlan(
                action=MergeAction.STALE_REFRESH,
                target_path=Path('<unbound>'),
                payload=new_text,
                diff_preview=render_diff(existing_text, new_text),
                rationale="Daecore-owned TOML blocks were edited since install; restoring Daecore's content.",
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

    def entry_digest(self, existing: str | None, template: str) -> str | None:
        """A digest of Daecore's entry in ``existing`` as it stands, ``None`` when it holds none: what a
        review approves in a file other programs also write."""
        if existing is None:
            return None
        text = normalise_newlines(existing).rstrip('\n') + '\n'
        blocks = structure.scan_sentinel_blocks(text)
        lines = structure.physical_lines(text)
        index = structure.find_template_marker_line(lines)
        template_blocks = edit.template_blocks(template)
        _pruned, removed = edit.prune_stale(lines, template_blocks, self._production_tools)
        # A splice also replaces unmarked tables the template ships, including host-written approvals.
        removed.extend(''.join(lines[start:end]) for _path, start, end, _block
                       in edit.unmarked_collisions(lines, template_blocks))
        if not blocks and index is None and not removed:
            return None
        marker = '' if index is None else lines[index]
        return compute_content_hash(edit.owned_hash(blocks) + '\n' + marker + ''.join(removed))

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
        text, removed = self.plan_removal(existing, sentinels)
        return text, removed is not None

    def plan_removal(self, existing: str, sentinels: list[str]) -> tuple[str, str | None]:
        """Return the remaining text and everything removed, including dependent server tables."""
        existing_text = normalise_newlines(existing).rstrip('\n') + '\n'
        self._validate_toml(existing_text, existing=True)
        blocks = structure.scan_sentinel_blocks(existing_text)
        servers = edit.servers_from_sentinels([*sentinels, *(block.sentinel for block in blocks)])

        lines = structure.physical_lines(existing_text)
        edit.refuse_reassigning_removal(lines, [edit.block_span(block) for block in blocks])
        result = existing_text
        if blocks:
            result = ''.join(edit.drop_spans(lines, [(b.start_line, b.end_line) for b in blocks]))
        removed = [block.text for block in sorted(blocks, key=lambda block: block.sentinel)]
        broken = edit.mcp_servers_without_transport(result, servers)
        if broken:
            result, dependent = edit.strip_mcp_server_tables(result, set(broken))
            removed.extend(dependent)
            stranded = edit.mcp_servers_without_transport(result, servers)
            if stranded:
                raise SetupError(
                    f'Removing Daecore would leave MCP server(s) {", ".join(stranded)} without a '
                    'transport, defined outside their own table headers; nothing was changed.',
                )
        if not blocks and not broken:
            return existing, None
        marker = structure.find_template_marker_line(lines)
        if marker is not None:
            removed.append(lines[marker])
        return edit.finalize_removal(result), ''.join(removed)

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

    def _validate_toml(self, text: str, *, existing: bool = False) -> None:
        try:
            # Arrays of hook tables may be separated by unrelated user tables.
            # tomlkit rejects some valid repetitions; no round-trip writer is
            # needed here, so validate against the standard TOML grammar.
            tomllib.loads(text)
        except tomllib.TOMLDecodeError as exc:
            subject = 'Existing' if existing else 'Generated'
            raise SetupError(f'{subject} TOML failed validation: {exc}') from exc

    def _assert_host_safe(self, text: str, owned_servers: set[str]) -> None:
        """Refuse to emit a payload that bricks the host's config parse.

        A stdio/http MCP server with no ``command`` and no ``url`` has no
        transport; the host (Codex) rejects the WHOLE config with "invalid
        transport", so the CLI cannot launch at all. Setup must never write
        such a state — a Daecore host adapter that cannot fully wire a server
        must fail LOUD and leave the host untouched, not commit a partial block.
        """
        broken = edit.mcp_servers_without_transport(text, owned_servers)
        if broken:
            raise SetupError(
                'Refusing to write a Codex config that would leave Daecore MCP '
                f'server(s) {", ".join(broken)} without a transport (no '
                'command / url); that state prevents the host CLI from '
                'launching. Setup aborted this host without modifying it. This '
                'indicates a Daecore template/merge fault, not a user error.',
            )

    def _healing_plan(self, existing_text, template_blocks, marker_line, owned_servers, proposed):
        # If the CURRENT on-disk config already cannot launch the host — a
        # Daecore MCP server has sub-tables but no transport (e.g. the base
        # [mcp_servers.daecore] table went missing while .env / .tools remain) —
        # that is damage, NOT user customization. Heal it via a refresh that
        # APPLIES under --yes, overriding the customized-skip path; the spliced
        # payload restores the missing block(s).
        new_text, new_owned_hash = proposed
        existing_broken = edit.mcp_servers_without_transport(existing_text, owned_servers)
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
                edit.base_table_present(existing_text, server) for server in existing_broken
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
                heal_text, heal_owned_hash = edit.splice_blocks(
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

        return None
