"""Whole-file sentinel-marker engine for code/config artifacts.

Targets files that should be entirely Daecore-owned (hook scripts,
generated helper modules, sentinel-marked config dumps) where the
markdown-section engine's "append section to existing body" path would
corrupt the file by injecting HTML comment markers into non-markdown
syntax.

Marker format mirrors the markdown engine's sentinel-marker shape, but
the wrapping comment style is selected per-suffix:

- `.js`, `.mjs`, `.cjs`, `.ts` → `// daecore-setup-template: v<X> sha:<Y> content_hash:<Z>`
- `.py`                       → `# daecore-setup-template: ...`
- `.toml`                     → `# daecore-setup-template: ...`  (whole-file mode, distinct from `TomlBlockEngine`)

The ownership sentinel is the second comment line below the marker:

    <comment> _daecore_owned: <key>@<version>

Engine refuses to overwrite a file whose target path is occupied by an
unsentinel'd file. This is the safety primitive that prevents
pre-marker hook drift where an existing install file at the engine's target
path would otherwise be merged into JS+HTML
hybrid garbage by `MarkdownSectionEngine.MERGE_SECTION`.

Refusal is per-item (returns `MergeAction.ORPHAN_FILE_NO_MARKER`) so
sibling hooks still install when one slot is occupied. Sentinel-missing
files can be backed up before rerunning `daecore setup`; files owned by a
different sentinel key are left for operator review.
"""
from __future__ import annotations

from pathlib import Path

from daecore.sentinel.hashing import canonical_text, compute_content_hash, normalise_newlines
from daecore.sentinel.header import read_header
from daecore.sentinel.marker import render_marker
from daecore.sentinel.types import SentinelKey

from ._publish import publish_text, render_diff
from .types import (
    MergeAction,
    MergePlan,
    SetupError,
    require_setup_write_authority,
)

SUFFIX_COMMENT_PREFIX: dict[str, str] = {
    '.js': '//',
    '.mjs': '//',
    '.cjs': '//',
    '.ts': '//',
    '.py': '#',
    '.toml': '#',
}
"""Suffix → line-comment prefix. Block-comment forms (`/* */`) are not used —
single-line `//` / `#` keeps marker scanning trivial and prevents the
parser ambiguity that block comments introduce in JSON-with-comments
dialects.
"""


class WholeFileSentinelEngine:
    """Whole-file engine — owns the file when its first comment block carries the sentinel.

    The engine is parameterised by file suffix so it can reuse the same
    plan/apply algorithm across JS, Python, and TOML whole-file targets
    without leaking suffix dispatch into the engine protocol. Each
    instance locks the comment style at construction.
    """

    name = 'whole-file-sentinel'

    def __init__(self, suffix: str) -> None:
        if suffix not in SUFFIX_COMMENT_PREFIX:
            raise SetupError(
                f'WholeFileSentinelEngine: no comment style registered for suffix {suffix!r}. '
                f'Supported: {sorted(SUFFIX_COMMENT_PREFIX)}.',
            )
        self.suffix = suffix
        self._prefix = SUFFIX_COMMENT_PREFIX[suffix]

    def plan(
        self,
        existing: str | None,
        template: str,
        version: str,
        *,
        template_hash: str,
    ) -> MergePlan:
        template = normalise_newlines(template).rstrip('\n') + '\n'
        expected_key = self._expected_key_from_template(template)
        body_hash = compute_content_hash(self._canonical_body(template))
        rendered = self._stamp_marker(template, version, template_hash, body_hash)

        if existing is None:
            return MergePlan(
                action=MergeAction.CREATE,
                target_path=Path('<unbound>'),
                payload=rendered,
                diff_preview=render_diff('', rendered),
                rationale='File absent; writing fresh Daecore-owned file.',
            )

        existing_text = canonical_text(existing).rstrip('\n') + '\n'
        header = self._read_header(existing_text)
        ownership = header.ownership
        if ownership is None:
            # Orphan refusal. Per-item, not raise — sibling targets still install.
            return MergePlan(
                action=MergeAction.ORPHAN_FILE_NO_MARKER,
                target_path=Path('<unbound>'),
                payload=None,
                diff_preview='',
                rationale=(
                    f'Existing file lacks `{self._prefix} _daecore_owned: ...` sentinel; '
                    'refusing to overwrite. Back up + remove the file before re-running setup, '
                    'then run `daecore setup` to install the managed file safely.'
                ),
                metadata={'existing_bytes': len(existing_text)},
            )
        observed_key, observed_version = ownership
        if observed_key != expected_key:
            return MergePlan(
                action=MergeAction.ORPHAN_FILE_NO_MARKER,
                target_path=Path('<unbound>'),
                payload=None,
                diff_preview='',
                rationale=(
                    f'Existing file is owned by `{observed_key}`, but this setup target '
                    f'expects `{expected_key}`; refusing to overwrite.'
                ),
                metadata={
                    'existing_bytes': len(existing_text),
                    'observed_key': str(observed_key),
                    'observed_version': observed_version,
                    'expected_key': str(expected_key),
                },
            )

        marker = header.marker
        current_body_hash = compute_content_hash(header.body)

        if (
            marker is not None
            and marker.matches_template(template_hash)
            and marker.installed_hash == current_body_hash
        ):
            # Same template AND an unedited body still is not "current": the
            # RENDER can have moved under it. A runtime promotion changes the
            # interpreter and script paths baked into these files, and neither
            # the template hash nor the body hash notices, so the installed
            # copy kept pointing at the old runtime and no re-run could fix
            # it. The JSON and TOML engines already refresh on this; the
            # whole-file engine was the one that did not.
            # `body_hash` IS this render's canonical body hash — the same
            # value the marker would carry after a refresh — so comparing it
            # here cannot disagree with what a subsequent plan reads back.
            if body_hash != current_body_hash:
                return MergePlan(
                    action=MergeAction.STALE_REFRESH,
                    target_path=Path('<unbound>'),
                    payload=rendered,
                    diff_preview=render_diff(existing_text, rendered),
                    rationale=(
                        'Installed render carries stale environment facts '
                        '(runtime or interpreter paths changed); refreshing '
                        'the file.'
                    ),
                )
            return MergePlan(
                action=MergeAction.NOOP,
                target_path=Path('<unbound>'),
                payload=None,
                rationale='File matches current Daecore template.',
            )

        if marker is not None and marker.installed_hash == current_body_hash:
            return MergePlan(
                action=MergeAction.STALE_REFRESH,
                target_path=Path('<unbound>'),
                payload=rendered,
                diff_preview=render_diff(existing_text, rendered),
                rationale='Older Daecore template recorded; replacing file wholesale.',
            )

        # Edited since install, or no header marker records what was installed.
        # The ownership line makes the whole file Daecore's, and Daecore
        # maintains what it owns, so the current rendering replaces it.
        return MergePlan(
            action=MergeAction.STALE_REFRESH,
            target_path=Path('<unbound>'),
            payload=rendered,
            diff_preview=render_diff(existing_text, rendered),
            rationale=(
                ('File edited inside Daecore\'s ownership header. ' if marker is not None and marker.installed_hash
                 else 'No installed-content hash in the file header records the body. ')
                + "Restoring Daecore's content."
            ),
            metadata={
                'installed_hash_recorded': marker.installed_hash if marker is not None else None,
                'installed_hash_current': current_body_hash,
            },
        )

    def apply(self, path: Path, plan: MergePlan, *, preimage: str | None) -> None:
        if not plan.is_writable or plan.payload is None:
            return
        require_setup_write_authority()
        publish_text(path, plan.payload, preimage=preimage)

    def _canonical_body(self, text: str) -> str:
        """Body content used for hashing: everything but the header's marker
        line, which re-stamping on every install would otherwise churn."""
        return self._read_header(text).body

    def _read_header(self, text: str):
        return read_header(text, comment_prefix=self._prefix)

    def _expected_key_from_template(self, template: str) -> SentinelKey:
        ownership = self._read_header(template).ownership
        if ownership is None:
            raise SetupError(
                'Whole-file setup template lacks a parseable `_daecore_owned` '
                f'line using `{self._prefix}` comments.',
            )
        return ownership[0]

    def _stamp_marker(
        self,
        text: str,
        version: str,
        template_hash: str,
        installed_hash: str,
    ) -> str:
        marker_line = (
            f'{self._prefix} daecore-setup-template: '
            f'{render_marker(version, template_hash, installed_hash)}'
        )
        text = canonical_text(text)
        span = self._read_header(text).marker_span
        if span is not None:
            return text[:span[0]] + marker_line + '\n' + text[span[1]:]
        # No marker line in source. Insert after shebang (if present) or at top.
        lines = text.splitlines(keepends=True)
        insert_at = 1 if lines and lines[0].startswith('#!') else 0
        lines.insert(insert_at, marker_line + '\n')
        return ''.join(lines)
