"""A look at the files an addition would index, before a person approves it. Nothing is saved."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


def review_intake(approval, entry, rules) -> dict:
    """Measure local files from the listed selection before an interactive approval. ``rules`` is the workspace's
    configuration or its policy."""
    from daecore.eligibility.survey_walk import survey_workspace
    from daecore.ignore_policy import WorkspaceIgnore
    from daecore.storage.index.hygiene_review import group_selections, preview_review

    approval.validate(entry)
    root = Path(entry.root_path)
    survey = survey_workspace(root, declarations=rules.sources, discovers=rules.discovery.enabled,
                              ignore_rules=WorkspaceIgnore(root, rules.ignore_patterns))
    look = _Look(root, approval, {source.name: source for source in rules.sources})
    report = preview_review(look.measured(survey))
    report['groups'] = group_selections(report['groups'], survey, root, rules.ignore_patterns)
    report['unexamined'] = look.skipped
    report['copies_only'] = look.copies_only
    return report


def review_findings(report) -> list[str]:
    """Each flagged group of a review, with its signal counts and the scope of its action."""
    lines = []
    for group in report['groups']:
        reasons = ', '.join(f"{n} {label.replace('_', ' ')}" for label, n in group['signal_counts'].items())
        count = group['selected_count']
        # Beside a folder that cannot be listed, no line and no count is offered: neither could be proven.
        of = '' if count is None else f"{group['flagged_count']} of {count} {'file' if count == 1 else 'files'} "
        summary = f"{group['path']} — {of}flagged ({reasons})"
        if group['declaration']:
            summary += f". Narrow the {group['declaration']!r} declaration to exclude these files."
        elif not group['ignore_line']:
            summary += '. No safe ignore line is available for this selection.'
        lines.append(summary)
    return lines


def review_gaps(report) -> list[str]:
    """The files a review could not check."""
    lines = []
    if n := report['unexamined']:
        lines.append(f"Could not preview {n} {'file' if n == 1 else 'files'}.")
    if paths := report['not_fully_compared']:
        n = len(paths)
        lines.append(f"{n} {'file' if n == 1 else 'files'} not fully compared because of common passages.")
    return lines


def unread_lines(unread) -> list[str]:
    """What the listing could not read, in plain words, and what becomes of it."""
    lines = [_unread_words(gap) for gap in unread[:_UNREAD_SHOWN]]
    if len(unread) > _UNREAD_SHOWN:
        lines.append(f'and {len(unread) - _UNREAD_SHOWN:,} more')
    if any(gap.kind != 'name' for gap in unread):
        lines.append('Daecore adds what is there once it can read it')
    return lines


def _unread_words(gap) -> str:
    if gap.kind == 'name':
        folder = 'this folder' if gap.path == '.' else gap.path
        return f'a name in {folder} that Daecore cannot use; rename it to include it'
    return f"{gap.path} ({gap.reason.removeprefix('unreadable: ')})"


_UNREAD_SHOWN = 5


def intake_review_lines(report) -> list[str]:
    """Describe the signal counts and the scope of each action before indexing."""
    lines = review_findings(report) or ['No suggestions for the files previewed.']
    lines.append('For PDF, Word, PowerPoint and HTML, this preview checks exact copies. Other signals appear after indexing.')
    lines.extend(review_gaps(report))
    lines.append('Later, ask your agent to review the suggestions from daecore sources --review.')
    return lines


class _Look:
    """One pass over the approved files. ``skipped`` counts those that could not be measured as they were listed."""

    def __init__(self, root: Path, approval, sources: dict):
        self._root, self._approval, self._sources = root, approval, sources
        self.skipped = self.copies_only = 0

    def measured(self, survey):
        """Yield what ``preview_review`` compares of each file that still is as it was listed."""
        for key, (lane, owner, spelling, _) in self._approval.selection.files.items():
            seen = survey.files.get(key)
            as_listed = seen is not None and (lane, owner, spelling) == (seen.lane, seen.source_name, seen.spelling)
            item = self._measure(key, seen) if as_listed and seen.locality == 'local' else None
            if item is None:
                self.skipped += 1
                continue
            # A decoded format is compared by its bytes only, so only its exact copies are flagged.
            self.copies_only += item[4] is None
            yield item

    def _measure(self, key: str, seen):
        from daecore.documents.readers import file_reader
        from daecore.file_read import ReadFailed, open_checked_regular
        from daecore.input_budget import DocumentLimitExceeded
        from daecore.source_capture import input_limit

        path, source = self._root / key, self._sources.get(seen.source_name)
        reader = file_reader(key, declared=source is not None)
        try:
            with open_checked_regular(path, root=self._root, max_bytes=input_limit(path)) as fd:
                info = os.fstat(fd)
                if not self._unchanged(key, seen, info):
                    return None
                with os.fdopen(fd, 'rb', closefd=False) as stream:
                    if reader.decoded:
                        digest, evidence = _digest(stream, info.st_size), None
                    else:
                        digest, evidence = _read(stream, info.st_size, key, reader, source)
        except (OSError, ReadFailed, DocumentLimitExceeded):
            return None
        return None if digest is None else (key, seen.source_name, digest, info.st_mtime_ns, evidence)

    def _unchanged(self, key: str, seen, info) -> bool:
        """Whether the opened file is the one listed, in the approved folder."""
        from daecore.filesystem_walk import logical_relative_path
        from daecore.source_capture import content_locality, file_identity
        from daecore.workspace.filesystem import root_identity

        try:
            in_place = logical_relative_path(self._root / key, self._root) == key
        except ValueError:  # An ancestor moved outside the approved root after the open.
            return False
        same_file = bool(seen.identity) and file_identity(info) == seen.identity
        same_bytes = (info.st_size, info.st_mtime_ns) == (seen.size, seen.mtime_ns)
        return (in_place and same_file and same_bytes and content_locality(info) == 'local'
                and root_identity(self._root) == self._approval.root_identity)


def _digest(stream, size: int) -> bytes | None:
    """The digest of exactly this many bytes, or None when the file ends early."""
    digest = hashlib.sha256()
    while size:
        block = stream.read(min(65536, size))
        if not block:
            return None
        digest.update(block)
        size -= len(block)
    return digest.digest()


def _read(stream, size: int, key: str, reader, source):
    """The digest and the comparable text of a file this process can read itself, or no digest."""
    from daecore.documents.hygiene import HygieneEvidence
    from daecore.input_budget import charge, parsing_budget

    with parsing_budget(key):
        reader.charge_input_bytes(size)
        raw = stream.read(size)
        if len(raw) != size:
            return None, None
        result = reader.read(raw, key, source.parser_options if source else None)
        if result.disposition != 'parsed':
            return None, None
        if not reader.charges_input:
            charge(objects=len(result.units))
        return result.document.input_digest, HygieneEvidence.from_reader(result)


__all__ = ['intake_review_lines', 'review_findings', 'review_gaps', 'review_intake', 'unread_lines']
