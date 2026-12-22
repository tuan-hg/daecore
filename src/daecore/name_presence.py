"""Match the files memories name against the paths a check lists."""
from __future__ import annotations

from pathlib import PurePosixPath


def hidden_name_possible(reference, logical: str, physical: str, *, is_dir: bool) -> bool:
    """An unvisited folder can hide any file. A relative path only proves a trailing part of an absolute name."""
    return is_dir or any(_possible_path(reference, path) for path in (logical, physical))


def _possible_path(reference, path):
    parts = PurePosixPath(path).parts
    if not parts:
        return False
    if 'filename' in reference.kinds and reference.value == parts[-1]:
        return True
    if 'path' not in reference.kinds:
        return False
    named = PurePosixPath(reference.value).parts
    size = min(len(parts), len(named))
    return size > 0 and parts[-size:] == named[-size:]


class NameMatcher:
    """Match case-sensitive file names, and paths by their last parts."""

    def __init__(self, references):
        self._references = {}
        self._filenames = set()
        self._paths: dict = {}
        for reference in references:
            # Most spellings have just one interpretation across all memories.
            variants = self._references.get(reference.value, ())
            if reference not in variants:
                self._references[reference.value] = (*variants, reference)
            if 'filename' in reference.kinds:
                self._filenames.add(reference.value)
            if 'path' in reference.kinds:
                node = self._paths
                for part in reversed(PurePosixPath(reference.value).parts):
                    node = node.setdefault(part, {})
                node[None] = reference.value

    def matching_references(self, path: str) -> frozenset:
        """The references one absolute or project-relative path witnesses. A bare name cannot take a path's match."""
        return frozenset(reference for value, kinds in self._matches(path).items() for reference in self._references[value]
                         if kinds & reference.kinds)

    def _matches(self, path):
        normalized = path.replace('\\', '/')
        parts = normalized.split('/')
        if '' in parts or '.' in parts:
            parts = PurePosixPath(normalized).parts
        found = {parts[-1]: {'filename'}} if parts and parts[-1] in self._filenames else {}
        node = self._paths
        for part in reversed(parts):
            node = node.get(part)
            if node is None:
                break
            if None in node:
                found.setdefault(node[None], set()).add('path')
        return found


__all__ = ['hidden_name_possible', 'NameMatcher']
