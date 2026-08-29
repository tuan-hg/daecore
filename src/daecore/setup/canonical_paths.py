"""Versioned canonical source-path policy for setup/onboarding."""
from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import PurePosixPath
from typing import Any

_RESOURCE_NAME = 'canonical_source_paths.json'
CANONICAL_SOURCE_PATHS_VERSION = 1


@dataclass(frozen=True)
class CanonicalSourcePaths:
    """Loaded canonical source-path policy.

    Paths are POSIX-style, repo-root-relative strings. Directory entries end
    with ``/``; single-file entries do not.
    """

    version: int
    include: tuple[str, ...]
    exclude_within_canonical: tuple[str, ...]
    hard_never_index: tuple[str, ...]
    extension_allowlist: tuple[str, ...]
    single_file_allowlist: tuple[str, ...]

    @property
    def candidate_dirs(self) -> tuple[str, ...]:
        return tuple(path for path in self.include if path.endswith('/'))

    @property
    def candidate_files(self) -> tuple[str, ...]:
        files = [path for path in self.include if not path.endswith('/')]
        for path in self.single_file_allowlist:
            if path not in files:
                files.append(path)
        return tuple(files)

    def allows(self, rel_path: str) -> bool:
        """Return whether ``rel_path`` is allowed by the canonical policy."""
        rel = _normalize_rel_path(rel_path)
        if not rel:
            return False
        if self._matches_any(rel, self.hard_never_index):
            return False
        if self._matches_any(rel, self.exclude_within_canonical):
            return False
        if not self._included(rel):
            return False
        suffix = PurePosixPath(rel).suffix.lower()
        return rel in self.single_file_allowlist or suffix in self.extension_allowlist

    def _included(self, rel: str) -> bool:
        for include in self.include:
            if include.endswith('/'):
                if rel.startswith(include):
                    return True
            elif rel == include:
                return True
        return False

    @staticmethod
    def _matches_any(rel: str, patterns: tuple[str, ...]) -> bool:
        return any(_matches_policy_pattern(rel, pattern) for pattern in patterns)


@cache
def load_canonical_source_paths() -> CanonicalSourcePaths:
    """Load canonical source paths from package data."""
    text = resources.files(__package__).joinpath(_RESOURCE_NAME).read_text(encoding='utf-8')
    raw = json.loads(text)
    return _parse_policy(raw)


def _parse_policy(raw: dict[str, Any]) -> CanonicalSourcePaths:
    if not isinstance(raw, dict):
        raise ValueError(f'{_RESOURCE_NAME} must contain a JSON object')
    required = (
        'version',
        'include',
        'exclude_within_canonical',
        'hard_never_index',
        'extension_allowlist',
        'single_file_allowlist',
    )
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f'{_RESOURCE_NAME} missing required keys: {missing}')
    version = raw['version']
    if (
        type(version) is not int
        or version != CANONICAL_SOURCE_PATHS_VERSION
    ):
        raise ValueError(
            f'{_RESOURCE_NAME} has unsupported version {version!r}; '
            f'expected {CANONICAL_SOURCE_PATHS_VERSION}'
        )
    return CanonicalSourcePaths(
        version=version,
        include=_tuple_of_strings(raw['include'], 'include'),
        exclude_within_canonical=_tuple_of_strings(
            raw['exclude_within_canonical'],
            'exclude_within_canonical',
        ),
        hard_never_index=_tuple_of_strings(raw['hard_never_index'], 'hard_never_index'),
        extension_allowlist=_tuple_of_strings(raw['extension_allowlist'], 'extension_allowlist'),
        single_file_allowlist=_tuple_of_strings(
            raw['single_file_allowlist'],
            'single_file_allowlist',
        ),
    )


def _tuple_of_strings(value: Any, key: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f'{_RESOURCE_NAME} key {key!r} must be a list of strings')
    return tuple(value)


def _normalize_rel_path(rel_path: str) -> str:
    rel = rel_path.replace('\\', '/').lstrip('/')
    if rel.startswith('./'):
        rel = rel[2:]
    return rel


def _matches_policy_pattern(rel: str, pattern: str) -> bool:
    pattern = _normalize_rel_path(pattern)
    if pattern.endswith('/'):
        stripped = pattern.rstrip('/')
        return rel == stripped or rel.startswith(pattern) or f'/{pattern}' in rel
    if fnmatch.fnmatchcase(rel, pattern):
        return True
    if not pattern.startswith('**/'):
        return fnmatch.fnmatchcase(rel, f'**/{pattern}')
    return False
