"""Name a discovered source and turn an admission report into source rows."""
from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath

from daecore.admission.report import AdmissionReport
from daecore.ignore_policy import workspace_ignore_case

_NAME_SANITIZE_FALLBACK = 'docs'

# The loader's source-name regex is `^[a-z][a-z0-9_]{0,31}$` (config/loader.py
# `_SOURCE_NAME_RE`): a max-32-char provenance identifier. A synthesized name
# that overflows this raises `ConfigError`
# in `_parse_source`, which aborts the WHOLE config build -- and the indexer's
# broad `except` (autodetect) converts that into a silent `return None`, so a
# registered toml-less workspace with an ordinary deep doc dir indexes ZERO
# chunks with no surfaced error. Every name this module emits MUST therefore be
# capped to this length, INCLUDING the `_N` collision-break suffix.
_MAX_SOURCE_NAME_LEN = 32

# Bytes of blake2s digest appended on overflow (each byte -> 2 hex chars).
_NAME_HASH_BYTES = 3


def cap_source_name(name: str, *, salt: str = '') -> str:
    """Cap `name` to `_MAX_SOURCE_NAME_LEN`, hash-suffixing on overflow.

    A short name is returned unchanged. A long name keeps a
    readable leading prefix and gains a deterministic `_<hash>` suffix so two
    distinct long inputs stay distinct rather than colliding after truncation.
    `salt` distinguishes otherwise-identical names (e.g. the `_N` collision
    suffix) so re-capping a suffixed candidate does not fold back onto the base.
    """
    if len(name) <= _MAX_SOURCE_NAME_LEN:
        return name
    digest = hashlib.blake2s(
        (name + '\x00' + salt).encode('utf-8'), digest_size=_NAME_HASH_BYTES,
    ).hexdigest()
    keep = _MAX_SOURCE_NAME_LEN - len(digest) - 1   # room for the '_' separator
    prefix = name[:keep].rstrip('_')
    capped = f'{prefix}_{digest}'
    # `prefix` came from an already-valid name, so it still starts with a letter.
    return capped


def _source_name_for_dir(rel_dir: str) -> str:
    """Deterministic, valid source name from a directory path.

    Directories get a path-joined, underscore-separated, lowercased identifier, capped
    to the loader's 32-char source-name limit (a deep dir hash-suffixes rather
    than overflowing and silently aborting the autodetect config build).
    """
    if rel_dir in ('.', ''):
        return 'top_level_md'
    parts = [p for p in rel_dir.split('/') if p not in ('', '.')]
    raw = '_'.join(parts)
    # Keep only identifier-safe chars; collapse the rest to underscores.
    cleaned = ''.join(ch if (ch.isalnum() or ch == '_') else '_' for ch in raw).lower()
    cleaned = cleaned.strip('_')
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f'{_NAME_SANITIZE_FALLBACK}_{cleaned}'.strip('_')
    return cap_source_name(cleaned or _NAME_SANITIZE_FALLBACK)


def _source_name_for_group(rel_dir: str, extension: str) -> str:
    """Return a stable source identity for one directory/suffix group.

    Identity must not depend on which sibling groups happen to be admitted:
    otherwise deleting one file can renumber an unchanged source and leave
    stale parser evidence behind. Only the established Markdown source names
    retain their clean spelling; every other group carries its own short key.
    """

    base = _source_name_for_dir(rel_dir)
    if extension == ".md" and (
        rel_dir in ("", ".", "decisions", "rules", "design")
    ):
        return base
    suffix = extension.removeprefix(".").lower() or "files"
    digest = hashlib.blake2s(
        f"{rel_dir}\x00{extension}".encode(),
        digest_size=_NAME_HASH_BYTES,
    ).hexdigest()
    return cap_source_name(f"{base}_{suffix}_{digest}")


def build_config_data(report: AdmissionReport) -> dict:
    """Turn an AdmissionReport into a source-payload `data` dict.

    One `[[sources]]` per admitted (directory, suffix) pair: `path=<dir>` and
    `files=['/*<suffix>']`, the directory's own files with that suffix (the
    auto parser shape-detects per file). The line describes a source group,
    not its members: a rejected sibling, or one that arrives after admission,
    matches it too. Discovery consumers therefore keep only the exact admitted
    paths from the generation's receipt (`build.discovery.paths_for_source`).
    Suffixes group under the workspace's case rule, the rule the line matches
    with.

    A `.md` group keeps the established `decisions`/`rules`/`design` source name.
    Other groups use a
    directory-and-suffix-derived identity that cannot renumber when an
    unrelated sibling is added or removed.

    Returns an empty `sources` list when nothing was admitted -- a toml-less
    workspace with no knowledge docs contributes zero chunks (the build core
    tolerates an empty source list), never an autodetect crash.
    """
    fold = workspace_ignore_case(Path(report.root))
    groups: set[tuple[str, str]] = set()
    for verdict in report.admitted:
        rel_path = PurePosixPath(verdict.rel_path)
        suffix = rel_path.suffix.lower() if fold else rel_path.suffix
        groups.add((rel_path.parent.as_posix(), suffix))

    sources: list[dict] = []
    used_names: set[str] = set()
    for rel_dir, suffix in sorted(groups):
        name = _source_name_for_group(rel_dir, suffix)
        if name in used_names:
            raise ValueError(f"discovery source identity collision: {name}")
        used_names.add(name)
        sources.append({
            'name': name,
            'path': '.' if rel_dir in ('.', '') else rel_dir,
            'files': [f'/*{suffix}'],
        })

    return {'sources': sources}
