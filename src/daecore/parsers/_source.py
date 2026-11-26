"""Frozen parser input, bounded reads and detached result contracts."""
from __future__ import annotations

import io
import os
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from daecore.file_read import lexical_path, open_checked_regular
from daecore.input_budget import DocumentLimitExceeded, OverLimitInput, bounded_text_lines, charge
from daecore.stage_timings import stage

ChunkDict = dict[str, Any]


ParseDisposition = Literal['parsed', 'empty', 'unreadable', 'malformed', 'unsupported']


Parser = Callable[[Path, str, dict[str, Any], Path], Any]


_SOURCE_PATH_OVERRIDES: ContextVar[Mapping[Path, Path | OverLimitInput] | None] = ContextVar(
    'daecore_source_text_overrides',
    default=None,
)


_HELD_SOURCE_TEXT: ContextVar[tuple[Path, str] | None] = ContextVar(
    'daecore_held_source_text',
    default=None,
)


_EXTRACTION_SESSION: ContextVar = ContextVar('daecore_extraction_session', default=None)


@contextmanager
def parser_input_copy():
    """Keep the input until this parse and any decoder reading it have finished."""
    from daecore.document_extraction.session import ExtractionSession

    inherited = _EXTRACTION_SESSION.get()
    session = inherited or ExtractionSession()
    with session.source_snapshot() as copy, (session if inherited is None else nullcontext()):
        token = _EXTRACTION_SESSION.set(session)
        try:
            yield copy
        finally:
            _EXTRACTION_SESSION.reset(token)


@contextmanager
def source_text_overrides(mapping: Mapping[Path, Path | OverLimitInput] | None, *, extraction_session=None):
    """Make the supplied copies authoritative for this parse pass."""
    from daecore.document_extraction.session import ExtractionSession

    inherited = _EXTRACTION_SESSION.get() if extraction_session is None else None
    session = extraction_session or inherited or ExtractionSession()
    extraction_token = _EXTRACTION_SESSION.set(session)
    token = _SOURCE_PATH_OVERRIDES.set(
        {lexical_path(key): value for key, value in mapping.items()} if mapping is not None else None
    )
    primary: BaseException | None = None
    try:
        yield
    except BaseException as exc:
        primary = exc
        raise
    finally:
        _SOURCE_PATH_OVERRIDES.reset(token)
        _EXTRACTION_SESSION.reset(extraction_token)
        try:
            if extraction_session is None and inherited is None:
                session.close()
            elif inherited is None:
                session.stop_worker()
        except Exception as cleanup:  # noqa: BLE001 - preserve a failed parse
            if primary is None:
                raise
            primary.add_note(f'document extraction cleanup failed: {cleanup}')


def extract_source_document(filepath: Path, *, sha256: str):
    """Decode the frozen bytes, reusing this parse pass's verified projection."""
    from daecore.document_extraction import extract_document

    session = _EXTRACTION_SESSION.get()
    extract = session.extract if session is not None else extract_document
    with stage('decode'):
        return extract(resolve_source_path(filepath), suffix=filepath.suffix, sha256=sha256)


@dataclass(frozen=True)
class ExtractionOutcome:
    """Extractor result before the auto parser adds shape and byte evidence."""

    chunks: list[ChunkDict]
    disposition: ParseDisposition
    reason: str
    records_seen: int = 0
    records_emitted: int = 0
    skipped_records: int = 0
    malformed_records: int = 0


def resolve_source_path(filepath: Path) -> Path:
    """Resolve the bytes parsers must read for a logical source path.

    A planned file over its input limit has no frozen copy; it raises that
    limit without ever opening the live file.
    """
    overrides = _SOURCE_PATH_OVERRIDES.get()
    logical = lexical_path(filepath)
    if overrides is None:
        return logical
    try:
        resolved = overrides[logical]
    except KeyError:
        raise OSError(f'source is absent from the frozen input plan: {logical}') from None
    if isinstance(resolved, OverLimitInput):
        raise DocumentLimitExceeded(logical, resolved.reason)
    return resolved


def captured_source_path(filepath: Path) -> Path | None:
    """The copy this parse pass reads in place of a logical source path, or None when it reads the path itself."""
    overrides = _SOURCE_PATH_OVERRIDES.get()
    resolved = overrides.get(lexical_path(filepath)) if overrides is not None else None
    return resolved if isinstance(resolved, Path) else None


@contextmanager
def held_source_text(filepath: Path, data: bytes):
    """Decode captured bytes once and share the text with whole-file extractors.

    The bytes that were hashed as the parser's input are then exactly the bytes
    each extractor decodes, and the text an index stores for the document is
    the text its passages came from.
    """
    with io.TextIOWrapper(io.BytesIO(data), encoding='utf-8', errors='replace') as handle:
        text = handle.read()
    token = _HELD_SOURCE_TEXT.set((lexical_path(filepath), text))
    try:
        yield text
    finally:
        _HELD_SOURCE_TEXT.reset(token)


def read_source_text(filepath: Path) -> str:
    """Read the bytes held or captured for this parser input."""
    held = _HELD_SOURCE_TEXT.get()
    if held is not None and held[0] == lexical_path(filepath):
        return held[1]
    resolved = resolve_source_path(filepath)
    with stage('read'), open_checked_regular(resolved) as fd:
        size = os.fstat(fd).st_size
        charge(allocation=size * 12)
        with os.fdopen(os.dup(fd), 'rb') as binary:
            with io.TextIOWrapper(binary, encoding='utf-8', errors='replace') as handle:
                return handle.read(size + 1)


@contextmanager
def open_source_text(filepath: Path, *, newline: str | None = None):
    """Stream parser text from the same frozen source used by whole-file reads."""
    resolved = resolve_source_path(filepath)
    with resolved.open(
        'r',
        encoding='utf-8',
        errors='replace',
        newline=newline,
    ) as handle:
        yield bounded_text_lines(handle)


def relpath(filepath: Path, repo_root: Path) -> str:
    """Repo-relative posix path for chunk provenance.

    Preserves the existing chunk-id stability contract (chunk_id hashes
    content + source_path + section_path; same path → same id across runs).

    Note on cross-drive Windows: when `filepath` is on a different
    drive than `repo_root` the `relative_to` call raises and parsing falls
    through to the absolute-posix branch. That makes the chunk id
    machine-specific (absolute paths differ across machines) and breaks
    cross-machine cache reuse. The repo-root containment check in
    `_ensure_within_repo` catches this in practice, so the fallback
    branch should be unreachable — kept defensively.
    """
    try:
        return lexical_path(filepath).relative_to(lexical_path(repo_root)).as_posix()
    except (OSError, ValueError):
        return lexical_path(filepath).as_posix()
