"""Corpus admission cascade: knowledge-vs-junk gate for convention discovery.

Replaces the legacy `init --auto` parser-shape inference workflow. The job here
is the opposite of shape detection: decide whether a walker-discovered file is
*knowledge worth indexing* (operator prose in a canonical knowledge root) or
*junk* (a telemetry dump, a fixture, a build artifact that slipped the walker).

Two stages, cheapest first:

  Stage-1 (pure-Python, no model): path / extension rules + a structural sniff
    (line-length uniformity plus JSONL shape detection). Verdict per file:
      ADMIT   -- confidently prose in a knowledge root
      REJECT  -- excluded path/ext, or a structural data dump
      UNSURE  -- neither confidently prose nor confidently junk

  Stage-2 (embedding gate, UNSURE files only): a two-class, in-wheel prototype
    scorer (`prototypes.ProtoScorer`, nearest-exemplar). Every
    workspace's UNSURE files are scored identically against a FIXED authored
    knowledge-vs-junk exemplar set (shipped in the wheel), producing a signed
    margin banded three ways: confident-knowledge -> admit, confident-junk ->
    exclude (the only sanctioned drop), uncertain -> admit + FLAG (fail-open).
    This is deterministic across repos (the same file resolves the same way
    everywhere), unlike the retired one-class workspace-self-centroid.

Design invariants:
  - FAIL-OPEN: an uncertain file is admitted (and flagged), never silently
    dropped. A confident-junk exclude IS sanctioned; fail-open governs
    the uncertain band, not "admit everything."
  - NO COLD-START: the prototype set ships in-wheel and is always present, so
    there is no too-few-docs fallback. The only fail-open branches are
    embedder-unavailable -> admit and embedder-exception -> admit.
  - OPERATOR-REVIEWABLE: every verdict carries a reason + the stage that
    decided it (see `AdmissionReport`).

Knowledge-shaped fixtures under evaluation and test directories are excluded
by the walker's default path rules before Stage 1. A content classifier cannot
distinguish a fixture that is byte-identical to a real document.

The three-band margin thresholds (`ADMIT_HI` / `EXCL_LO`, in `prototypes`) are
held constant unless a prospectively defined routed evaluation justifies a
change. Structural sniff cutoffs remain conservative and independently tested.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path
from typing import Literal

from daecore.admission.prototypes import (
    ADMISSION_SAMPLE_MAX_TOKENS,
    ADMIT_HI,
    EXCL_LO,
    ProtoScorer,
    prototype_fingerprint,
)
from daecore.auto_init.walker import (
    Candidate,
    CandidateFingerprint,
    DiscoveryContentSnapshotStore,
    DiscoveryInventory,
    ExcludedPath,
    discover_candidates_with_report,
)
from daecore.config.schema import CONFIG_SCHEMA_VERSION
from daecore.filesystem_walk import resolved_logical_path, usable_path
from daecore.json_records import iter_json_record_fields

Verdict = Literal['admit', 'reject', 'unsure']

# --- Stage-1 data-dump sniff parameters ------------------------------------
#
# These cutoffs separate operator prose from a machine-emitted data dump. They
# are intentionally conservative: a borderline file lands UNSURE and is
# decided by the embedding gate instead of being rejected here.

# A file is sampled (not fully read) for the sniff -- a dump reveals its shape
# in the first window, and reading a 50 MB log to classify it is wasteful.
SNIFF_SAMPLE_BYTES: int = 64_000

# Fraction of non-empty lines that must share a near-identical length for the
# file to read as machine-generated (telemetry / CSV / fixed-width dump). Real
# prose has high line-length variance; a dump is monotonous.
LINE_UNIFORMITY_REJECT_RATIO: float = 0.90

# Fraction of non-empty lines that must each parse as a standalone JSON object
# for Stage 1 to recognize JSONL record shape. For an eligible JSONL source this
# routes to semantic review; valid record syntax is not evidence of junk.
JSONL_DENSITY_SHAPE_RATIO: float = 0.80

# Below this many non-empty lines the sniff abstains (too little signal to call
# uniformity): a 3-line file is UNSURE, decided by the embedding gate.
SNIFF_MIN_LINES: int = 8

# A line-length bucket width: two lines whose lengths fall in the same
# `LINE_LENGTH_BUCKET`-wide bucket count as "the same length". Tolerates the
# minor jitter a real dump still has (timestamps of varying ms precision).
LINE_LENGTH_BUCKET: int = 4

# --- Stage-2 admission-sample parameters -----------------------------------
#
# Admission scores a bounded SAMPLE of each Stage-1-UNSURE file against the
# in-wheel two-class prototype set. The sample is the document HEAD plus up to
# two INTERIOR windows: head-only sampling misreads TOC-headed /
# heterogeneous files (a README whose head is a link index; a source file whose
# head is a license banner) where the knowledge-vs-junk signal sits in the body.
# One sample-embed per UNSURE file is the only extra model cost the cascade adds.
#
# Admission is a file-classification path, separate from retrieval and reranker
# passage geometry. Its sample and exemplars share a 512-token content budget.
# Applying the corresponding character cap before embedding keeps results
# stable when the underlying model accepts a wider sequence. The token budget
# lives in `prototypes` and is also part of the vector-cache key.
ADMISSION_SAMPLE_MAX_CHARS: int = ADMISSION_SAMPLE_MAX_TOKENS * 4  # ~512 tok ~= 2048 chars

# JSONL admission parses only complete records. A pathological single record is
# skipped after this bound instead of retaining an unbounded line or embedding a
# byte fragment. If no bounded complete record exists, the ordinary Stage-2
# empty-sample rule admits and flags the file.
JSONL_ADMISSION_RECORD_MAX_BYTES: int = 256 * 1024
JSONL_ADMISSION_MAX_FIELDS: int = 64
JSONL_ADMISSION_FIELD_MAX_CHARS: int = 256
_JSONL_SUFFIXES: frozenset[str] = frozenset({'.jsonl', '.ndjson'})


# Path segments that are knowledge roots: a file under one of these is prose
# in a canonical knowledge location and admitted at Stage-1 without an embed.
# These are conventional documentation homes; the walker already discovered the
# file, so its extension is indexable -- this only distinguishes "confident
# knowledge root" (ADMIT) from "plausible but unverified" (UNSURE).
KNOWLEDGE_ROOT_SEGMENTS: frozenset[str] = frozenset({
    'docs',
    'doc',
    'adr',
    'decisions',
    'rules',
    'design',
    'notes',
    'wiki',
    'rfcs',
    'specs',
})


@dataclass(frozen=True)
class FileVerdict:
    """One file's admission decision, carrying its reason for the report.

    `stage` names the mechanism that decided: `stage1` (pure-Python path/dump/
    knowledge-root), `stage2` (the two-class prototype scorer -- admit, exclude,
    or uncertain->admit+flag), or `fail-open` (admitted because Stage-2
    could not run: no embedder available, or the embedder raised). The retired
    `cold-start` value is gone -- the in-wheel prototype set is always
    present, so there is no too-few-docs branch to fall back on.
    """
    rel_path: str                 # POSIX, repo-root-relative
    verdict: Verdict
    stage: Literal['stage1', 'stage2', 'fail-open']
    reason: str
    confidence: float | None = None   # Stage-2 prototype MARGIN, when an embed decided
    # Provenance: 'cascade' marks a discovery-lane admit; None for the declared
    # lane / non-discovery callers. Consumed by report/doctor/audit, not ranking.
    discovered_by: str | None = None


@dataclass(frozen=True)
class AdmissionReport:
    """Operator-reviewable outcome of an admission pass."""
    root: Path
    admitted: tuple[FileVerdict, ...]
    rejected: tuple[FileVerdict, ...]
    unsure: tuple[FileVerdict, ...]   # flagged admits (uncertain-band + fail-open), for review
    walker_excluded: tuple[ExcludedPath, ...] = ()
    discovery_inventory: DiscoveryInventory | None = None
    content_snapshot_store: DiscoveryContentSnapshotStore | None = None
    prototype_fingerprint: str | None = None
    embedder_fingerprint: str | None = None

    @property
    def admitted_paths(self) -> tuple[str, ...]:
        return tuple(v.rel_path for v in self.admitted)

    def format_report(self) -> str:
        """Human-readable admit/reject/unsure summary with per-file reasons.

        Surfaces the flagged/unsure dimension: `unsure` is the
        uncertain-band and fail-open admits that MOST need operator review
        (they were admitted, but without a confident signal), so the header
        count and a dedicated section call them out distinctly from the
        plain ADMITTED listing they are also a subset of.
        """
        lines: list[str] = []
        lines.append(f'daecore admission (root: {self.root})')
        lines.append(
            f'  admitted={len(self.admitted)} '
            f'rejected={len(self.rejected)} '
            f'flagged={len(self.unsure)} '
            f'walker-excluded={len(self.walker_excluded)}'
        )
        if self.discovery_inventory is not None:
            inventory = self.discovery_inventory
            status = 'complete' if inventory.complete else 'INCOMPLETE'
            detail = f' error={inventory.error}' if inventory.error else ''
            lines.append(
                f'  enumeration={status} directories={inventory.directories_seen} '
                f'files={inventory.files_seen}{detail}'
            )
        if self.admitted:
            lines.append('  ADMITTED:')
            for v in self.admitted:
                conf = f' (margin={v.confidence:.2f})' if v.confidence is not None else ''
                lines.append(f'    + {v.rel_path}  [{v.stage}] {v.reason}{conf}')
        if self.rejected:
            lines.append('  REJECTED:')
            for v in self.rejected:
                lines.append(f'    - {v.rel_path}  [{v.stage}] {v.reason}')
        if self.unsure:
            lines.append('  FLAGGED (admitted, needs operator review):')
            for v in self.unsure:
                conf = f' (margin={v.confidence:.2f})' if v.confidence is not None else ''
                lines.append(f'    ? {v.rel_path}  [{v.stage}] {v.reason}{conf}')
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
# .daecoreignore (operator exclude list)
# ---------------------------------------------------------------------------
#
# A `.daecoreignore` at the workspace root lets the operator drop files from
# convention discovery WITHOUT writing a full daecore.toml. It defaults to
# empty (an absent file is a no-op). Patterns are a gitignore-style SUBSET,
# resolved last-match-wins so a later `!negation` re-allows an earlier match:
#
#     *.log            -- ignore every .log
#     scratch/         -- ignore everything under scratch/
#     /TODO.md         -- ignore the root TODO.md only (anchored)
#     !docs/keep.log   -- but re-allow this one
#
# An ignored file routes through a Stage-1 `reject` verdict, so it flows into
# the synthetic source's `exclude_globs` as an ESCAPED LITERAL PATH -- the only
# patterns `expand_paths` ever sees. The gitignore->fnmatch translation lives
# HERE and never reaches expand_paths, sidestepping the semantics-mismatch
# footgun; and last-match-wins negation (which a flat any-match exclude list
# cannot express) is resolved per-file before a verdict is assigned.
#
# This governs the CONVENTION (toml-less) path only -- Stage-1 does not run when
# a daecore.toml is present (its author owns their own exclude_globs).

IGNORE_FILENAME = '.daecoreignore'


def _compile_ignore(text: str) -> list[tuple[bool, str]]:
    """Compile `.daecoreignore` text into ordered (negated, fnmatch_glob) rules.

    Supported gitignore subset:
      - `# comment` and blank lines -> skipped
      - `dir/`                      -> `dir/*` and `dir` (the dir and its tree)
      - `*.ext` / `name`            -> matches that basename at any depth
      - `/anchored`                 -> matches only at the repo root
      - `!pattern`                  -> negation (re-allow), same translation
    Patterns are matched against POSIX repo-relative paths, last-match-wins.
    """
    rules: list[tuple[bool, str]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        negated = line.startswith('!')
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        anchored = line.startswith('/')
        if anchored:
            line = line[1:]
        is_dir = line.endswith('/')
        if is_dir:
            line = line[:-1]
        if anchored:
            base = line
        else:
            # Unanchored: match at any depth. fnmatch has no `**`, so admit both
            # a root-level hit (`line`) and a nested hit (`*/line`).
            base = line
        globs = [base] if anchored else [base, f'*/{base}']
        for g in globs:
            if is_dir:
                # The directory itself and everything under it.
                rules.append((negated, g))
                rules.append((negated, f'{g}/*'))
            else:
                rules.append((negated, g))
    return rules


def _is_ignored(rel_path: str, rules: list[tuple[bool, str]]) -> bool:
    """Last-match-wins evaluation of compiled ignore rules against `rel_path`.

    Uses `fnmatch.fnmatchcase`, NOT `fnmatch.fnmatch`: the latter
    normalizes case via `os.path.normcase`, which is a no-op on POSIX but
    case-INSENSITIVE on Windows -- the same pattern set would silently ignore
    a differently-cased match only on some operators' machines.
    `fnmatchcase` is case-sensitive everywhere, matching gitignore semantics.
    """
    ignored = False
    for negated, glob in rules:
        if fnmatch.fnmatchcase(rel_path, glob):
            ignored = not negated
    return ignored


def load_ignore_rules(root: Path) -> list[tuple[bool, str]]:
    """Read + compile `<root>/.daecoreignore`. Empty list when absent/unreadable."""
    path = usable_path(resolved_logical_path(root) / IGNORE_FILENAME)
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return []
    return _compile_ignore(text)


# ---------------------------------------------------------------------------
# Stage-1: pure-Python path / extension / data-dump sniff
# ---------------------------------------------------------------------------

def _read_sample(path: Path, n_bytes: int, *, offset: int = 0) -> str | None:
    """Read up to `n_bytes` of `path` starting at byte `offset`, decoded UTF-8
    (errors replaced). None on IO error.

    `offset` defaults to 0 -- a plain head read, the Stage-1 dump-sniff's
    contract. The admission sampler (`_read_admission_sample`) passes interior
    byte offsets to append body windows past the head. Seeking mid-file can
    split a multibyte char at the window boundary; `errors='replace'` turns that
    into a lone replacement char rather than a decode failure -- harmless for an
    embedding sample.
    """
    try:
        with open(path, 'rb') as f:
            if offset:
                f.seek(offset)
            raw = f.read(n_bytes)
    except OSError:
        return None
    return raw.decode('utf-8', errors='replace')


def _bounded_json_field_text(fields: tuple[str, ...], max_chars: int) -> str:
    """Render flattened JSON fields without letting one value consume a region."""
    parts: list[str] = []
    used = 0
    for field in fields:
        field = field.strip()
        if not field:
            continue
        if len(field) > JSONL_ADMISSION_FIELD_MAX_CHARS:
            field = field[:JSONL_ADMISSION_FIELD_MAX_CHARS - 3] + '...'
        separator = '\n' if parts else ''
        remaining = max_chars - used - len(separator)
        if remaining <= 0:
            break
        if len(field) > remaining:
            field = (
                field[:remaining - 3] + '...'
                if remaining >= 4
                else field[:remaining]
            )
        parts.append(separator + field)
        used += len(separator) + len(field)
        if used >= max_chars:
            break
    return ''.join(parts)


class _JsonlAdmissionSampler:
    """Select complete JSON object records around three byte regions.

    The input still streams from byte zero so line boundaries are authoritative.
    Only the record containing, or first valid record after, each target is
    parsed. Oversized records are skipped rather than sampled as fragments.
    """

    def __init__(self, size: int, max_chars: int):
        self._targets = (0, size // 2, (size * 3) // 4)
        self._max_chars = max_chars
        self._selected: dict[int, tuple[int, tuple[str, ...]]] = {}
        self._line = bytearray()
        self._line_oversized = False
        self._line_start = 0
        self._position = 0

    def feed(self, block: bytes) -> None:
        """Consume one sequential byte block."""
        if len(self._selected) == len(self._targets):
            self._position += len(block)
            return
        segment_start = 0
        while True:
            newline = block.find(b'\n', segment_start)
            if newline < 0:
                self._append(block[segment_start:])
                break
            self._append(block[segment_start:newline + 1])
            line_end = self._position + newline + 1
            self._finish_line(line_end)
            self._line_start = line_end
            if len(self._selected) == len(self._targets):
                self._position += len(block)
                return
            segment_start = newline + 1
        self._position += len(block)

    def _append(self, segment: bytes) -> None:
        if not segment or self._line_oversized:
            return
        if len(self._line) + len(segment) > JSONL_ADMISSION_RECORD_MAX_BYTES:
            self._line.clear()
            self._line_oversized = True
            return
        self._line.extend(segment)

    def _finish_line(self, line_end: int) -> None:
        raw = bytes(self._line)
        oversized = self._line_oversized
        self._line.clear()
        self._line_oversized = False

        pending = [
            index
            for index, target in enumerate(self._targets)
            if index not in self._selected and target < line_end
        ]
        if not pending or oversized:
            return
        try:
            record = json.loads(raw.strip().decode('utf-8-sig'))
        except (json.JSONDecodeError, UnicodeError, RecursionError):
            return
        if not isinstance(record, dict):
            return
        fields = tuple(islice(
            iter_json_record_fields(record),
            JSONL_ADMISSION_MAX_FIELDS,
        ))
        if not any(field.strip() for field in fields):
            return
        selected = (self._line_start, fields)
        for index in pending:
            self._selected[index] = selected

    def finish(self) -> str:
        """Finish an unterminated last record and render the bounded sample."""
        if self._line or self._line_oversized:
            self._finish_line(self._position)

        entries: list[tuple[int, int, tuple[str, ...]]] = []
        seen_starts: set[int] = set()
        for index in range(len(self._targets)):
            selected = self._selected.get(index)
            if selected is None:
                continue
            start, fields = selected
            if start in seen_starts:
                continue
            seen_starts.add(start)
            entries.append((index, start, fields))
        if not entries:
            return ''

        separator = '\n[...]\n'
        available = max(0, self._max_chars - len(separator) * (len(entries) - 1))
        weights = [2 if index == 0 else 1 for index, _, _ in entries]
        remaining_chars = available
        remaining_weight = sum(weights)
        rendered: list[str] = []
        for entry, weight in zip(entries, weights, strict=True):
            _, _, fields = entry
            budget = (
                remaining_chars
                if weight == remaining_weight
                else (remaining_chars * weight) // remaining_weight
            )
            rendered.append(_bounded_json_field_text(fields, budget))
            remaining_chars -= budget
            remaining_weight -= weight
        return separator.join(text for text in rendered if text)[:self._max_chars]


def _read_jsonl_admission_sample(path: Path, max_chars: int) -> str | None:
    """Read a complete-record JSONL sample, or None on IO/race failure."""
    try:
        with path.open('rb') as stream:
            before = os.fstat(stream.fileno())
            sampler = _JsonlAdmissionSampler(before.st_size, max_chars)
            position = 0
            while block := stream.read(1024 * 1024):
                sampler.feed(block)
                position += len(block)
            after = os.fstat(stream.fileno())
    except OSError:
        return None
    if (
        position != before.st_size
        or after.st_size != before.st_size
        or after.st_mtime_ns != before.st_mtime_ns
    ):
        return None
    return sampler.finish()


def _snapshot_candidate(candidate: Candidate, destination: Path | None) -> Candidate:
    """Capture samples, a full hash, and parser bytes from one stream."""
    max_chars = ADMISSION_SAMPLE_MAX_CHARS
    with candidate.path.open('rb') as stream:
        snapshot = destination.open('xb') if destination is not None else None
        try:
            captured_candidate = _snapshot_candidate_stream(
                candidate,
                stream,
                snapshot,
                max_chars=max_chars,
            )
        finally:
            if snapshot is not None:
                snapshot.close()
    return captured_candidate


def _snapshot_candidate_stream(
    candidate: Candidate,
    stream,
    snapshot,
    *,
    max_chars: int,
) -> Candidate:
    """Read one already-open candidate stream exactly once."""
    before = os.fstat(stream.fileno())
    size = before.st_size
    jsonl_sampler = (
        _JsonlAdmissionSampler(size, max_chars)
        if candidate.path.suffix.lower() in _JSONL_SUFFIXES
        else None
    )
    ranges: dict[str, tuple[int, int]] = {
        'sniff': (0, min(size, SNIFF_SAMPLE_BYTES)),
    }
    if jsonl_sampler is None:
        if size <= max_chars:
            ranges['admission_head'] = (0, min(size, max_chars))
        else:
            head_chars = max_chars // 2
            win_chars = max_chars // 4
            ranges.update({
                'admission_head': (0, min(size, head_chars)),
                'admission_mid': (size // 2, min(size, size // 2 + win_chars)),
                'admission_late': (
                    (size * 3) // 4,
                    min(size, (size * 3) // 4 + win_chars),
                ),
            })
    captured = {name: bytearray() for name in ranges}
    digest = hashlib.sha256()
    position = 0
    while block := stream.read(1024 * 1024):
        digest.update(block)
        if jsonl_sampler is not None:
            jsonl_sampler.feed(block)
        if snapshot is not None:
            snapshot.write(block)
        block_end = position + len(block)
        for name, (start, end) in ranges.items():
            overlap_start = max(start, position)
            overlap_end = min(end, block_end)
            if overlap_start < overlap_end:
                captured[name].extend(
                    block[overlap_start - position:overlap_end - position]
                )
        position = block_end
    after = os.fstat(stream.fileno())
    if (
        position != size
        or after.st_size != before.st_size
        or after.st_mtime_ns != before.st_mtime_ns
    ):
        raise OSError('candidate changed while admission snapshot was being captured')

    def _decode(name: str) -> str:
        return bytes(captured.get(name, b'')).decode('utf-8', errors='replace')

    sniff_sample = _decode('sniff')
    if jsonl_sampler is not None:
        admission_sample = jsonl_sampler.finish()
    elif size <= max_chars:
        admission_sample = _decode('admission_head')[:max_chars]
    else:
        windows = [
            sample
            for sample in (
                _decode('admission_head'),
                _decode('admission_mid'),
                _decode('admission_late'),
            )
            if sample
        ]
        admission_sample = '\n[...]\n'.join(windows)[:max_chars]
    return replace(
        candidate,
        size_bytes=size,
        snapshot_sha256=digest.hexdigest(),
        snapshot_sniff_sample=sniff_sample,
        snapshot_admission_sample=admission_sample,
    )


def _snapshot_admission_inputs(
    root: Path,
    candidates: Sequence[Candidate],
    *,
    capture_content_snapshot: bool,
) -> tuple[
    list[Candidate],
    DiscoveryInventory,
    list[tuple[bool, str]],
    DiscoveryContentSnapshotStore | None,
]:
    """Freeze the exact bytes used by admission and their inventory receipt."""
    snapshots: list[Candidate] = []
    fingerprints: list[CandidateFingerprint] = []
    content_store = (
        DiscoveryContentSnapshotStore()
        if capture_content_snapshot
        else None
    )
    complete = True
    error: str | None = None
    for candidate in candidates:
        destination = (
            content_store.destination_for(candidate.rel_path)
            if content_store is not None
            else None
        )
        try:
            snapshot = _snapshot_candidate(candidate, destination)
        except OSError as exc:
            if destination is not None:
                destination.unlink(missing_ok=True)
            complete = False
            error = error or type(exc).__name__
            snapshot = replace(candidate, snapshot_failed=True)
        else:
            if content_store is not None and destination is not None:
                content_store.register(
                    candidate.rel_path,
                    destination,
                    snapshot.snapshot_sha256,
                    original_path=candidate.path,
                )
        snapshots.append(snapshot)
        if snapshot.snapshot_sha256 is not None:
            fingerprints.append(CandidateFingerprint(
                rel_path=snapshot.rel_path,
                sha256=snapshot.snapshot_sha256,
            ))

    ignore_path = usable_path(root / '.daecoreignore')
    try:
        ignore_bytes = ignore_path.read_bytes() if ignore_path.is_file() else None
    except OSError as exc:
        complete = False
        error = error or type(exc).__name__
        ignore_bytes = None
    ignore_sha256 = (
        hashlib.sha256(ignore_bytes).hexdigest()
        if ignore_bytes is not None
        else None
    )
    ignore_rules = (
        _compile_ignore(ignore_bytes.decode('utf-8'))
        if ignore_bytes is not None
        else []
    )
    inventory = DiscoveryInventory(
        candidates=tuple(sorted(fingerprints, key=lambda item: item.rel_path)),
        ignore_sha256=ignore_sha256,
        complete=complete,
        error=error,
    )
    return snapshots, inventory, ignore_rules, content_store



# Shared reason prefixes keep sniff construction and Stage-1 routing aligned.
_JSONL_SHAPE_REASON_PREFIX: str = 'json-per-line shape'
_DUMP_REASON_JSON_DENSITY_PREFIX: str = 'json-per-line density'
_DUMP_REASON_UNIFORMITY_PREFIX: str = 'line-length uniformity'


def _is_data_dump(sample: str, *, eligible_jsonl: bool = False) -> tuple[bool, str]:
    """Heuristic: does `sample` read as a machine-emitted data dump?

    JSON-object density identifies record shape. For an eligible JSONL source,
    that shape routes to Stage 2 and deliberately bypasses the line-uniformity
    rejection: valid, similarly-sized Q&A records are not junk evidence. The
    same bytes under another suffix remain a structural dump signal.

    The independent dump signal is:
      - line-length uniformity: most non-empty, NON-TABLE lines share a
        near-identical length (CSV, fixed-width, or repetitive log lines).
        Markdown-table rows (a stripped line starting with `|`) are EXEMPT
        from this ratio's numerator AND denominator: an aligned
        table (`| col | col |` with padded columns) reads as uniform-length
        to a naive bucket count, but it is prose structure (a compat matrix,
        a reference table), not a machine dump. A file that is mostly table
        rows therefore abstains on this signal (too few non-table lines to
        judge) rather than false-rejecting the table.

    Returns (is_dump, reason). An eligible JSONL shape also returns False, with
    a distinct reason consumed by Stage 1. Abstains below SNIFF_MIN_LINES.
    """
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if len(lines) < SNIFF_MIN_LINES:
        return False, 'too few lines to sniff'

    # json-per-line density (over ALL lines -- table rows never parse as a
    # JSON object, so this signal needs no table exemption).
    json_obj_lines = 0
    for ln in lines:
        s = ln.strip()
        if not (s.startswith('{') and s.endswith('}')):
            continue
        try:
            if isinstance(json.loads(s), dict):
                json_obj_lines += 1
        except (ValueError, TypeError, RecursionError):
            pass
    json_ratio = json_obj_lines / len(lines)
    if json_ratio >= JSONL_DENSITY_SHAPE_RATIO:
        prefix = (
            _JSONL_SHAPE_REASON_PREFIX
            if eligible_jsonl
            else _DUMP_REASON_JSON_DENSITY_PREFIX
        )
        is_dump = not eligible_jsonl
        return is_dump, (
            f'{prefix} {json_ratio:.0%} >= '
            f'{JSONL_DENSITY_SHAPE_RATIO:.0%}'
        )

    # line-length uniformity: bucket lengths and find the dominant bucket,
    # over non-table lines only (see the table-exemption note above).
    non_table_lines = [ln for ln in lines if not ln.strip().startswith('|')]
    if len(non_table_lines) >= SNIFF_MIN_LINES:
        buckets: dict[int, int] = {}
        for ln in non_table_lines:
            b = len(ln) // LINE_LENGTH_BUCKET
            buckets[b] = buckets.get(b, 0) + 1
        dominant = max(buckets.values())
        uniformity = dominant / len(non_table_lines)
        if uniformity >= LINE_UNIFORMITY_REJECT_RATIO:
            return True, (
                f'{_DUMP_REASON_UNIFORMITY_PREFIX} {uniformity:.0%} >= '
                f'{LINE_UNIFORMITY_REJECT_RATIO:.0%}'
            )

    return False, 'prose-shaped'


def _under_knowledge_root(rel_path: str) -> bool:
    """True if any path segment (except the basename) is a knowledge root."""
    parts = Path(rel_path).parts
    return any(seg.lower() in KNOWLEDGE_ROOT_SEGMENTS for seg in parts[:-1])


def stage1_classify(
    candidate: Candidate,
    ignore_rules: list[tuple[bool, str]] = (),
) -> FileVerdict:
    """Stage-1 verdict for one walker candidate (no model).

    The walker already applied dir/ext excludes (DEFAULT_SKIP_DIRS, including
    eval/ tests/ fixtures/) and the suffix allow-list, so every candidate
    reaching here is an indexable-extension file outside the excluded paths.
    Stage-1 adds, in order: the `.daecoreignore` operator exclude (checked FIRST
    so an operator can ignore a path even under a knowledge root), the data-dump
    sniff, and the knowledge-root ADMIT shortcut.
    """
    rel = candidate.rel_path

    if ignore_rules and _is_ignored(rel, list(ignore_rules)):
        return FileVerdict(rel, 'reject', 'stage1', 'matched .daecoreignore')

    sample = (
        None
        if candidate.snapshot_failed
        else (
            candidate.snapshot_sniff_sample
            if candidate.snapshot_sha256 is not None
            else _read_sample(candidate.path, SNIFF_SAMPLE_BYTES)
        )
    )
    if sample is None:
        # Unreadable now (race / permissions): fail-open to UNSURE, let the
        # prototype gate (or the fail-open path) decide rather than silently drop.
        return FileVerdict(rel, 'unsure', 'stage1', 'sample unreadable')

    eligible_jsonl = Path(rel).suffix.lower() in _JSONL_SUFFIXES
    is_dump, dump_reason = _is_data_dump(sample, eligible_jsonl=eligible_jsonl)
    if dump_reason.startswith(_JSONL_SHAPE_REASON_PREFIX):
        return FileVerdict(
            rel,
            'unsure',
            'stage1',
            f'structured JSONL requires semantic review: {dump_reason}',
        )
    if is_dump:
        # Similar line lengths are not sufficient evidence to reject Markdown:
        # aligned policy clauses and prose can have the same shape as a dump.
        # Knowledge-root files receive the same protection for every eligible
        # suffix. Other uniform plain-text files remain confident rejects.
        if dump_reason.startswith(_DUMP_REASON_UNIFORMITY_PREFIX) and (
            Path(rel).suffix.lower() == '.md' or _under_knowledge_root(rel)
        ):
            return FileVerdict(
                rel, 'unsure', 'stage1',
                f'uniformity signal requires semantic review: {dump_reason}',
            )
        return FileVerdict(rel, 'reject', 'stage1', f'data dump: {dump_reason}')

    if _under_knowledge_root(rel):
        return FileVerdict(rel, 'admit', 'stage1', 'prose under a knowledge root')

    # Prose-shaped but outside a recognised knowledge root (e.g. a root-level
    # NOTES.md, or a stray .txt). Plausible knowledge -- defer to Stage-2.
    return FileVerdict(rel, 'unsure', 'stage1', 'prose, no knowledge-root signal')


# ---------------------------------------------------------------------------
# Stage-2: two-class in-wheel prototype scorer (embedding gate)
# ---------------------------------------------------------------------------

EmbedFn = Callable[[list[str]], list]

# Sentinel embedder fingerprint for when the caller supplies none. The indexer
# wire that threads the real embedder model-id through `classify_workspace` is a
# follow-up; until then the fingerprint is untrusted, so `stage2_admit_unsure`
# pairs this sentinel with an EPHEMERAL vector cache -- a guessed-key prototype
# vector must never persist to (or be read back from) the shared home cache,
# where a stale/foreign entry would silently corrupt every workspace's Stage-2.
_UNVERIFIED_EMBEDDER_FP = 'unverified-embedder'


def _read_admission_sample(path: Path) -> str | None:
    """Assemble the Stage-2 admission embed sample: the document HEAD plus up to
    two INTERIOR windows, concatenated and capped at ADMISSION_SAMPLE_MAX_CHARS
    (the ~512-token admission budget; see the constant's WHY comment above).

    JSONL uses complete object records around the same three regions, flattened
    to bounded field/value text. It never embeds a fragment cut from the middle
    of a record.

    None on an IO error -- the caller substitutes '' so a transiently unreadable
    file rides the uncertain/admit path rather than being dropped (fail-open).

    A small file (<= the char budget) is returned head-only (interior windows
    would just re-read the head). A larger file is sampled at the head (half the
    budget, the most signal-dense region) plus ~mid-file and ~three-quarters
    through (a quarter each), so a TOC / license-banner head cannot dominate the
    file-level vector -- the whole point of interior windows.
    """
    max_chars = ADMISSION_SAMPLE_MAX_CHARS
    if path.suffix.lower() in _JSONL_SUFFIXES:
        return _read_jsonl_admission_sample(path, max_chars)
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size <= max_chars:
        head = _read_sample(path, max_chars)
        return None if head is None else head[:max_chars]

    head_chars = max_chars // 2
    win_chars = max_chars // 4
    head = _read_sample(path, head_chars)
    if head is None:
        return None
    windows = [head]
    for win_offset in (size // 2, (size * 3) // 4):
        w = _read_sample(path, win_chars, offset=win_offset)
        if w:
            windows.append(w)
    return '\n[...]\n'.join(windows)[:max_chars]


def _score_prototypes(
    unsure_candidates: list[Candidate],
    embed_fn: EmbedFn,
    embedder_fingerprint: str,
    cache_dir: Path | None,
) -> tuple[list[FileVerdict], list[FileVerdict]]:
    """Score every UNSURE file's sample against the in-wheel prototypes and band
    it. Returns (all_verdicts, flagged) where `flagged` is the uncertain-band
    admits (admitted, but surfaced for operator review). Lets an `embed_fn`
    exception propagate -- `classify_workspace` owns the fail-open catch.

    A candidate whose admission sample is unreadable (`None`, an IO race)
    or empty/whitespace-only never reaches the embedder at all -- it is
    routed straight to admit+flag. A '' (or blank) embedding is not a real
    signal; scoring it against the prototypes could land in ANY band by
    geometric accident, INCLUDING confident-exclude, which would silently
    drop a file for a transient read failure rather than failing open.
    """
    verdicts: list[FileVerdict] = []
    flagged: list[FileVerdict] = []

    scoreable: list[Candidate] = []
    samples: list[str] = []
    for c in unsure_candidates:
        sample = (
            None
            if c.snapshot_failed
            else (
                c.snapshot_admission_sample
                if c.snapshot_sha256 is not None
                else _read_admission_sample(c.path)
            )
        )
        if sample is None or not sample.strip():
            v = FileVerdict(
                c.rel_path, 'admit', 'stage2',
                'fail-open: Stage-2 admission sample unreadable/empty -- '
                'admit+flag without embedding',
            )
            verdicts.append(v)
            flagged.append(v)
        else:
            scoreable.append(c)
            samples.append(sample)

    if scoreable:
        scorer = ProtoScorer(
            embed_fn=embed_fn,
            embedder_fingerprint=embedder_fingerprint,
            mode='nearest',
            cache_dir=cache_dir,
        )
        scores = scorer.score_batch(samples)   # one batched embed; may raise
        for c, s in zip(scoreable, scores, strict=True):
            if s.band == 'admit':
                v = FileVerdict(
                    c.rel_path, 'admit', 'stage2',
                    f'prototype margin {s.margin:.3f} >= admit_hi {ADMIT_HI:.2f}',
                    confidence=s.margin,
                )
            elif s.band == 'exclude':
                v = FileVerdict(
                    c.rel_path, 'reject', 'stage2',
                    f'prototype margin {s.margin:.3f} <= excl_lo {EXCL_LO:.2f}',
                    confidence=s.margin,
                )
            else:  # uncertain -> admit + FLAG (fail-open)
                v = FileVerdict(
                    c.rel_path, 'admit', 'stage2',
                    f'uncertain: prototype margin {s.margin:.3f} in '
                    f'(excl_lo {EXCL_LO:.2f}, admit_hi {ADMIT_HI:.2f}) -> fail-open admit+flag',
                    confidence=s.margin,
                )
                flagged.append(v)
            verdicts.append(v)

    return verdicts, flagged


def stage2_admit_unsure(
    unsure_candidates: list[Candidate],
    embed_fn: EmbedFn,
    *,
    embedder_fingerprint: str | None = None,
) -> tuple[list[FileVerdict], list[FileVerdict]]:
    """Score each Stage-1-UNSURE file against the two-class in-wheel prototype
    set (`ProtoScorer`, nearest-exemplar) and band it three ways:

      - margin >= ADMIT_HI  -> admit     (confident knowledge)
      - margin <= EXCL_LO   -> reject     (confident junk -- the ONLY sanctioned
                                           drop)
      - between             -> uncertain -> admit + FLAG (fail-open --
                                           an uncertain file is admitted, never
                                           silently dropped)

    Returns (all_verdicts, flagged). NO cold-start branch: the prototype set
    ships in-wheel and is always present, so there is never a too-few-docs
    fallback. An `embed_fn` exception propagates to `classify_workspace`'s
    fail-open catch (mirroring `ProtoScorer`, which also does not swallow it).

    `embedder_fingerprint` keys the prototype-vector cache. When None (the
    current indexer reality -- threading the real embedder model-id is a
    follow-up), the vectors are cached in an EPHEMERAL per-call dir instead of
    the shared home cache: a guessed key must not persist, or a fake-embedder
    test run (or one workspace's vectors) could poison another's Stage-2. The
    in-memory embed-once-per-pass property is preserved either way.
    """
    if not unsure_candidates:
        return [], []
    if embedder_fingerprint is None:
        with tempfile.TemporaryDirectory(prefix='daecore-protocache-') as tmp:
            return _score_prototypes(
                unsure_candidates, embed_fn, _UNVERIFIED_EMBEDDER_FP, Path(tmp),
            )
    return _score_prototypes(
        unsure_candidates, embed_fn, embedder_fingerprint, None,
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _stamp_discovery(verdict: FileVerdict) -> FileVerdict:
    """Stamp discovery provenance on an admitted file."""

    return replace(verdict, discovered_by='cascade')


def classify_workspace(
    root: Path,
    *,
    embed_fn: EmbedFn | None = None,
    extra_skip_dirs: tuple[str, ...] = (),
    embedder_fingerprint: str | None = None,
    capture_content_snapshot: bool = False,
) -> AdmissionReport:
    """Run the full cascade over `root`, returning an operator-reviewable report.

    `embed_fn` is the index-time-loaded embedder's `.embed`-style callable. When
    None (or no UNSURE files survive Stage-1), Stage-2 is skipped and every
    UNSURE file is admitted via fail-open -- admission never depends on a model
    being available (a doc must never be dropped because the embedder failed to
    load).

    `embedder_fingerprint` (optional) identifies the embedder for the Stage-2
    prototype-vector cache; when None (the current indexer reality) Stage-2
    caches vectors ephemerally rather than under a guessed key in the shared
    home cache (see `stage2_admit_unsure`).

    `capture_content_snapshot` is reserved for authoritative build resolves.
    It writes every walker candidate to a short-lived disk store so parsing and
    source-derived facet planning consume the exact bytes admission hashed.
    Read-only discovery and daemon/watcher resolves leave it False and retain
    no corpus copy.
    """
    root = resolved_logical_path(root)
    candidates, walker_excluded, traversal = discover_candidates_with_report(
        root, extra_skip_dirs=extra_skip_dirs,
    )
    (
        candidates,
        discovery_inventory,
        ignore_rules,
        content_snapshot_store,
    ) = _snapshot_admission_inputs(
        root,
        candidates,
        capture_content_snapshot=capture_content_snapshot,
    )
    discovery_inventory = replace(
        discovery_inventory,
        complete=discovery_inventory.complete and traversal.complete,
        error=discovery_inventory.error or traversal.error,
        directories_seen=traversal.directories_seen,
        files_seen=traversal.files_seen,
    )
    by_path: dict[str, Candidate] = {c.rel_path: c for c in candidates}
    stage1 = [stage1_classify(c, ignore_rules) for c in candidates]

    admitted: list[FileVerdict] = [v for v in stage1 if v.verdict == 'admit']
    rejected: list[FileVerdict] = [v for v in stage1 if v.verdict == 'reject']
    unsure1 = [v for v in stage1 if v.verdict == 'unsure']

    unsure_cands = [by_path[v.rel_path] for v in unsure1]

    # Fail-open admits (no embedder / embed exception) + uncertain-band admits
    # are surfaced in the report's `unsure` tuple for operator review.
    flagged_paths: set[str] = set()

    if not unsure_cands:
        stage2_verdicts: list[FileVerdict] = []
    elif embed_fn is None:
        # FAIL-OPEN #1: no embedder -> admit every unsure file. A doc is never
        # dropped for lack of a model.
        stage2_verdicts = [
            FileVerdict(
                c.rel_path, 'admit', 'fail-open',
                'fail-open: no embedder available for the prototype gate',
            )
            for c in unsure_cands
        ]
        flagged_paths.update(c.rel_path for c in unsure_cands)
    else:
        try:
            stage2_verdicts, flagged = stage2_admit_unsure(
                unsure_cands, embed_fn, embedder_fingerprint=embedder_fingerprint,
            )
        except Exception as exc:  # noqa: BLE001
            # FAIL-OPEN #2: the embedder failed to load / embed -> admit every
            # unsure file rather than drop a real doc because a model was down.
            stage2_verdicts = [
                FileVerdict(
                    c.rel_path, 'admit', 'fail-open',
                    f'fail-open: prototype gate unavailable ({type(exc).__name__})',
                )
                for c in unsure_cands
            ]
            flagged_paths.update(c.rel_path for c in unsure_cands)
        else:
            # The shipped cascade ends at Stage-2: an uncertain (flagged) file
            # is admitted for review and that IS its final band. A Stage-3
            # comprehension-classifier corroboration was evaluated here and
            # removed -- its facets score content TYPE (mechanism, decision,
            # procedure, ...), not the authored-prose-vs-generated-code
            # PROVENANCE it needed: `mechanism` reads generated/vendored code as
            # knowledge almost as readily as real docs, so it unflagged junk as
            # often as knowledge. Revive only with a real provenance signal.
            flagged_paths.update(v.rel_path for v in flagged)

    for v in stage2_verdicts:
        if v.verdict == 'admit':
            admitted.append(v)
        else:
            rejected.append(v)

    admitted = [_stamp_discovery(verdict) for verdict in admitted]

    admitted.sort(key=lambda v: v.rel_path)
    rejected.sort(key=lambda v: v.rel_path)

    flagged_report = tuple(v for v in admitted if v.rel_path in flagged_paths)
    return AdmissionReport(
        root=root,
        admitted=tuple(admitted),
        rejected=tuple(rejected),
        unsure=flagged_report,
        walker_excluded=tuple(walker_excluded),
        discovery_inventory=discovery_inventory,
        content_snapshot_store=content_snapshot_store,
        prototype_fingerprint=prototype_fingerprint(embedder_fingerprint),
        embedder_fingerprint=embedder_fingerprint,
    )


# ---------------------------------------------------------------------------
# Synthetic-config builder (replaces the emit_toml -> tomllib.loads roundtrip)
# ---------------------------------------------------------------------------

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


def _cap_source_name(name: str, *, salt: str = '') -> str:
    """Cap `name` to `_MAX_SOURCE_NAME_LEN`, hash-suffixing on overflow.

    A short name is returned unchanged (the load-bearing clean facet names
    `decisions`/`rules`/`design`/`docs`, all <= 9 chars, are never touched, so
    the indexer's source-name facet tier still fires). A long name keeps a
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

    A directory literally named `decisions` / `rules` / `design` keeps that
    name so the indexer's source-name facet tier (FACET_SOURCE_CONTENT_TYPE)
    and the trap-log suppression still fire for a zero-config operator. Other
    dirs get a path-joined, underscore-separated, lowercased identifier, capped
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
    return _cap_source_name(cleaned or _NAME_SANITIZE_FALLBACK)


def build_config_data(report: AdmissionReport) -> dict:
    """Turn an AdmissionReport into a `_build_config`-ready `data` dict.

    One `[[sources]]` per admitted (directory, extension) pair: `path=<dir>`,
    `glob='*.<ext>'` (non-recursive; the auto parser shape-detects per file),
    plus `exclude_globs` that pin the resolved set to exactly the admitted
    files. The set identity that makes this exact:

        glob('*.<ext>', dir) == admitted ∪ rejected ∪ walker_excluded   (for that dir+ext)

    -- the walker saw every file of that extension in `dir`; each became either
    a candidate (admit/reject in the cascade) or a FILE-LEVEL walker exclusion
    (empty file, oversize CHANGELOG.md). `expand_paths` does NOT honor the
    walker's skip-dirs, so the source's own glob would re-discover the rejected
    AND the file-level-excluded files. Excluding BOTH closes the leak that would
    otherwise silently re-admit, e.g., a >100 KB CHANGELOG.md the walker
    deliberately dropped. (Directory-level skip-dirs live in pruned subtrees a
    NON-recursive glob never reaches, so they need no exclude.)

    A `.md` group keeps the clean `decisions`/`rules`/`design` source name (so
    the indexer's source-name facet tier fires); other extensions in the same
    dir collision-break to `<name>_2` -- vanishingly rare for facet dirs.

    Returns an empty `sources` list when nothing was admitted -- a toml-less
    workspace with no knowledge docs contributes zero chunks (the build core
    tolerates an empty source list), never an autodetect crash.
    """
    import glob as _glob

    def _ext(rel_path: str) -> str:
        return Path(rel_path).suffix.lower()

    def _dir(rel_path: str) -> str:
        return Path(rel_path).parent.as_posix()

    # Group admitted files by (dir, ext); track rejected + walker-excluded by the
    # same key so each source's exclude_globs cover only files its OWN glob hits.
    admit_by: dict[tuple[str, str], list[str]] = {}
    drop_by: dict[tuple[str, str], list[str]] = {}
    for v in report.admitted:
        admit_by.setdefault((_dir(v.rel_path), _ext(v.rel_path)), []).append(v.rel_path)
    for v in report.rejected:
        drop_by.setdefault((_dir(v.rel_path), _ext(v.rel_path)), []).append(v.rel_path)
    for ex in report.walker_excluded:
        drop_by.setdefault((_dir(ex.rel_path), _ext(ex.rel_path)), []).append(ex.rel_path)

    sources: list[dict] = []
    used_names: set[str] = set()
    # `.md` first so a facet dir's markdown wins the clean (un-suffixed) name.
    for rel_dir, ext in sorted(admit_by, key=lambda k: (k[0], k[1] != '.md', k[1])):
        name = _source_name_for_dir(rel_dir)
        base = name
        n = 2
        # The collision suffix `_N` can push an at-cap base back over 32 chars;
        # re-cap each candidate (salted with `N` so the re-cap stays distinct
        # from the base hash) so the final unique name still satisfies the
        # loader regex -- otherwise a deep dir with two admitted extensions
        # would overflow on the second source and silently zero the workspace.
        while name in used_names:
            name = _cap_source_name(f'{base}_{n}', salt=str(n))
            n += 1
        used_names.add(name)

        path = '.' if rel_dir in ('.', '') else rel_dir
        glob_pat = f'*{ext}' if ext else '*'
        # fnmatch-escape rejected/excluded paths so a literal '[' in a filename
        # can't turn an exclude into a character-class pattern that mis-matches.
        exclude_globs = sorted(_glob.escape(p) for p in drop_by.get((rel_dir, ext), []))
        src: dict = {
            'name': name,
            'path': path,
            'glob': glob_pat,
            'recursive': False,
        }
        if exclude_globs:
            src['exclude_globs'] = exclude_globs
        sources.append(src)

    return {'schema_version': CONFIG_SCHEMA_VERSION, 'sources': sources}
