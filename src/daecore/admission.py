"""Corpus admission cascade: knowledge-vs-junk gate for convention discovery.

Replaces the legacy `init --auto` parser-shape inference probe. The job here
is the opposite of shape detection: decide whether a walker-discovered file is
*knowledge worth indexing* (operator prose in a canonical knowledge root) or
*junk* (a telemetry dump, a fixture, a build artifact that slipped the walker).

Two stages, cheapest first:

  Stage-1 (pure-Python, no model): path / extension rules + a data-dump sniff
    (size + line-length uniformity + json-per-line density). Verdict per file:
      ADMIT   -- confidently prose in a knowledge root
      REJECT  -- excluded path/ext, or a structural data dump
      UNSURE  -- neither confidently prose nor confidently junk

  Stage-2 (embedding gate, UNSURE files only): a one-class knowledge centroid
    built from THIS workspace's own Stage-1-ADMIT documents (self-calibrating;
    no shipped fixtures, no training). An UNSURE file is admitted iff its
    sample embedding's cosine to the centroid clears a recall-biased threshold
    -- the gate over-admits rather than drop a real doc (a silently-excluded
    doc poisons all downstream recall, an over-admitted one is merely noise).

Design invariants (RFC document-admission.md S4):
  - FAIL-OPEN: an uncertain file is admitted, never silently dropped.
  - COLD-START SAFE: too few ADMIT docs for a stable centroid -> admit every
    UNSURE file (skip Stage-2 entirely), never reject on an empty centroid.
  - OPERATOR-REVIEWABLE: every verdict carries a reason + the stage that
    decided it (see `AdmissionReport`).

Path-rejecting knowledge-shaped fixtures (under eval/ tests/ fixtures/) happens
in the walker's DEFAULT_SKIP_DIRS, BEFORE Stage-1 ever sees them -- that is the
documented closure of the separation probe's only blind spot (a fixture that is
byte-identical to a real lesson log would otherwise clear the centroid gate).

The Stage-2 cosine threshold and the data-dump sniff cutoffs are PROVISIONAL
flagged parameters -- tuned later against the discovery-quality eval, not a
build gate. They live as module constants so a calibration pass moves one number.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from daecore.auto_init.walker import Candidate, ExcludedPath, discover_candidates
from daecore.config.schema import CONFIG_SCHEMA_VERSION

Verdict = Literal['admit', 'reject', 'unsure']

# --- Stage-1 data-dump sniff parameters (PROVISIONAL, flagged) -------------
#
# These cutoffs separate operator prose from a machine-emitted data dump. They
# are intentionally conservative: a borderline file lands UNSURE and is decided
# by the embedding gate, not REJECTED here. Tuned later against the eval corpus.

# A file is sampled (not fully read) for the sniff -- a dump reveals its shape
# in the first window, and reading a 50 MB log to classify it is wasteful.
SNIFF_SAMPLE_BYTES: int = 64_000

# Fraction of non-empty lines that must share a near-identical length for the
# file to read as machine-generated (telemetry / CSV / fixed-width dump). Real
# prose has high line-length variance; a dump is monotonous.
LINE_UNIFORMITY_REJECT_RATIO: float = 0.90

# Fraction of non-empty lines that must each parse as a standalone JSON object
# for the file to read as a JSONL data dump (NOT a prose `.jsonl` of, say,
# golden Q&A -- those have few lines or non-object values).
JSONL_DENSITY_REJECT_RATIO: float = 0.80

# Below this many non-empty lines the sniff abstains (too little signal to call
# uniformity): a 3-line file is UNSURE, decided by the embedding gate.
SNIFF_MIN_LINES: int = 8

# A line-length bucket width: two lines whose lengths fall in the same
# `LINE_LENGTH_BUCKET`-wide bucket count as "the same length". Tolerates the
# minor jitter a real dump still has (timestamps of varying ms precision).
LINE_LENGTH_BUCKET: int = 4

# --- Stage-2 centroid parameters (PROVISIONAL, flagged) --------------------

# Bytes sampled from each file for its admission embedding. Admission is a
# file-level decision on a HEAD sample (RFC S3) -- not the per-chunk vectors,
# which are produced later over admitted files. One sample-embed per UNSURE
# file is the only extra model cost the cascade adds.
EMBED_SAMPLE_BYTES: int = 8_000

# Recall-biased cosine floor. An UNSURE file whose sample embedding is at least
# this similar to the knowledge centroid is admitted. Deliberately LOW: the gate
# exists to catch the rare confident-junk file the sniff missed, not to be a
# tight relevance filter. Over-admit borderline; never drop a real doc.
CENTROID_COSINE_ADMIT_THRESHOLD: float = 0.35

# Minimum count of Stage-1-ADMIT docs before a centroid is trusted. Below this
# the centroid is unstable (one outlier dominates the mean) -> cold-start
# fail-open: admit every UNSURE file, run no embedding gate at all.
CENTROID_MIN_ADMIT_DOCS: int = 3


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
    """One file's admission decision, carrying its reason for the report."""
    rel_path: str                 # POSIX, repo-root-relative
    verdict: Verdict
    stage: Literal['stage1', 'stage2', 'cold-start']
    reason: str
    confidence: float | None = None   # Stage-2 cosine, when an embed decided


@dataclass(frozen=True)
class AdmissionReport:
    """Operator-reviewable outcome of an admission pass (RFC S4)."""
    root: Path
    admitted: tuple[FileVerdict, ...]
    rejected: tuple[FileVerdict, ...]
    unsure: tuple[FileVerdict, ...]   # admitted-via-fail-open, kept for visibility
    walker_excluded: tuple[ExcludedPath, ...] = ()

    @property
    def admitted_paths(self) -> tuple[str, ...]:
        return tuple(v.rel_path for v in self.admitted)

    def format_report(self) -> str:
        """Human-readable admit/reject/unsure summary with per-file reasons."""
        lines: list[str] = []
        lines.append(f'daecore admission (root: {self.root})')
        lines.append(
            f'  admitted={len(self.admitted)} '
            f'rejected={len(self.rejected)} '
            f'walker-excluded={len(self.walker_excluded)}'
        )
        if self.admitted:
            lines.append('  ADMITTED:')
            for v in self.admitted:
                conf = f' (cos={v.confidence:.2f})' if v.confidence is not None else ''
                lines.append(f'    + {v.rel_path}  [{v.stage}] {v.reason}{conf}')
        if self.rejected:
            lines.append('  REJECTED:')
            for v in self.rejected:
                lines.append(f'    - {v.rel_path}  [{v.stage}] {v.reason}')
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
    """Last-match-wins evaluation of compiled ignore rules against `rel_path`."""
    ignored = False
    for negated, glob in rules:
        if fnmatch.fnmatch(rel_path, glob):
            ignored = not negated
    return ignored


def load_ignore_rules(root: Path) -> list[tuple[bool, str]]:
    """Read + compile `<root>/.daecoreignore`. Empty list when absent/unreadable."""
    path = root / IGNORE_FILENAME
    try:
        text = path.read_text(encoding='utf-8')
    except OSError:
        return []
    return _compile_ignore(text)


# ---------------------------------------------------------------------------
# Stage-1: pure-Python path / extension / data-dump sniff
# ---------------------------------------------------------------------------

def _read_sample(path: Path, n_bytes: int) -> str | None:
    """Read up to `n_bytes` of `path` as UTF-8 (errors replaced). None on IO error."""
    try:
        with open(path, 'rb') as f:
            raw = f.read(n_bytes)
    except OSError:
        return None
    return raw.decode('utf-8', errors='replace')


def _is_data_dump(sample: str) -> tuple[bool, str]:
    """Heuristic: does `sample` read as a machine-emitted data dump?

    Two independent signals, either sufficient:
      - json-per-line density: most non-empty lines parse as a JSON object
        (a JSONL telemetry / event log).
      - line-length uniformity: most non-empty lines share a near-identical
        length (CSV, fixed-width, or repetitive log lines).

    Returns (is_dump, reason). Abstains (False) below SNIFF_MIN_LINES -- too
    little signal to distinguish a dump from a short prose note.
    """
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if len(lines) < SNIFF_MIN_LINES:
        return False, 'too few lines to sniff'

    # json-per-line density.
    json_obj_lines = 0
    for ln in lines:
        s = ln.strip()
        if not (s.startswith('{') and s.endswith('}')):
            continue
        try:
            if isinstance(json.loads(s), dict):
                json_obj_lines += 1
        except (ValueError, TypeError):
            pass
    json_ratio = json_obj_lines / len(lines)
    if json_ratio >= JSONL_DENSITY_REJECT_RATIO:
        return True, f'json-per-line density {json_ratio:.0%} >= {JSONL_DENSITY_REJECT_RATIO:.0%}'

    # line-length uniformity: bucket lengths and find the dominant bucket.
    buckets: dict[int, int] = {}
    for ln in lines:
        b = len(ln) // LINE_LENGTH_BUCKET
        buckets[b] = buckets.get(b, 0) + 1
    dominant = max(buckets.values())
    uniformity = dominant / len(lines)
    if uniformity >= LINE_UNIFORMITY_REJECT_RATIO:
        return True, f'line-length uniformity {uniformity:.0%} >= {LINE_UNIFORMITY_REJECT_RATIO:.0%}'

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

    sample = _read_sample(candidate.path, SNIFF_SAMPLE_BYTES)
    if sample is None:
        # Unreadable now (race / permissions): fail-open to UNSURE, let the
        # embed gate (or cold-start fail-open) decide rather than silently drop.
        return FileVerdict(rel, 'unsure', 'stage1', 'sample unreadable')

    is_dump, dump_reason = _is_data_dump(sample)
    if is_dump:
        return FileVerdict(rel, 'reject', 'stage1', f'data dump: {dump_reason}')

    if _under_knowledge_root(rel):
        return FileVerdict(rel, 'admit', 'stage1', 'prose under a knowledge root')

    # Prose-shaped but outside a recognised knowledge root (e.g. a root-level
    # NOTES.md, or a stray .txt). Plausible knowledge -- defer to Stage-2.
    return FileVerdict(rel, 'unsure', 'stage1', 'prose, no knowledge-root signal')


# ---------------------------------------------------------------------------
# Stage-2: one-class knowledge centroid (embedding gate)
# ---------------------------------------------------------------------------

def _normalize(vec: list[float]) -> list[float] | None:
    """L2-normalize. None for a zero vector (degenerate; can't contribute)."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return None
    return [x / norm for x in vec]


def _centroid(vectors: list[list[float]]) -> list[float] | None:
    """Normalized mean of L2-normalized vectors. None if none are usable."""
    normed = [n for n in (_normalize(list(v)) for v in vectors) if n is not None]
    if not normed:
        return None
    dim = len(normed[0])
    acc = [0.0] * dim
    for v in normed:
        for i in range(dim):
            acc[i] += v[i]
    return _normalize(acc)


def _cosine(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two equal-length vectors (assumes finite)."""
    na = _normalize(a)
    nb = _normalize(b)
    if na is None or nb is None:
        return 0.0
    return sum(x * y for x, y in zip(na, nb, strict=True))


EmbedFn = Callable[[list[str]], list]


def stage2_admit_unsure(
    admit_candidates: list[Candidate],
    unsure_candidates: list[Candidate],
    embed_fn: EmbedFn,
) -> list[FileVerdict]:
    """Decide each UNSURE file against a one-class centroid of the ADMIT docs.

    `embed_fn(texts)` returns one vector per text (numpy arrays or lists --
    coerced to list[float] here). The centroid is the normalized mean of the
    Stage-1-ADMIT docs' sample embeddings.

    Fail-open contract:
      - cold-start (< CENTROID_MIN_ADMIT_DOCS confident ADMIT docs, or a
        degenerate/empty centroid) -> admit EVERY unsure file, run no embed gate.
      - an UNSURE file with cosine >= CENTROID_COSINE_ADMIT_THRESHOLD -> admit.
      - below threshold -> reject (the only path that drops a Stage-1-UNSURE
        file, and only when there IS a stable centroid to disagree with).
    """
    if not unsure_candidates:
        return []

    # Cold-start: too few ADMIT docs to trust a centroid -> admit all unsure.
    if len(admit_candidates) < CENTROID_MIN_ADMIT_DOCS:
        return [
            FileVerdict(
                c.rel_path, 'admit', 'cold-start',
                f'fail-open: only {len(admit_candidates)} admit-doc(s) '
                f'(< {CENTROID_MIN_ADMIT_DOCS}); no centroid',
            )
            for c in unsure_candidates
        ]

    admit_samples = [
        _read_sample(c.path, EMBED_SAMPLE_BYTES) or '' for c in admit_candidates
    ]
    centroid = _centroid([list(v) for v in embed_fn(admit_samples)])
    if centroid is None:
        # Degenerate centroid (all-zero embeddings) -> fail-open.
        return [
            FileVerdict(
                c.rel_path, 'admit', 'cold-start',
                'fail-open: degenerate centroid',
            )
            for c in unsure_candidates
        ]

    unsure_samples = [
        _read_sample(c.path, EMBED_SAMPLE_BYTES) or '' for c in unsure_candidates
    ]
    unsure_vecs = [list(v) for v in embed_fn(unsure_samples)]

    out: list[FileVerdict] = []
    for c, vec in zip(unsure_candidates, unsure_vecs, strict=True):
        cos = _cosine(vec, centroid)
        if cos >= CENTROID_COSINE_ADMIT_THRESHOLD:
            out.append(FileVerdict(
                c.rel_path, 'admit', 'stage2',
                f'centroid cosine {cos:.2f} >= {CENTROID_COSINE_ADMIT_THRESHOLD:.2f}',
                confidence=cos,
            ))
        else:
            out.append(FileVerdict(
                c.rel_path, 'reject', 'stage2',
                f'centroid cosine {cos:.2f} < {CENTROID_COSINE_ADMIT_THRESHOLD:.2f}',
                confidence=cos,
            ))
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def classify_workspace(
    root: Path,
    *,
    embed_fn: EmbedFn | None = None,
    extra_skip_dirs: tuple[str, ...] = (),
) -> AdmissionReport:
    """Run the full cascade over `root`, returning an operator-reviewable report.

    `embed_fn` is the index-time-loaded embedder's `.embed`-style callable. When
    None (or no UNSURE files survive Stage-1), Stage-2 is skipped and every
    UNSURE file is admitted via fail-open -- admission never depends on a model
    being available (a doc must never be dropped because the embedder failed to
    load).
    """
    root = root.resolve()
    candidates, walker_excluded = discover_candidates(
        root, extra_skip_dirs=extra_skip_dirs,
    )

    ignore_rules = load_ignore_rules(root)
    by_path: dict[str, Candidate] = {c.rel_path: c for c in candidates}
    stage1 = [stage1_classify(c, ignore_rules) for c in candidates]

    admitted: list[FileVerdict] = [v for v in stage1 if v.verdict == 'admit']
    rejected: list[FileVerdict] = [v for v in stage1 if v.verdict == 'reject']
    unsure1 = [v for v in stage1 if v.verdict == 'unsure']

    admit_cands = [by_path[v.rel_path] for v in admitted]
    unsure_cands = [by_path[v.rel_path] for v in unsure1]

    if not unsure_cands:
        stage2_verdicts: list[FileVerdict] = []
    elif embed_fn is None:
        # No embedder available -> fail-open: admit every unsure file. A file is
        # never dropped for lack of a model.
        stage2_verdicts = [
            FileVerdict(
                c.rel_path, 'admit', 'cold-start',
                'fail-open: no embedder available for the centroid gate',
            )
            for c in unsure_cands
        ]
    else:
        try:
            stage2_verdicts = stage2_admit_unsure(admit_cands, unsure_cands, embed_fn)
        except Exception as exc:  # noqa: BLE001
            # The embedder failed to load / embed. FAIL-OPEN: admit every unsure
            # file rather than drop a real doc because a model was unavailable.
            stage2_verdicts = [
                FileVerdict(
                    c.rel_path, 'admit', 'cold-start',
                    f'fail-open: embedding gate unavailable ({type(exc).__name__})',
                )
                for c in unsure_cands
            ]

    for v in stage2_verdicts:
        if v.verdict == 'admit':
            admitted.append(v)
        else:
            rejected.append(v)

    admitted.sort(key=lambda v: v.rel_path)
    rejected.sort(key=lambda v: v.rel_path)
    unsure1.sort(key=lambda v: v.rel_path)

    return AdmissionReport(
        root=root,
        admitted=tuple(admitted),
        rejected=tuple(rejected),
        unsure=tuple(unsure1),
        walker_excluded=tuple(walker_excluded),
    )


# ---------------------------------------------------------------------------
# Synthetic-config builder (replaces the emit_toml -> tomllib.loads roundtrip)
# ---------------------------------------------------------------------------

_NAME_SANITIZE_FALLBACK = 'docs'

# The loader's source-name regex is `^[a-z][a-z0-9_]{0,31}$` (config/loader.py
# `_SOURCE_NAME_RE`): a max-32-char identifier that becomes the MCP tool name
# `recall_<name>`. A synthesized name that overflows this raises `ConfigError`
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
    """Deterministic, valid `recall_<name>` source name from a directory path.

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
