"""Embedding-prototype content_type classifier for corpus facet routing.

Per-content_type centroids ("prototypes") are built from corpus-section
exemplars labeled by INDEPENDENT structural signals (source path + the lessons
entry prefix) — never by model self-judgment, so the classifier measures
routing separability rather than labeler self-consistency. At classify time a
section embedding is matched to the nearest centroid by cosine; a small
top1-top2 margin abstains (returns None) so an ambiguous section stays general
instead of mis-routing.

Only the four classes with a clean corpus signal are prototyped here
(trap/pattern/decision/rule). The sparse content types (constraint, observation,
state, opportunity, heuristic, debunked, synthesis) have no separable corpus
signal and are handled by deterministic overrides (frontmatter / path pins)
upstream, not by this classifier.
"""
from __future__ import annotations

import fnmatch
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

# The routable classes — the ones with an independent corpus signal strong
# enough to prototype (validated by the feasibility probe). Sparse classes are
# resolved by overrides, not embeddings.
ROUTABLE_CLASSES: tuple[str, ...] = ("trap", "pattern", "decision", "rule")

# The record_kind axis — orthogonal to content_type. `incident` = a record of a
# specific problem that occurred (errors-resolved domain); `learning` = a
# generalized reusable insight (lessons domain). Routes recall_errors vs
# recall_lessons by what the record IS, replacing the resolution-evidence
# discriminator (which split on the wrong axis — many lessons carry root-cause +
# fix, many incidents do not). Classified the same two-tier way as content_type:
# a deterministic source seed bootstraps per-corpus prototypes.
RECORD_KINDS: tuple[str, ...] = ("incident", "learning")

# content_types eligible for record_kind EMBEDDING classification. The 2-class
# {incident, learning} space has no "neither" centroid, so an ungated classifier
# would force a content_type that is plainly not experiential (a decision, a
# rule) toward one of the two and pollute recall_errors/recall_lessons with
# distractors. Restricting the embedding tier to experiential content_types (or
# the unclassified None) keeps non-experiential chunks out of those tools. The
# deterministic source seed is exempt — it only fires on the two logs, which are
# already experiential — so parity (seed-driven) is unaffected by this gate.
RECORD_KIND_ELIGIBLE_CONTENT_TYPES: frozenset[str] = frozenset(
    {"trap", "pattern", "heuristic", "debunked"}
)

# Locked abstain threshold (RFC §12 #5): top1-top2 cosine margin below this →
# abstain. ~0.90 accuracy at ~10% abstain on the held-out probe set.
DEFAULT_MARGIN_THRESHOLD = 0.03

PROTOTYPES_SCHEMA_VERSION = 1

# Minimum top1 cosine for an embedding-derived content_type. Below this the
# match is too weak to trust (an unrelated section is near nothing in the
# prototype space), so the classifier abstains regardless of margin. Guards a
# small/new corpus from over-stamping unrelated chunks. Conservative default
# (bge same-topic cosine is typically >> 0.3); the accuracy gate validates
# it does not regress the locked operating point.
DEFAULT_MIN_CONFIDENCE = 0.30


def label_section(source_path: str | None, content: str) -> str | None:
    """Independent-signal exemplar label, or None when no signal applies.

    Anchored to the source path and the lessons-bullet entry prefix — NOT to
    model judgment — so prototypes built from these labels measure real routing
    separability. Mirrors the feasibility-probe labeler.
    """
    sp = (source_path or "").replace("\\", "/").lower()
    if "docs/decisions/" in sp:
        return "decision"
    if ".agent/rules/" in sp or "/rules/" in sp or sp.endswith("rules.md"):
        return "rule"
    if "errors-resolved" in sp:
        return "trap"  # a resolved error is a trap carrying resolution evidence
    # Filename-anchor the lessons log so the seed reaches the archive
    # (logs/archive/lessons-YYYY-MM.md) — an 'archive/' segment breaks a
    # 'logs/lessons' substring, mirroring how 'errors-resolved' anchors above.
    if sp.rsplit("/", 1)[-1].startswith("lessons"):
        head = content.lstrip()[:48].upper()
        if head.startswith("TRAP"):
            return "trap"
        if head.startswith("PATTERN") or head.startswith("REVIEW_PATTERN"):
            return "pattern"
    return None


def label_record_kind(source_path: str | None, content: str) -> str | None:
    """Independent-signal record_kind seed, or None when no signal applies.

    Anchored to the source log (NOT to resolution-evidence, which splits on the
    wrong axis): the errors-resolved log records incidents; the lessons log
    records learnings. Both anchors are filename-based so the seed spans active +
    archive — `errors-resolved` matches as a substring anywhere (active
    errors-resolved.md and archive errors-resolved-YYYY-MM.md), and lessons
    matches on the basename (`lessons.md` and archive `lessons-YYYY-MM.md`); an
    `archive/` path segment would break a `logs/lessons` substring. Every lessons
    entry is a learning — trap, pattern and heuristic alike — so no entry-prefix
    split here. `content` is unused for the path-based seed but kept in the
    signature to parallel `label_section`.
    """
    sp = (source_path or "").replace("\\", "/").lower()
    if "errors-resolved" in sp:
        return "incident"
    # Filename-anchor the lessons log (basename startswith 'lessons') so the seed
    # spans active lessons.md AND the archive (logs/archive/lessons-YYYY-MM.md);
    # an 'archive/' segment breaks a 'logs/lessons' substring. recall_lessons
    # routes SOLELY by record_kind, so missing the archive = whole-archive loss.
    if sp.rsplit("/", 1)[-1].startswith("lessons"):
        return "learning"
    return None


def carried_record_kind(
    record_kind: str | None,
    record_kind_confidence: float | None,
    content_type: str | None,
) -> tuple[str | None, float | None]:
    """The record_kind a delta re-classify writes back for a chunk whose
    content_type was just re-stamped, matching what a full rebuild produces.

    A deterministic seed (confidence is None) is authoritative and survives any
    content_type — the seed fires on the logs regardless. An embedding-derived
    record_kind (confidence is not None) survives only while the re-classified
    content_type still passes the pollution gate (None or experiential); a flip
    to a confident decision/rule would leave record_kind NULL on a full rebuild,
    so it is dropped here to match.
    """
    if record_kind_confidence is not None and not (
        content_type is None
        or content_type in RECORD_KIND_ELIGIBLE_CONTENT_TYPES
    ):
        return None, None
    return record_kind, record_kind_confidence


# --- Deterministic facet resolution (wins over the embedding classifier) ----
#
# Resolution order for a section's content_type: config override (path pin) >
# frontmatter `type:` > built-in path signal (`label_section`) > embedding
# classifier > abstain. Authority and lifecycle resolve from override >
# frontmatter, with lifecycle also reading status-bearing headings. The
# classifier tier and the per-document frontmatter read live in the ingest
# orchestration (it owns the embeddings); these helpers are pure so the
# precedence policy is unit-testable without a model or a corpus.

# Status keyword (substring, lowercased) → lifecycle value. Order matters:
# a superseding/terminal state is checked before an active one so a heading
# like "Superseded by ADR-12 (locked)" resolves to superseded, not active.
# Values are LifecycleState string values (validated against the enum at
# config load); kept literal here to avoid importing the memory package.
_HEADING_LIFECYCLE: tuple[tuple[str, str], ...] = (
    ("superseded", "superseded"),
    ("deprecated", "deprecated"),
    ("refuted", "refuted"),
    ("debunked", "refuted"),
    ("archived", "archived"),
    ("open decision", "pending_validation"),
    ("open question", "pending_validation"),
    ("unresolved", "pending_validation"),
    ("proposed", "pending_validation"),
    ("draft", "pending_validation"),
    ("locked", "active"),
    ("accepted", "active"),
    ("promoted", "active"),
    ("ratified", "active"),
)

_FRONTMATTER_BLOCK_RE = re.compile(r"^---\s*\n(.*?)\n---\s*(?:\n|$)", re.DOTALL)


def parse_frontmatter(text: str | None) -> dict[str, str]:
    """Extract facet + temporal keys from a leading YAML frontmatter block,
    lowercased. Returns {} when there is no frontmatter or none of the keys are
    present. Regex-only (no YAML dep) — matches the builtin parser's frontmatter
    style. `type`/`status`/`authority` drive facet routing; `date`/`updated`
    feed the corpus_date resolver (lowercasing a YYYY-MM-DD value is a no-op).
    """
    if not text:
        return {}
    block_match = _FRONTMATTER_BLOCK_RE.match(text)
    if not block_match:
        return {}
    block = block_match.group(1)
    out: dict[str, str] = {}
    for key in ("type", "status", "authority", "date", "updated"):
        km = re.search(rf'^{key}:\s*["\']?(.+?)["\']?\s*$', block, re.MULTILINE | re.IGNORECASE)
        if km:
            out[key] = km.group(1).strip().lower()
    return out


def lifecycle_from_text(value: str | None) -> str | None:
    """First status keyword found in `value` → its lifecycle, else None.

    Used for both a section heading (`section_path`) and a frontmatter
    `status:` value. Heuristic by nature — a wrong stamp degrades gracefully
    (the chunk stays recall-able), which is why frontmatter `status:` (when
    present) is consulted before the noisier heading text.
    """
    if not value:
        return None
    low = value.lower()
    for keyword, lifecycle in _HEADING_LIFECYCLE:
        if keyword in low:
            return lifecycle
    return None


def _match_override(source_path: str | None, overrides: Sequence) -> object | None:
    """First override whose `path_glob` matches `source_path` (POSIX, fnmatch).

    Mirrors `server/watcher.py`'s `fnmatchcase`-on-POSIX-relpath convention so
    a pin behaves the same as an `exclude_globs` entry. First match wins.
    """
    if not overrides or not source_path:
        return None
    posix = source_path.replace("\\", "/")
    for ov in overrides:
        if fnmatch.fnmatchcase(posix, ov.path_glob):
            return ov
    return None


def _match_root_authority(source_path: str | None, roots: Sequence) -> str | None:
    """Authority of the longest `[[roots]]` path that contains `source_path`.

    A root `path` is a directory prefix (RFC §7): it matches the file itself or
    anything beneath it. Longest match wins, so a nested `local` root overrides
    a broader `canonical` one.
    """
    if not roots or not source_path:
        return None
    posix = source_path.replace("\\", "/")
    best_authority: str | None = None
    best_len = -1
    for r in roots:
        rp = r.path.replace("\\", "/").rstrip("/")
        if (posix == rp or posix.startswith(rp + "/")) and len(rp) > best_len:
            best_len = len(rp)
            best_authority = r.authority
    return best_authority


@dataclass(frozen=True)
class DeterministicFacets:
    """Facets resolved from non-embedding signals. A None content_type means
    'no deterministic signal — fall through to the classifier'. `source` names
    the winning content_type tier (override | frontmatter | path) so the
    ingest pass knows whether to treat the section as a prototype exemplar.
    """
    content_type: str | None
    lifecycle: str | None
    authority: str | None
    source: str | None


def resolve_deterministic_facets(
    source_path: str | None,
    section_path: str | None,
    content: str,
    frontmatter: dict[str, str] | None,
    overrides: Sequence = (),
    roots: Sequence = (),
) -> DeterministicFacets:
    """Resolve the deterministic (non-embedding) facet tiers for one section.

    content_type: override > frontmatter `type:` (valid enum only) > built-in
    path signal (`label_section`). authority: override > frontmatter >
    `[[roots]]` longest-path match. lifecycle: override > frontmatter `status:`
    > status-bearing heading. Any tier that yields nothing falls through; a
    None content_type defers to the embedding classifier downstream.
    """
    fm = frontmatter or {}
    ov = _match_override(source_path, overrides)

    content_type: str | None = None
    source: str | None = None
    if ov is not None and ov.content_type:
        content_type, source = ov.content_type, "override"
    else:
        fm_type = fm.get("type")
        if fm_type is not None:
            # Local import avoids importing the memory package at module load.
            from daecore.memory.coordinates import ContentType
            if fm_type in {c.value for c in ContentType}:
                content_type, source = fm_type, "frontmatter"
        if content_type is None:
            path_label = label_section(source_path, content)
            if path_label:
                content_type, source = path_label, "path"

    authority: str | None = None
    if ov is not None and ov.authority:
        authority = ov.authority
    elif fm.get("authority") in ("canonical", "local", "imported"):
        authority = fm["authority"]
    else:
        authority = _match_root_authority(source_path, roots)

    lifecycle: str | None = None
    if ov is not None and ov.lifecycle:
        lifecycle = ov.lifecycle
    else:
        lifecycle = lifecycle_from_text(fm.get("status")) or lifecycle_from_text(section_path)

    return DeterministicFacets(
        content_type=content_type,
        lifecycle=lifecycle,
        authority=authority,
        source=source,
    )


def _l2norm_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


@dataclass(frozen=True)
class FacetPrototypes:
    """Per-content_type centroids + provenance. `matrix` rows align to `classes`."""
    classes: tuple[str, ...]
    matrix: np.ndarray              # (n_classes, dim), L2-normalized rows
    counts: dict[str, int]          # exemplars per class
    embedder_model: str | None
    dim: int

    def __post_init__(self) -> None:
        if self.matrix.shape[0] != len(self.classes):
            raise ValueError(
                f"matrix rows {self.matrix.shape[0]} != classes {len(self.classes)}"
            )


@dataclass(frozen=True)
class FacetResult:
    """One classification: content_type (None = abstain) + the evidence."""
    content_type: str | None
    confidence: float               # top1 cosine
    margin: float                   # top1 - top2
    scores: dict[str, float]        # per-class cosine
    abstained: bool


def build_prototypes_from_vectors(
    labeled_vectors: dict[str, "np.ndarray | list"],
    *,
    classes: Sequence[str] = ROUTABLE_CLASSES,
    embedder_model: str | None = None,
) -> FacetPrototypes:
    """Build prototypes from pre-computed exemplar vectors (no embedding).

    The ingest path reuses the index's own chunk vectors for single-chunk
    sections, so it already holds the exemplar vectors and must not re-embed.
    Each class centroid is the mean of its L2-normed vectors, re-L2-normed so
    classify is a plain cosine. Classes with no vectors are dropped.

    `classes` selects which axis is built: the default content_type axis
    (`ROUTABLE_CLASSES`) or, with `classes=RECORD_KINDS`, the orthogonal
    record_kind axis. Keys outside `classes` are ignored. `classify_vector` is
    already axis-generic (it scores against `prototypes.classes`), so the same
    machinery serves both axes.
    """
    built_classes: list[str] = []
    rows: list[np.ndarray] = []
    counts: dict[str, int] = {}
    dim = 0
    for cls in classes:
        vecs_in = labeled_vectors.get(cls)
        if vecs_in is None:
            continue
        arr = np.asarray(vecs_in, dtype=np.float64)
        if arr.size == 0:
            continue
        vecs = _l2norm_rows(arr)
        dim = vecs.shape[1]
        centroid = vecs.mean(axis=0)
        n = float(np.linalg.norm(centroid)) or 1.0
        built_classes.append(cls)
        rows.append(centroid / n)
        counts[cls] = int(arr.shape[0])
    if not rows:
        raise ValueError("no labeled exemplars produced any prototype")
    return FacetPrototypes(
        classes=tuple(built_classes),
        matrix=np.vstack(rows),
        counts=counts,
        embedder_model=embedder_model,
        dim=dim,
    )


def build_prototypes(
    labeled: dict[str, list[str]],
    embed_fn,
    *,
    embedder_model: str | None = None,
) -> FacetPrototypes:
    """Build prototypes from labeled exemplar *texts*. Convenience wrapper that
    embeds with `embed_fn(list[str]) -> np.ndarray` then delegates to
    `build_prototypes_from_vectors`. Used by the offline build script and tests;
    the ingest path uses the vector form to avoid re-embedding.
    """
    labeled_vectors: dict[str, np.ndarray] = {}
    for cls in ROUTABLE_CLASSES:
        texts = [t for t in labeled.get(cls, []) if t and t.strip()]
        if texts:
            labeled_vectors[cls] = np.asarray(embed_fn(texts), dtype=np.float64)
    return build_prototypes_from_vectors(labeled_vectors, embedder_model=embedder_model)


def classify_vector(
    vec: "np.ndarray | list",
    prototypes: FacetPrototypes,
    *,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> FacetResult:
    """Classify a pre-computed section vector to a content_type, or abstain.

    Abstains (returns content_type=None, stays general, never mis-routes) unless
    ALL of:
      - there are ≥2 prototype classes — a single centroid has no runner-up, so
        nearest-centroid is meaningless (everything is "nearest" to the only
        class); embedding routing needs something to discriminate against;
      - top1 cosine ≥ `min_confidence` — an unrelated section is near nothing,
        so a weak absolute match is not ours regardless of margin;
      - top1-top2 margin ≥ `margin_threshold` — the match is unambiguous.
    """
    vec = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(vec)) or 1.0
    vec = vec / norm
    sims = prototypes.matrix @ vec  # cosine (rows + query L2-normed)
    order = np.argsort(sims)[::-1]
    top1 = int(order[0])
    top1_score = float(sims[top1])
    top2_score = float(sims[order[1]]) if len(order) > 1 else 0.0
    margin = top1_score - top2_score
    scores = {cls: round(float(sims[i]), 4) for i, cls in enumerate(prototypes.classes)}
    abstained = (
        len(prototypes.classes) < 2
        or top1_score < min_confidence
        or margin < margin_threshold
    )
    return FacetResult(
        content_type=None if abstained else prototypes.classes[top1],
        confidence=round(top1_score, 4),
        margin=round(margin, 4),
        scores=scores,
        abstained=abstained,
    )


def classify(
    text: str,
    prototypes: FacetPrototypes,
    embed_fn,
    *,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> FacetResult:
    """Classify one section *text* (embeds via `embed_fn`, then delegates to
    `classify_vector`). The ingest path uses `classify_vector` directly with the
    index's own vectors.
    """
    vec = np.asarray(embed_fn([text]), dtype=np.float64)[0]
    return classify_vector(vec, prototypes, margin_threshold=margin_threshold)


def _prototypes_to_payload(prototypes: FacetPrototypes) -> dict:
    return {
        "schema_version": PROTOTYPES_SCHEMA_VERSION,
        "embedder_model": prototypes.embedder_model,
        "dim": prototypes.dim,
        "classes": {
            cls: {
                "vector": prototypes.matrix[i].tolist(),
                "count": prototypes.counts.get(cls, 0),
            }
            for i, cls in enumerate(prototypes.classes)
        },
    }


def _prototypes_from_payload(payload: dict) -> FacetPrototypes:
    if payload.get("schema_version") != PROTOTYPES_SCHEMA_VERSION:
        raise ValueError(
            f"prototype schema_version {payload.get('schema_version')} != "
            f"{PROTOTYPES_SCHEMA_VERSION}; rebuild prototypes"
        )
    classes = tuple(payload["classes"].keys())
    matrix = np.vstack([
        np.asarray(payload["classes"][c]["vector"], dtype=np.float64) for c in classes
    ])
    counts = {c: int(payload["classes"][c]["count"]) for c in classes}
    return FacetPrototypes(
        classes=classes,
        matrix=matrix,
        counts=counts,
        embedder_model=payload.get("embedder_model"),
        dim=int(payload.get("dim", matrix.shape[1])),
    )


def dumps_prototypes(prototypes: FacetPrototypes) -> str:
    """Serialize prototypes to a JSON string. The ingest path stores this in the
    index DB's meta table so the prototypes live atomically with the corpus they
    describe (swap the DB, swap the prototypes) — no separate sidecar to drift."""
    return json.dumps(_prototypes_to_payload(prototypes))


def loads_prototypes(text: str) -> FacetPrototypes:
    """Inverse of `dumps_prototypes`."""
    return _prototypes_from_payload(json.loads(text))


def save_prototypes(path: str | Path, prototypes: FacetPrototypes) -> None:
    """Persist prototypes as a JSON file (inspection / the offline build script)."""
    Path(path).write_text(
        json.dumps(_prototypes_to_payload(prototypes), indent=2), encoding="utf-8",
    )


def load_prototypes(path: str | Path) -> FacetPrototypes:
    """Load prototypes persisted by `save_prototypes`."""
    return _prototypes_from_payload(json.loads(Path(path).read_text(encoding="utf-8")))
