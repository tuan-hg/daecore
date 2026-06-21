"""Auto-detect engine for `daecore init --auto`.

Uses a file-walking, content-aware detector that infers source shape per
file, groups files into sources by directory + detected-shape agreement,
and emits a self-documenting `daecore.toml`.

Public API:
    run_auto_init(target_dir, *, preview=False, no_prompt=False, force=False)
        → AutoInitResult

Pipeline:
    1. walker.discover_candidates  — find markdown worth indexing
    2. inference.infer_parser      — per-file shape detection
    3. group_into_sources          — single-file / dir-glob / catch-all
    4. naming.assign_names         — collision-safe source names
    5. emitter.emit_toml           — annotated TOML output
    6. reporter.format_report      — human-readable summary
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from daecore.auto_init.emitter import emit_toml
from daecore.auto_init.inference import InferredFile, infer_parser
from daecore.auto_init.naming import NamedSource, assign_names
from daecore.auto_init.reporter import format_report
from daecore.auto_init.walker import Candidate, ExcludedPath, discover_candidates

__all__ = [
    'AutoInitResult',
    'GroupedSource',
    'run_auto_init',
]

# Threshold for a directory to become a single dir-glob source rather than
# scattering into the catch-all. 70% of files in a dir must agree on a
# detected shape; below that, files spill into catch-all individually.
DIR_PARSER_AGREEMENT_THRESHOLD = 0.70

# Below this file count, a directory-as-source isn't worth it; files
# fall through to the catch-all instead. Single specialized shapes
# (high-confidence bullet lessons/errors) still get their own single-file
# source regardless of this floor.
#
# Tuned 2026-04-30: 2 was too noisy in real repos (every two-file
# subdirectory became a separate source). 3 better matches the human
# heuristic for "this directory is structured enough to deserve its
# own retrieval surface."
DIR_MIN_FILES_FOR_GLOB_SOURCE = 3

# Directory grouping only promotes paths at depth ≤ this from the repo root
# into their own sources. Beyond this depth, files spill into the
# catch-all. Walker's WALK_DEPTH_CAP is for *discovering* files;
# this knob is for *naming subdirs as sources*.
#
# Why split the two: a deeply-nested file (e.g.
# `.agent/skills/audit-docs/examples/good/x.md`) should still be
# indexed, just not as the canonical "audit_docs_examples_good"
# source — it falls into the catch-all under .agent/ instead.
MAX_DIR_PROMOTION_DEPTH = 3


SourceKind = Literal['single_file', 'directory_glob', 'catch_all']


@dataclass(frozen=True)
class GroupedSource:
    """One [[sources]] block before naming + emission.

    `path` is the file or directory the source points at; `glob` is set
    only for directory_glob and catch_all kinds. `files` is the list of
    candidate files this source will index, used by exclude_globs
    computation and the CLI report.
    """
    kind: SourceKind
    path: str                          # POSIX, repo-relative
    parser: str                        # detected shape name used internally for grouping/
                                       # reconstitute/reporting; NOT the emitted TOML parser
                                       # key (which is always the internal `auto`)
    confidence: str                    # 'high' | 'medium' | 'low' | 'catch-all'
    parser_options: dict = field(default_factory=dict)
    glob: str | None = None
    recursive: bool = False
    reconstitute: bool = False
    files: tuple[InferredFile, ...] = ()
    line_match_pct: float | None = None  # Highest single-file match %, for reporter
    exclude_globs: tuple[str, ...] = ()  # only set on catch_all sources


@dataclass(frozen=True)
class AutoInitResult:
    """Outcome of `daecore init --auto`. Caller decides what to do with it."""
    target_dir: Path
    candidates: tuple[Candidate, ...]
    excluded: tuple[ExcludedPath, ...]
    sources: tuple[NamedSource, ...]
    toml_text: str
    report_text: str
    name_renames: dict[str, str] = field(default_factory=dict)  # original → sanitized
    collisions_resolved: dict[str, str] = field(default_factory=dict)  # path → final_name
    seed_mode_triggered: bool = False  # repo too sparse — caller should use seed flow


# Specialized detected shapes worth carving into single-file sources at high confidence.
# `sections` and `titled_sections` aren't here because they're the
# default fallbacks; file-grain isolation has no benefit over a dir glob.
_SPECIALIZED_SHAPES = frozenset({'dated_entries', 'dated_incidents'})

# Below this count of markdown files the auto-detect bails out and the
# caller should fall back to the seed/scaffold flow. Aligned with the
# existing _AI_PERSONA_THRESHOLD in daecore.cli for behavior continuity.
SEED_MODE_THRESHOLD = 5


def run_auto_init(
    target_dir: Path,
    *,
    preview: bool = False,
    no_prompt: bool = False,
    force: bool = False,
) -> AutoInitResult:
    """Execute the auto-detect pipeline. Pure function — no file writes here.

    `preview=True` is honored by the caller (cli.cmd_init); this function
    only computes what would be written. Caller is responsible for the
    actual `daecore.toml` write + the existing-file-collision check.

    `no_prompt=True` is forwarded to naming.assign_names which uses
    deterministic parent-dir prefixing on collision instead of asking.

    `force` is unused in this function but kept in the signature so
    the cli call site stays symmetrical with the legacy paths.
    """
    target_dir = target_dir.resolve()

    candidates, excluded = discover_candidates(target_dir)

    if len(candidates) < SEED_MODE_THRESHOLD:
        # Sparse repo — caller should fall through to the seed flow rather
        # than write a near-empty daecore.toml. Returning a flagged result
        # keeps the cli code path explicit.
        return AutoInitResult(
            target_dir=target_dir,
            candidates=tuple(candidates),
            excluded=tuple(excluded),
            sources=(),
            toml_text='',
            report_text='',
            seed_mode_triggered=True,
        )

    inferred = [infer_parser(c, target_dir) for c in candidates]
    grouped = _group_into_sources(inferred, target_dir)
    # Preview mode behaves like --no-prompt for collision resolution: the
    # whole point of --preview is to show the would-be-written output
    # without blocking on stdin. User reads the report, sees the
    # resolved names, decides whether to commit or hand-edit.
    effective_no_prompt = no_prompt or preview
    named, renames, collisions = assign_names(grouped, no_prompt=effective_no_prompt)
    toml_text = emit_toml(named)
    report_text = format_report(
        target_dir=target_dir,
        candidates=candidates,
        excluded=excluded,
        sources=named,
        renames=renames,
        collisions=collisions,
    )

    return AutoInitResult(
        target_dir=target_dir,
        candidates=tuple(candidates),
        excluded=tuple(excluded),
        sources=tuple(named),
        toml_text=toml_text,
        report_text=report_text,
        name_renames=renames,
        collisions_resolved=collisions,
        seed_mode_triggered=False,
    )


def _group_into_sources(
    inferred: list[InferredFile],
    repo_root: Path,
) -> list[GroupedSource]:
    """Group per-file inferences into [[sources]] blocks.

    Three-pass grouping:
      1. Specialized + high-confidence files → own single_file source
         (dated_entries/dated_incidents with confidence='high')
      2. Same-directory files with ≥70% shape agreement → directory_glob
      3. Anything left → catch_all (docs_general or repo-root .md)

    The catch_all's `exclude_globs` is populated to drop files already
    covered by earlier passes, preventing double-indexing.
    """
    sources: list[GroupedSource] = []
    consumed: set[Path] = set()

    # Pass 1: specialized single-file sources.
    # Only carve a file into its own source when it's the SOLE specialized
    # file (with the same shape) in its directory. When a directory holds
    # multiple specialized files of the same shape — e.g. monthly journal
    # entries all matching dated_entries — they should group into one
    # directory_glob source instead of N individual sources.
    spec_per_dir: dict[tuple[Path, str], int] = defaultdict(int)
    for inf in inferred:
        if inf.parser in _SPECIALIZED_SHAPES and inf.confidence == 'high':
            spec_per_dir[(inf.path.parent, inf.parser)] += 1

    for inf in inferred:
        if (
            inf.parser in _SPECIALIZED_SHAPES
            and inf.confidence == 'high'
            and spec_per_dir[(inf.path.parent, inf.parser)] == 1
        ):
            sources.append(GroupedSource(
                kind='single_file',
                path=inf.rel_path,
                parser=inf.parser,
                confidence=inf.confidence,
                parser_options=inf.parser_options,
                reconstitute=(inf.parser == 'dated_incidents'),
                files=(inf,),
                line_match_pct=inf.line_match_pct,
            ))
            consumed.add(inf.path)

    # Pass 2: directory-grouped sources.
    by_dir: dict[Path, list[InferredFile]] = defaultdict(list)
    for inf in inferred:
        if inf.path in consumed:
            continue
        by_dir[inf.path.parent].append(inf)

    for dir_path, files in sorted(by_dir.items()):
        # Skip the repo root — root-level .md files (README, CHANGELOG)
        # always land in the catch-all, never their own glob source.
        # Root-level glob would shadow the eventual catch-all and produce
        # a confusing `[[sources]] path = "."` entry.
        if dir_path == repo_root:
            continue
        if len(files) < DIR_MIN_FILES_FOR_GLOB_SOURCE:
            continue
        # Depth cap: deeply-nested dirs (e.g. `.agent/skills/x/examples/good`)
        # don't deserve their own MCP-tool surface; spill into the catch-all
        # under their nearest top-level ancestor instead.
        try:
            depth = len(dir_path.resolve().relative_to(repo_root).parts)
        except ValueError:
            depth = MAX_DIR_PROMOTION_DEPTH + 1  # treat as too-deep
        if depth > MAX_DIR_PROMOTION_DEPTH:
            continue
        # Find dominant parser; commit to it only when agreement is strong.
        parser_counts = Counter(f.parser for f in files)
        dominant, count = parser_counts.most_common(1)[0]
        if count / len(files) < DIR_PARSER_AGREEMENT_THRESHOLD:
            continue
        # Best confidence among files with the dominant parser drives
        # the source-level confidence label. Single low-confidence file
        # in a 5-file group shouldn't drag the source down.
        confidences = [f.confidence for f in files if f.parser == dominant]
        source_confidence = _best_confidence(confidences)
        # Highest single-file line match for the reporter.
        match_pcts = [f.line_match_pct for f in files if f.line_match_pct is not None]
        line_match_pct = max(match_pcts) if match_pcts else None
        try:
            rel_dir = dir_path.resolve().relative_to(repo_root).as_posix()
        except ValueError:
            # Symlink or weirdness — treat as catch-all candidate.
            continue
        # Specialized shapes carry config (labels for dated_entries,
        # reconstitute=True for dated_incidents). When grouping multiple
        # specialized files of the same shape into one directory_glob source,
        # propagate that config from the constituent file with the highest
        # line_match_pct (best signal).
        merged_options: dict = {}
        if dominant in _SPECIALIZED_SHAPES:
            best_file = max(
                (f for f in files if f.parser == dominant),
                key=lambda f: f.line_match_pct or 0,
            )
            merged_options = dict(best_file.parser_options)
        reconstitute = (dominant == 'dated_incidents')

        sources.append(GroupedSource(
            kind='directory_glob',
            path=rel_dir,
            parser=dominant,
            confidence=source_confidence,
            parser_options=merged_options,
            glob='*.md',
            recursive=False,
            reconstitute=reconstitute,
            files=tuple(files),
            line_match_pct=line_match_pct,
        ))
        for f in files:
            consumed.add(f.path)

    # Pass 3: catch-all for residue.
    residue = [inf for inf in inferred if inf.path not in consumed]
    if residue:
        catch_all = _build_catch_all(residue, repo_root, exclude_from=sources)
        if catch_all is not None:
            sources.append(catch_all)

    # Pass 4: ensure earlier directory_glob sources don't overlap with
    # the catch-all by emitting `exclude_globs` on the catch-all itself.
    # (Already handled inside _build_catch_all; pass 4 is a no-op marker.)

    return sources


def _best_confidence(values: list[str]) -> str:
    """Pick the highest confidence label from a list. high > medium > low."""
    rank = {'high': 3, 'medium': 2, 'low': 1, 'catch-all': 0}
    if not values:
        return 'low'
    return max(values, key=lambda v: rank.get(v, 0))


def _build_catch_all(
    residue: list[InferredFile],
    repo_root: Path,
    *,
    exclude_from: list[GroupedSource],
) -> GroupedSource | None:
    """Construct the catch-all source covering files not yet consumed.

    Two shapes possible:
      - All residue under `docs/` → name='docs_general', recursive glob
      - Mixed (residue at repo root + elsewhere) → split: one root-level
        `top_level_md` (path='.', glob='*.md', recursive=False) + a
        `docs_general` if any docs/ residue exists

    The current implementation ships one catch-all max. Multi-catch-all
    handling is a later refinement for corpora that need it.
    """
    if not residue:
        return None

    # Compute the lowest common directory above all residue files.
    rel_paths = [Path(inf.rel_path) for inf in residue]
    common = _common_parent(rel_paths)
    common_str = common.as_posix() if common != Path('.') else '.'

    # Files outside `docs/` (root README, etc.) make recursive=False
    # safer; recursive=True under '.' would re-walk the whole repo and
    # re-discover all the consumed files (the exclude_globs would have
    # to enumerate every prior source). Keep catch-all to a tight scope.
    recursive = common.parts and common.parts[0] == 'docs'

    exclude_globs = _compute_exclude_globs(
        catch_all_path=common_str,
        catch_all_recursive=recursive,
        prior_sources=exclude_from,
    )

    # Catch-all uses the generic sections shape internally for grouping;
    # index-time parsing dispatches per file via the universal auto parser.
    return GroupedSource(
        kind='catch_all',
        path=common_str,
        parser='sections',
        confidence='catch-all',
        glob='*.md',
        recursive=recursive,
        files=tuple(residue),
        line_match_pct=None,
        exclude_globs=exclude_globs,
    )


def _common_parent(paths: list[Path]) -> Path:
    """Lowest directory containing all `paths` (POSIX-relative)."""
    if not paths:
        return Path('.')
    if len(paths) == 1:
        return paths[0].parent
    parts_lists = [p.parts[:-1] for p in paths]  # strip filename
    common: list[str] = []
    for parts in zip(*parts_lists, strict=False):
        if all(p == parts[0] for p in parts):
            common.append(parts[0])
        else:
            break
    return Path(*common) if common else Path('.')


def _compute_exclude_globs(
    catch_all_path: str,
    catch_all_recursive: bool,
    prior_sources: list[GroupedSource],
) -> tuple[str, ...]:
    """Generate exclude_globs covering prior single_file + directory_glob sources.

    Patterns are POSIX-style relative to repo root, matching what the
    `expand_paths` filter expects (see parsers/__init__.py:_ensure_within_repo).
    Only includes prior sources that the catch-all would actually cover —
    files outside `catch_all_path` don't need exclusion.
    """
    out: list[str] = []
    catch_root = Path(catch_all_path)
    for src in prior_sources:
        src_path = Path(src.path)
        if not _path_under(src_path, catch_root):
            continue
        if src.kind == 'single_file':
            out.append(src.path)
        elif src.kind == 'directory_glob':
            # Mirror the source's own glob shape so exclusion matches
            # exactly the files that source would have indexed.
            pattern = f'{src.path}/{src.glob}' if src.glob else src.path
            out.append(pattern)
    return tuple(out)


def _path_under(child: Path, ancestor: Path) -> bool:
    """True if `child` is the same as or under `ancestor` (POSIX strings)."""
    if ancestor == Path('.'):
        return True
    try:
        child.relative_to(ancestor)
        return True
    except ValueError:
        return False
