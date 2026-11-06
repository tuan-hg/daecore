"""Corpus admission cascade: knowledge-vs-junk gate for convention discovery.

This layer is separate from parser-shape detection. It decides whether a
walker-discovered file contains useful facts, decisions, procedures or context,
or disposable machine output that slipped the walker.

Three stages, cheapest first:

  Stage-1 (pure-Python, no model): path / extension rules + a structural sniff
    (line-length uniformity plus JSONL shape detection). Verdict per file:
      REJECT  -- excluded path/ext, or a structural data dump
      UNSURE  -- eligible content requires a content decision

  Stage-2 (selective structural gate, eligible UNSURE files only): a small,
    dependency-free readout over document-shape features admits and flags only
    qualified high-confidence knowledge. Machine-shaped or out-of-route files
    abstain. This stage reduces semantic-model work but cannot remove a file.

  Stage-3 (embedding gate, Stage-2 abstentions only): a two-class, in-wheel
    prototype scorer (`prototypes.ProtoScorer`, nearest-exemplar). Each sample
    is embedded independently against a fixed authored knowledge-vs-junk
    exemplar set (shipped in the wheel), producing a signed
    margin banded three ways: confident-knowledge -> admit, a low margin with
    direct junk-class support -> semantic exclusion, every
    other result -> admit + FLAG (fail-open).
    This is deterministic across repos (the same file resolves the same way
    everywhere), unlike the retired one-class workspace-self-centroid.

Design invariants:
  - FAIL-OPEN: an uncertain file is admitted (and flagged), never silently
    dropped. A confident-junk exclude IS sanctioned; fail-open governs
    the uncertain band, not "admit everything."
  - NO COLD-START: the student and prototype set ship in-wheel. An exact cached
    Stage-2/Stage-3 decision is reused only when content and policy identities
    match; otherwise a Stage-3 load or execution failure admits and flags.
  - OPERATOR-REVIEWABLE: every verdict carries a reason + the stage that
    decided it (see `AdmissionReport`).

Folders that the repository's ignore files or the operator's patterns
exclude, such as test fixtures under the shipped defaults, are pruned by the
walker before Stage 1. A directory name alone is not evidence of junk.

The three-band decision thresholds (`AdmissionBands`, in `prototypes`) are
qualified per embedder and held constant unless governed evidence justifies a
change; the bands of the configured embedder enter the policy identity. Structural sniff cutoffs remain conservative and tested.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

from daecore import exception_text
from daecore.admission.cache import AdmissionDecisionCache
from daecore.admission.decisions import ModelDecisions, decision_memory, reuse_or_decide
from daecore.admission.discovery import (
    Candidate,
    ExcludedPath,
    _fallback_ignore_rules,
    consider_discovery_file,
    discover_candidates_with_report,
)
from daecore.admission.prototypes import (
    DEFAULT_SCORING_MODE,
    AdmissionBands,
    ProtoScorer,
    prototype_fingerprint,
)
from daecore.admission.report import AdmissionReport, FileVerdict
from daecore.admission.snapshot import (
    AdmissionInputs,
    candidate_admission_sample,
    candidate_sniff_sample,
    snapshot_admission_inputs,
)
from daecore.admission.student import (
    STAGE2_ELIGIBLE_PROSE_REASON,
    StudentModel,
    load_student_model,
)
from daecore.filesystem_walk import resolved_logical_path
from daecore.ignore_policy import WorkspaceIgnore

# --- Stage-1 data-dump sniff parameters ------------------------------------
#
# These cutoffs separate operator prose from a machine-emitted data dump. They
# are intentionally conservative: a borderline file lands UNSURE and is
# decided by the embedding gate instead of being rejected here.

# Fraction of non-empty lines that must share a near-identical length for the
# file to read as machine-generated (telemetry / CSV / fixed-width dump). Real
# prose has high line-length variance; a dump is monotonous.
LINE_UNIFORMITY_REJECT_RATIO: float = 0.90

# Fraction of non-empty lines that must each parse as a standalone JSON object
# for Stage 1 to recognize JSONL record shape in any eligible text format.
# This routes to semantic review; valid record syntax is not evidence of junk.
JSONL_DENSITY_SHAPE_RATIO: float = 0.80

# Below this many non-empty lines the sniff abstains (too little signal to call
# uniformity): a 3-line file is UNSURE, decided by the embedding gate.
SNIFF_MIN_LINES: int = 8

# A line-length bucket width: two lines whose lengths fall in the same
# `LINE_LENGTH_BUCKET`-wide bucket count as "the same length". Tolerates the
# minor jitter a real dump still has (timestamps of varying ms precision).
LINE_LENGTH_BUCKET: int = 4

# ---------------------------------------------------------------------------
# Ignore policy (operator exclude layers)
# ---------------------------------------------------------------------------
#
# The composed ignore policy — the configuration authority's installation
# `[ignore]` layer plus the workspace stanza's layer — governs what
# convention discovery admits. Patterns match exactly like `.gitignore` lines
# (`ignore_policy`): the last matching line wins, and a `!` line brings a path
# back unless a folder above it stays excluded:
#
#     *.log            -- ignore every .log
#     scratch/         -- ignore every folder named scratch
#     /TODO.md         -- ignore the root TODO.md only (anchored)
#     !docs/keep.log   -- but keep this one
#
# Callers build the workspace's rules (`WorkspaceIgnore`: the repository's
# ignore files, then the composed layers) and pass them in. An ignored file
# routes through a Stage-1 `reject` verdict, so it never joins the admitted
# paths that decide a discovered source's members.
#
# This governs the DISCOVERY lane only -- declared sources are authoritative
# allowlists whose `files` lines are their own.

# ---------------------------------------------------------------------------
# Stage-1: pure-Python path / extension / data-dump sniff
# ---------------------------------------------------------------------------

# Shared reason prefixes keep sniff construction and Stage-1 routing aligned.
_JSONL_SHAPE_REASON_PREFIX: str = 'json-per-line shape'
_DUMP_REASON_UNIFORMITY_PREFIX: str = 'line-length uniformity'


def _is_data_dump(sample: str) -> tuple[bool, str]:
    """Heuristic: does `sample` read as a machine-emitted data dump?

    JSON-object density identifies record shape in any eligible text format.
    That shape routes to semantic review and bypasses line uniformity: valid,
    similarly-sized Q&A records are not junk evidence.

    A weaker shape signal, routed to semantic review by Stage 1, is:
      - line-length uniformity: most non-empty, NON-TABLE lines share a
        near-identical length (CSV, fixed-width, or repetitive log lines).
        Markdown-table rows (a stripped line starting with `|`) are EXEMPT
        from this ratio's numerator AND denominator: an aligned
        table (`| col | col |` with padded columns) reads as uniform-length
        to a naive bucket count, but it is prose structure (a compat matrix,
        a reference table), not a machine dump. A file that is mostly table
        rows therefore abstains on this signal (too few non-table lines to
        judge) rather than false-rejecting the table.

    Returns (is_dump, reason). A JSONL shape also returns False, with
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
        return False, (
            f'{_JSONL_SHAPE_REASON_PREFIX} {json_ratio:.0%} >= '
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


def stage1_classify(
    candidate: Candidate,
    ignore_rules: WorkspaceIgnore | None = None,
) -> FileVerdict:
    """Stage-1 verdict for one walker candidate (no model).

    The walker already applied folder and extension exclusions, including the
    repository's ignore files, so every candidate reaching here is an eligible
    file outside the excluded folders. Stage 1 adds, in order:
    the operator's composed ignore policy and the data-dump sniff. A folder
    name is not sufficient evidence to bypass the content gates.
    """
    rel = candidate.rel_path

    if candidate.extraction_failure is not None:
        return FileVerdict(rel, 'reject', 'extraction', candidate.extraction_failure)

    if ignore_rules is not None and ignore_rules.is_ignored(rel):
        return FileVerdict(rel, 'reject', 'stage1', 'matched ignore policy')

    sample = candidate_sniff_sample(candidate)
    if sample is None:
        # Unreadable now (race / permissions): fail-open to UNSURE, let the
        # prototype gate (or the fail-open path) decide rather than silently drop.
        return FileVerdict(rel, 'unsure', 'stage1', 'sample unreadable')

    is_dump, dump_reason = _is_data_dump(sample)
    if dump_reason.startswith(_JSONL_SHAPE_REASON_PREFIX):
        return FileVerdict(
            rel,
            'unsure',
            'stage1',
            f'structured JSONL requires semantic review: {dump_reason}',
        )
    if is_dump:
        # Similar line lengths alone cannot distinguish repeated facts from
        # machine output. Apply the same protection to every eligible format
        # and location; the semantic gate can still reject supported noise.
        if dump_reason.startswith(_DUMP_REASON_UNIFORMITY_PREFIX):
            return FileVerdict(
                rel, 'unsure', 'stage1',
                f'uniformity signal requires semantic review: {dump_reason}',
            )
        return FileVerdict(rel, 'reject', 'stage1', f'data dump: {dump_reason}')

    # The ordinary-prose route is the same in every eligible location.
    return FileVerdict(rel, 'unsure', 'stage1', STAGE2_ELIGIBLE_PROSE_REASON)


# ---------------------------------------------------------------------------
# Stage-2: dependency-free selective student
# ---------------------------------------------------------------------------

def stage2_select_unsure(
    unsure_candidates: list[Candidate],
    model: StudentModel,
    *,
    stage1_reasons: Mapping[str, str],
) -> tuple[list[FileVerdict], list[Candidate], list[str]]:
    """Admit qualified shortcuts and return every other file for Stage 3.

    A malformed sample or one-row scoring error is an abstention, not a
    workspace-wide failure. The packaged model is strictly one-sided: Stage 2
    can produce only an admit-and-flag shortcut or an abstention. Stage-1 route
    eligibility is frozen in the artifact and checked before feature work.
    """

    decided: list[FileVerdict] = []
    abstained: list[Candidate] = []
    errors: list[str] = []
    for candidate in unsure_candidates:
        stage1_reason = stage1_reasons.get(candidate.rel_path)
        if stage1_reason is None:
            abstained.append(candidate)
            errors.append(f"{candidate.rel_path}: missing Stage-1 route evidence")
            continue
        if not model.may_shortcut_stage1_reason(stage1_reason):
            abstained.append(candidate)
            continue
        sample = candidate_admission_sample(candidate)
        if sample is None or not sample.strip():
            abstained.append(candidate)
            continue
        try:
            score = model.score(sample)
        except Exception as exc:  # noqa: BLE001 - Stage 3 is the safe fallback
            abstained.append(candidate)
            errors.append(f"{candidate.rel_path}: {exception_text.error_kind(exc)}")
            continue
        if score.band == "admit":
            if score.shortcut_logit is None:
                abstained.append(candidate)
                errors.append(f"{candidate.rel_path}: Stage-2 admit has no logit")
                continue
            decided.append(FileVerdict(
                candidate.rel_path,
                "admit",
                "stage2",
                f"structural student logit {score.shortcut_logit:.3f} >= "
                f"shortcut threshold {model.shortcut_logit_min:.3f}",
                confidence=score.shortcut_logit,
            ))
        else:
            abstained.append(candidate)
    return decided, abstained, errors


# ---------------------------------------------------------------------------
# Stage-3: two-class in-wheel prototype scorer (embedding gate)
# ---------------------------------------------------------------------------

EmbedFn = Callable[[list[str]], list]


def _prototype_verdict(rel_path: str, s, bands: AdmissionBands) -> FileVerdict:
    """State one scored file's band, with the margin and thresholds that placed it there."""
    if s.band == 'admit':
        return FileVerdict(
            rel_path, 'admit', 'stage3',
            f'prototype margin {s.margin:.3f} >= admit_hi {bands.admit_hi:.2f}',
            confidence=s.margin,
        )
    if s.band == 'exclude':
        return FileVerdict(
            rel_path, 'reject', 'stage3',
            f'prototype margin {s.margin:.3f} <= excl_lo {bands.excl_lo:.2f}; '
            f'junk similarity {s.junk_sim:.3f} >= support_min '
            f'{bands.junk_support_min:.2f}',
            confidence=s.margin,
        )
    # uncertain -> admit + FLAG (fail-open)
    return FileVerdict(
        rel_path, 'admit', 'stage3',
        f'uncertain: prototype margin {s.margin:.3f}; junk '
        f'similarity {s.junk_sim:.3f}; reject requires margin <= '
        f'{bands.excl_lo:.2f} and junk support >= {bands.junk_support_min:.2f} '
        '-> fail-open admit+flag',
        confidence=s.margin,
    )


def stage3_admit_unsure(
    unsure_candidates: list[Candidate],
    embed_fn: EmbedFn,
    *,
    embedder_fingerprint: str | None = None,
    bands: AdmissionBands,
) -> tuple[list[FileVerdict], list[FileVerdict]]:
    """Score each Stage-2 abstention against the two-class in-wheel prototype
    set (`ProtoScorer`, nearest-exemplar) and band it three ways:

      - margin >= ADMIT_HI  -> admit     (confident knowledge)
      - margin <= EXCL_LO and junk similarity >= JUNK_SUPPORT_MIN
                              -> reject    (supported junk -- the ONLY sanctioned
                                           drop)
      - otherwise            -> uncertain -> admit + FLAG (fail-open -- an
                                           uncertain file is never dropped)

    Returns (all_verdicts, flagged) where `flagged` is the uncertain-band
    admits (admitted, but surfaced for operator review). NO cold-start branch:
    the prototype set ships in-wheel and is always present, so there is never a
    too-few-docs fallback. An `embed_fn` exception propagates to the caller's
    fail-open catch (mirroring `ProtoScorer`, which also does not swallow it).

    A candidate whose admission sample is unreadable (`None`, an IO race)
    or empty/whitespace-only never reaches the embedder at all -- it is
    routed straight to admit+flag. A '' (or blank) embedding is not a real
    signal; scoring it against the prototypes could land in ANY band by
    geometric accident, INCLUDING confident-exclude, which would silently
    drop a file for a transient read failure rather than failing open.

    `embedder_fingerprint` keys the prototype-vector cache. Production passes
    the exact admission realization. A custom caller that leaves it None uses
    only the scorer's in-memory vectors, without writing a guessed cache identity.
    """
    verdicts: list[FileVerdict] = []
    flagged: list[FileVerdict] = []

    scoreable: list[Candidate] = []
    samples: list[str] = []
    for c in unsure_candidates:
        sample = candidate_admission_sample(c)
        if sample is None or not sample.strip():
            v = FileVerdict(
                c.rel_path, 'admit', 'stage3',
                'fail-open: Stage-3 admission sample unreadable/empty -- '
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
            mode=DEFAULT_SCORING_MODE,
            bands=bands,
        )
        scores = scorer.score_batch(samples)
        for c, s in zip(scoreable, scores, strict=True):
            v = _prototype_verdict(c.rel_path, s, bands)
            if s.band not in ('admit', 'exclude'):
                flagged.append(v)
            verdicts.append(v)

    return verdicts, flagged


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _fail_open(candidates: list[Candidate], why: str) -> tuple[list[FileVerdict], list[FileVerdict]]:
    """Admit and flag files the teacher could not judge: a document is never dropped for that."""
    verdicts = [
        FileVerdict(candidate.rel_path, 'admit', 'fail-open', f'fail-open: {why}')
        for candidate in candidates
    ]
    return verdicts, verdicts


def _student_error_summary(errors: list[str]) -> str | None:
    """The first few per-file student errors, with a count of the rest."""
    if not errors:
        return None
    suffix = "" if len(errors) <= 3 else f"; +{len(errors) - 3} more"
    return "; ".join(errors[:3]) + suffix


@dataclass(frozen=True)
class _Judges:
    """Everything that decides a file apart from the file.

    The two entry points differ only in what they capture. Judging is this one
    path, so a file admitted alone meets the same policy, cache and fallbacks
    as one admitted in a full pass.
    """

    ignore_rules: WorkspaceIgnore
    bands: AdmissionBands
    embed_fn: EmbedFn | None
    embedder_fingerprint: str | None
    student_model: StudentModel | None
    reuse_decisions: bool
    decision_cache: AdmissionDecisionCache | None

    def judge(self, root: Path, inputs: AdmissionInputs, walker_excluded: Iterable[ExcludedPath]) -> AdmissionReport:
        """Decide every captured file and gather the verdicts for review."""
        by_path = {candidate.rel_path: candidate for candidate in inputs.candidates}
        stage1 = [stage1_classify(candidate, self.ignore_rules) for candidate in inputs.candidates]
        stage1_reasons = {verdict.rel_path: verdict.reason for verdict in stage1 if verdict.verdict == 'unsure'}
        student, load_error = self._student()
        student_fingerprint = None if student is None else str(student.fingerprint)
        effective_prototype_fingerprint = prototype_fingerprint(self.embedder_fingerprint)
        decided = reuse_or_decide(
            [by_path[rel_path] for rel_path in stage1_reasons],
            stage1_reasons,
            memory=decision_memory(
                student_fingerprint=student_fingerprint,
                prototype_fingerprint=effective_prototype_fingerprint,
                embedder_fingerprint=self.embedder_fingerprint,
                bands=self.bands,
                cache=self.decision_cache,
            ),
            replay=self.reuse_decisions,
            decide=lambda candidates: self._ask_models(candidates, student, stage1_reasons),
        )

        admitted = sorted(
            (replace(verdict, discovered_by='cascade') for verdict in decided.verdicts if verdict.verdict == 'admit'),
            key=lambda verdict: verdict.rel_path,
        )
        rejected = sorted(
            (*(verdict for verdict in stage1 if verdict.verdict == 'reject'),
             *(verdict for verdict in decided.verdicts if verdict.verdict != 'admit')),
            key=lambda verdict: verdict.rel_path,
        )
        return AdmissionReport(
            root=root,
            admitted=tuple(admitted),
            rejected=tuple(rejected),
            unsure=tuple(verdict for verdict in admitted if verdict.rel_path in decided.flagged),
            walker_excluded=tuple(walker_excluded),
            discovery_inventory=inputs.inventory,
            content_snapshot_store=inputs.content_store,
            prototype_fingerprint=effective_prototype_fingerprint,
            embedder_fingerprint=self.embedder_fingerprint,
            student_fingerprint=student_fingerprint,
            student_error=_student_error_summary(decided.errors) or load_error,
        )

    def _student(self) -> tuple[StudentModel | None, str | None]:
        """The student in force, or why the packaged one will not load.

        Its fingerprint is stamped even when Stage 1 decides a whole batch.
        Incremental reconciliation compares report identities across events;
        making the fingerprint depend on whether one batch happened to contain
        an abstention would turn a valid Stage-1-only add or delete into false
        policy drift.
        """
        if self.student_model is not None:
            return self.student_model, None
        try:
            return load_student_model(), None
        except Exception as exc:  # noqa: BLE001 - Stage 3 remains authoritative
            return None, f"packaged student unavailable: {exception_text.error_kind(exc)}"

    def _ask_models(
        self, candidates: list[Candidate], student: StudentModel | None, stage1_reasons: Mapping[str, str],
    ) -> ModelDecisions:
        """Run the student, then the teacher on whatever the student left.

        Every student shortcut, and every file the teacher flags, is surfaced
        for review.
        """
        if not candidates or student is None:
            shortcuts, abstained, errors = [], candidates, []
        else:
            shortcuts, abstained, errors = stage2_select_unsure(candidates, student, stage1_reasons=stage1_reasons)
        verdicts, flagged = self._ask_teacher(abstained)
        return ModelDecisions(
            [*shortcuts, *verdicts],
            {verdict.rel_path for verdict in (*shortcuts, *flagged)},
            errors,
        )

    def _ask_teacher(self, candidates: list[Candidate]) -> tuple[list[FileVerdict], list[FileVerdict]]:
        """Stage 3's verdicts and flags, failing open when the teacher is absent or fails."""
        if not candidates:
            return [], []
        if self.embed_fn is None:
            return _fail_open(candidates, 'no embedder available for the Stage-3 prototype gate')
        try:
            return stage3_admit_unsure(
                candidates,
                self.embed_fn,
                embedder_fingerprint=self.embedder_fingerprint,
                bands=self.bands,
            )
        except Exception as exc:  # noqa: BLE001 - the gate fails open and names the error in each verdict
            return _fail_open(candidates, f'Stage-3 prototype gate unavailable ({exception_text.error_kind(exc)})')


def classify_workspace(
    root: Path,
    *,
    embed_fn: EmbedFn | None = None,
    extra_skip_dirs: tuple[str, ...] = (),
    embedder_fingerprint: str | None = None,
    student_model: StudentModel | None = None,
    reuse_decisions: bool = True,
    decision_cache: AdmissionDecisionCache | None = None,
    capture_content_snapshot: bool = False,
    ignore_rules: WorkspaceIgnore | None = None,
    policy_hash: str | None = None,
    bands: AdmissionBands,
) -> AdmissionReport:
    """Run the full cascade over `root`, returning an operator-reviewable report.

    ``bands`` are the Stage-3 thresholds qualified for the embedder behind
    ``embed_fn``. Every caller supplies its configured embedder's bands,
    including planning paths that do not load the model.

    `embed_fn` is the lazy index-time teacher's `.embed`-style callable. The
    dependency-free Stage-2 student still runs when it is absent; only Stage-2
    abstentions take the Stage-3 fail-open path. A document is never dropped
    merely because the teacher failed to load.

    `embedder_fingerprint` identifies the embedder for the Stage-3
    prototype-vector cache; when a custom caller leaves it None, Stage 3
    caches vectors ephemerally rather than under a guessed key in the shared
    home cache (see `stage3_admit_unsure`).

    `capture_content_snapshot` is reserved for authoritative build resolves.
    It writes every walker candidate to a short-lived disk store so parsing and
    document date resolution consume the exact bytes admission hashed.
    Read-only discovery and daemon/watcher resolves leave it False and retain
    no corpus copy.

    `ignore_rules` is the composed, compiled ignore policy and `policy_hash`
    its canonical identity (`resolve_workspace_policy`). A direct caller that
    passes neither gets the packaged noise defaults with no policy identity —
    repository-local ignore files are never read.
    """
    root = resolved_logical_path(root)
    rules = ignore_rules if ignore_rules is not None else _fallback_ignore_rules(root)
    candidates, walker_excluded, traversal = discover_candidates_with_report(
        root, extra_skip_dirs=extra_skip_dirs, ignore_rules=rules,
    )
    inputs = snapshot_admission_inputs(
        root,
        candidates,
        capture_content_snapshot=capture_content_snapshot,
        policy_hash=policy_hash,
        ignore_files=rules.ignore_files(),
    )
    inputs = inputs._replace(inventory=replace(
        inputs.inventory,
        complete=inputs.inventory.complete and traversal.complete,
        error=inputs.inventory.error or traversal.error,
        directories_seen=traversal.directories_seen,
        files_seen=traversal.files_seen,
    ))
    judges = _Judges(rules, bands, embed_fn, embedder_fingerprint, student_model, reuse_decisions, decision_cache)
    return judges.judge(root, inputs, walker_excluded)


def classify_discovery_file(
    root: Path,
    path: Path,
    *,
    embed_fn: EmbedFn | None = None,
    extra_skip_dirs: tuple[str, ...] = (),
    embedder_fingerprint: str | None = None,
    student_model: StudentModel | None = None,
    reuse_decisions: bool = True,
    decision_cache: AdmissionDecisionCache | None = None,
    ignore_rules: WorkspaceIgnore | None = None,
    policy_hash: str | None = None,
    bands: AdmissionBands,
) -> AdmissionReport:
    """Run the production admission policy for one filesystem event.

    The result contains only ``path`` while retaining the same walker policy,
    byte snapshot, ignore-policy identity, student, semantic fallback, and
    exact decision cache used by a full workspace pass. No directory
    enumeration is performed.
    """
    root = resolved_logical_path(root)
    rules = ignore_rules if ignore_rules is not None else _fallback_ignore_rules(root)
    candidate, exclusion = consider_discovery_file(root, path, extra_skip_dirs=extra_skip_dirs, ignore_rules=rules)
    # One file's check reads only the ignore files on its path; the workspace
    # receipt keeps the full walk's list.
    inputs = snapshot_admission_inputs(
        root,
        [] if candidate is None else [candidate],
        capture_content_snapshot=False,
        policy_hash=policy_hash,
    )
    judges = _Judges(rules, bands, embed_fn, embedder_fingerprint, student_model, reuse_decisions, decision_cache)
    return judges.judge(root, inputs, [] if exclusion is None else [exclusion])
