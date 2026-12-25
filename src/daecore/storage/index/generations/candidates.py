"""The index file that the next build writes: a stopped build's to continue, or a new one."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore.storage.index import pointer as _pointer
from daecore.storage.index.generations.retention import (
    numeric_generations,
    remove_generation_family,
)
from daecore.storage.index.pointer import GenerationActivationError


class GenerationCandidateExistsError(RuntimeError):
    """A non-adopting producer would overwrite an unserved candidate."""


@dataclass(frozen=True)
class CandidateAdoption:
    """Result of acquiring the next unserved generation target."""

    target: Path
    adopted: bool
    quarantined: tuple[Path, ...]


def begin_generation(base: str | Path) -> Path:
    """Reserve the next generation's target path (cleared of any orphan).

    The returned path is a plain filename the builder writes into; nothing is
    visible to readers until :func:`commit_generation` flips the pointer.

    An activated but missing/corrupt pointer remains a hard read failure, but
    must not make a full rebuild impossible. In that recovery state every
    extant generation is unreadable dead weight (reads fail closed), so they
    are reclaimed here — otherwise repeated failed recovery attempts accrete
    one full-size copy each, starving the disk the recovery build needs.
    Allocation still advances past the highest number ever seen, reclaimed or
    not: a straggler that keeps an old file alive can never collide with the
    new build, and numbering stays monotonic. The caller's generation lease
    (which also excludes concurrent builders from this reclaim) then permits a
    verified pointer replacement to heal the installation without ever serving
    the direct base file.
    """
    base = Path(base)
    try:
        ptr = _pointer.read_pointer(base)
    except GenerationActivationError:
        extant = numeric_generations(base)
        _unlink_generation_set(path for _, path in extant)
        n = max((g for g, _ in extant), default=0) + 1
    else:
        n = (ptr.generation if ptr is not None else 0) + 1
    target = _pointer.generation_path(base, n)
    for result in remove_generation_family(base, target):
        if result.status not in {'removed', 'absent'}:
            raise RuntimeError(f'daecore: cannot clear orphan generation file {result.path}: {result.reason}')
    return target


def next_generation_candidate(base: str | Path) -> Path | None:
    """Return the pointer-relative unserved candidate when one exists."""
    candidate = _next_generation_target(Path(base))
    return candidate if candidate is not None and file_probe.path_exists(candidate) else None


def _next_generation_target(base_path: Path) -> Path | None:
    try:
        pointer = _pointer.read_pointer(base_path)
    except GenerationActivationError:
        return None
    generation = (pointer.generation if pointer is not None else 0) + 1
    return _pointer.generation_path(base_path, generation)


def refuse_next_generation_candidate(base: str | Path) -> None:
    """Preserve resumable work before a producer that cannot adopt it."""
    candidate = next_generation_candidate(base)
    if candidate is None:
        return
    raise GenerationCandidateExistsError(
        f"unserved index candidate {candidate.name} already exists; run a full "
        "`daecore refresh --all` to resume or quarantine it before this operation"
    )


def adopt_or_begin_generation(
    base: str | Path,
    *,
    adopt_probe: Callable[[Path], bool],
) -> CandidateAdoption:
    """Adopt a compatible next candidate or quarantine it and start fresh.

    The caller must hold :func:`generation_lease`. The probe owns build-schema
    interpretation and returns true only after proving that the candidate can
    safely resume. Probe exceptions are deliberately propagated: an unavailable
    key service or other environmental failure is not evidence that a candidate
    is corrupt and must never cause deletion or quarantine.
    """
    base_path = Path(base)
    candidate = _next_generation_target(base_path)
    if candidate is None:
        # The recovery allocation policy in begin_generation is intentionally
        # unchanged. With an unusable served pointer there is no trustworthy
        # pointer-relative candidate to adopt.
        return CandidateAdoption(
            target=begin_generation(base_path),
            adopted=False,
            quarantined=(),
        )

    from daecore.storage.index.diagnostics import quarantine, resume_source

    resumed = resume_source(base_path, candidate)
    if not file_probe.path_exists(candidate):
        return CandidateAdoption(
            target=begin_generation(base_path),
            adopted=False,
            quarantined=resumed,
        )
    if adopt_probe(candidate):
        return CandidateAdoption(
            target=candidate,
            adopted=True,
            quarantined=resumed,
        )

    quarantined = quarantine(base_path, candidate, reason='Candidate did not pass the current build adoption check.')
    return CandidateAdoption(
        target=begin_generation(base_path),
        adopted=False,
        quarantined=(*resumed, *quarantined),
    )


def _unlink_generation_set(victims) -> int:
    return sum(result.status == 'removed' for victim in victims for result in remove_generation_family(_pointer.logical_index_base(victim), victim))
