"""The index file that the next build writes: a stopped build's to continue, or a new one."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore.storage.index.generations.retention import (
    numeric_generations,
    remove_generation_family,
)
from daecore.storage.index.pointer import GenerationActivationError, generation_path, read_pointer


class GenerationCandidateExistsError(RuntimeError):
    """A non-adopting producer would overwrite an unserved candidate."""


@dataclass(frozen=True)
class CandidateAdoption:
    """Result of acquiring the next unserved generation target."""

    target: Path
    adopted: bool
    quarantined: tuple[Path, ...]


def begin_generation(base: str | Path) -> Path:
    """Reserve the next generation's file name, cleared of any orphan.

    The builder writes into it, and no reader sees it until ``commit_generation``
    moves the pointer. The caller holds the generation lease.

    An activated but unusable pointer must not make a full rebuild impossible.
    Reads refuse every generation then, so all of them are reclaimed here:
    failed recovery attempts would otherwise add a full copy each and fill the
    disk that the recovery build needs. The number still passes the highest one
    seen, so a straggler that keeps an old file alive never meets the new build.
    It also passes the one that the pointer names: a new file under the name of
    the lost one would be served from its first moment, half built.
    """
    base = Path(base)
    try:
        selected = read_pointer(base)
        number = 1 if selected is None else selected.generation + 1
    except GenerationActivationError as lost:
        extant = numeric_generations(base)
        for _number, path in extant:
            list(remove_generation_family(base, path))
        number = max([lost.named, *(number for number, _path in extant)]) + 1
    target = generation_path(base, number)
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
        selected = read_pointer(base_path)
    except GenerationActivationError:
        return None
    return generation_path(base_path, 1 if selected is None else selected.generation + 1)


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
    from daecore.storage.index.diagnostics import quarantine, resume_source

    base = Path(base)
    aside: tuple[Path, ...] = ()
    # While the pointer is unusable there is no candidate to trust, and begin_generation starts over.
    if (candidate := _next_generation_target(base)) is not None:
        aside = resume_source(base, candidate)
        if file_probe.path_exists(candidate):
            if adopt_probe(candidate):
                return CandidateAdoption(target=candidate, adopted=True, quarantined=aside)
            aside = (*aside, *quarantine(base, candidate, reason='Candidate did not pass the current build adoption check.'))
    return CandidateAdoption(target=begin_generation(base), adopted=False, quarantined=aside)
