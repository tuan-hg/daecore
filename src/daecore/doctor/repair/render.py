"""Plain-language presentation for durable repair decisions and state."""
from __future__ import annotations

import sys

from daecore import term
from daecore.assurance.repair.engine import RepairWork
from daecore.doctor.repair.contracts import RepairCandidate


def render_candidate(candidate: RepairCandidate, *, stream=None) -> None:
    output = stream or sys.stdout
    recipe = candidate.binding.recipe
    copy = recipe.presentation
    term.section(copy.title, stream=output)
    term.block(copy.summary, stream=output)
    term.step("info", "Impact", detail=copy.impact, stream=output)
    term.step(
        "info",
        "Expected duration",
        detail=_duration(recipe.safety.max_duration_seconds),
        stream=output,
    )
    term.step("info", "Recovery", detail=copy.recovery, stream=output)
    for index, instruction in enumerate(copy.steps, start=1):
        term.step("info", f"Step {index}", detail=instruction, stream=output)


def render_work(work: RepairWork, title: str, *, stream=None) -> None:
    output = stream or sys.stdout
    detail = work.state.replace("-", " ")
    if work.reason_code:
        detail += f" ({work.reason_code.replace('_', ' ')})"
    term.step("info", title, detail=detail, stream=output)


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "No bounded estimate is available."
    return f"Up to {term._fmt_secs(seconds)}."


__all__ = ["render_candidate", "render_work"]
