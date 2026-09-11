"""Human and machine rendering for the fixed Doctor checklist."""

from __future__ import annotations

import json
import sys

from daecore import term
from daecore.doctor.rendering import (
    area_line,
    check_lines,
    evidence_unproven,
    installation_paused,
    tally,
)
from daecore.doctor.standard.contracts import DoctorResult, DoctorVerdict

_DISABLED_NOTICE = (
    "Daecore is disabled on this machine: health proof is paused until `daecore enable`."
)


def _detail_lines(
    result: DoctorResult,
    *,
    verbose: bool,
    stream,
) -> list[str]:
    width = min(term.term_width(stream), 80)
    lines: list[str] = []
    if installation_paused(result.areas):
        lines.append(term.style(_DISABLED_NOTICE, "dim", stream=stream))
    for area in result.areas:
        unproven = evidence_unproven(area)
        lines.append(area_line(area.name, area.verdict, stream=stream, unproven=unproven))
        if area.verdict is DoctorVerdict.PASS:
            continue
        if unproven and not verbose:
            continue
        for check in area.checks:
            if check.verdict is DoctorVerdict.PASS:
                continue
            lines.extend(
                check_lines(
                    check,
                    width=width,
                    verbose=verbose,
                    stream=stream,
                )
            )
    if not verbose and any(evidence_unproven(area) for area in result.areas):
        lines.extend(term._wrap_text(
            'Health evidence needs refreshing. Run `daecore doctor --deep` for current checks.',
            width,
        ))
    return lines


def render_human(
    result: DoctorResult,
    *,
    verbose: bool = False,
    stream=None,
) -> None:
    output = stream or sys.stdout
    term.block(
        "\n".join(_detail_lines(result, verbose=verbose, stream=output)),
        stream=output,
    )
    only_unproven = (
        result.completed
        and any(evidence_unproven(area) for area in result.areas)
        and all(
            area.verdict is not DoctorVerdict.FAILED or evidence_unproven(area)
            for area in result.areas
        )
    )
    term.summary(
        tally(result.areas),
        elapsed=term._fmt_secs(result.duration_ms / 1000),
        ok=(
            None
            if result.verdict is DoctorVerdict.ATTENTION or only_unproven
            else result.verdict
            in {
                DoctorVerdict.PASS,
                DoctorVerdict.NOT_APPLICABLE,
            }
        ),
        stream=output,
    )


def render_json(result: DoctorResult, *, stream=None) -> None:
    output = stream or sys.stdout
    print(json.dumps(result.as_dict(), indent=2, sort_keys=False), file=output)


def render_connected(result: DoctorResult, *, stream=None) -> None:
    """Render Doctor as one subordinate row inside another lifecycle."""
    output = stream or sys.stdout
    status = (
        "fail"
        if result.verdict is DoctorVerdict.FAILED or not result.completed
        else "warn"
        if result.verdict is DoctorVerdict.ATTENTION
        else "ok"
    )
    term.step(
        status,
        "doctor",
        detail=tally(result.areas),
        elapsed=term._fmt_secs(result.duration_ms / 1000),
        stream=output,
    )


__all__ = ["render_connected", "render_human", "render_json"]
