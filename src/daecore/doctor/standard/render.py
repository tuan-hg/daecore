"""Human and machine rendering for the fixed Doctor checklist."""

from __future__ import annotations

import json
import sys

from daecore import term
from daecore.doctor.guidance import action_for_reason
from daecore.doctor.rendering import (
    area_line,
    check_lines,
    installation_paused,
    summary_status,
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
    refresh_actions: dict[str, None] = {}
    if installation_paused(result.areas):
        lines.append(term.style(_DISABLED_NOTICE, "dim", stream=stream))
    for area in result.areas:
        lines.append(area_line(area, stream=stream))
        if area.verdict is DoctorVerdict.PASS:
            continue
        for check in area.checks:
            if check.verdict is DoctorVerdict.PASS:
                continue
            if check.evidence_gap and not verbose:
                action = check.action or action_for_reason(check.reason_code)
                if action:
                    refresh_actions[action] = None
                continue
            lines.extend(
                check_lines(
                    check,
                    width=width,
                    verbose=verbose,
                    stream=stream,
                )
            )
    if refresh_actions:
        lines.extend(term._wrap_text("Health evidence needs refreshing.", width))
        for action in refresh_actions:
            lines.extend(term._wrap_text(f"Action: {action}", width))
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
    status = summary_status(result.areas, result.verdict, completed=result.completed)
    term.summary(
        tally(result.areas),
        elapsed=term._fmt_secs(result.duration_ms / 1000),
        ok={"warn": None, "ok": True, "fail": False}[status],
        stream=output,
    )


def render_json(result: DoctorResult, *, stream=None) -> None:
    output = stream or sys.stdout
    print(json.dumps(result.as_dict(), indent=2, sort_keys=False), file=output)


def render_connected(result: DoctorResult, *, stream=None) -> None:
    """Render Doctor as one subordinate row inside another lifecycle."""
    output = stream or sys.stdout
    status = summary_status(result.areas, result.verdict, completed=result.completed)
    term.step(
        status,
        "doctor",
        detail=tally(result.areas),
        elapsed=term._fmt_secs(result.duration_ms / 1000),
        stream=output,
    )


__all__ = ["render_connected", "render_human", "render_json"]
