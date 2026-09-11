"""Deep progress and all-proof result rendering."""

from __future__ import annotations

import json
import sys

from daecore import term
from daecore.doctor.deep.contracts import DeepDoctorResult
from daecore.doctor.rendering import area_line, check_lines, evidence_unproven, tally
from daecore.doctor.standard.contracts import DoctorVerdict


def activity_label(stream=None) -> str:
    del stream
    return "Diagnosing . . ."


def deep_progress_factory(stream=None):
    """Return a total-aware factory for Deep's one scoped live row."""
    output = stream or sys.stderr

    def create(total: int):
        return term.Progress(
            activity_label(output),
            total,
            stream=output,
            gradient=("#3B82F6", "#22D3EE"),
        )

    return create


def render_human(result: DeepDoctorResult, *, verbose: bool = False, stream=None) -> None:
    output = stream or sys.stdout
    width = min(term.term_width(output), 80)
    term.header("Deep diagnosis", stream=output)
    lines: list[str] = []
    for area in result.areas:
        lines.append(area_line(area.name, area.verdict, stream=output, unproven=evidence_unproven(area)))
        for check in area.checks:
            lines.extend(
                check_lines(
                    check,
                    width=width,
                    verbose=verbose,
                    include_findings=True,
                    stream=output,
                )
            )
    term.block("\n" + "\n".join(lines), stream=output)
    if result.blocker is not None:
        term.panel(
            "blocked evidence",
            [
                ("owner", str(result.blocker["owner"])),
                (
                    "action",
                    str(result.blocker.get("action") or "No safe automatic action."),
                ),
            ],
            stream=output,
        )
    parts = [tally(result.areas), f"scan {result.scan.completeness.value}"]
    term.summary(
        " · ".join(parts),
        elapsed=term._fmt_secs(result.duration_ms / 1000),
        ok=(
            None
            if result.verdict is DoctorVerdict.ATTENTION
            else result.verdict
            in {
                DoctorVerdict.PASS,
                DoctorVerdict.NOT_APPLICABLE,
            }
        ),
        stream=output,
    )


def render_json(result: DeepDoctorResult, *, stream=None) -> None:
    print(json.dumps(result.as_dict(), indent=2), file=stream or sys.stdout)


__all__ = ["activity_label", "deep_progress_factory", "render_human", "render_json"]
