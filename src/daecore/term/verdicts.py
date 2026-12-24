"""How a flow closes: its verdict and the note beneath it, and whether an interruption was already told."""
from __future__ import annotations

import sys
import time
from contextvars import ContextVar
from dataclasses import dataclass

from daecore.term.capabilities import live_width
from daecore.term.formatting import fmt_secs
from daecore.term.output import emit_text, is_terminal
from daecore.term.rendering import COMMAND_STARTED, verdict_line
from daecore.term.safety import safe_text
from daecore.term.styled_text import as_sentence, marked, with_elapsed, with_reason
from daecore.term.wrapping import visible_len, wrap_copy, wrap_row

# Each closing state's mark, in the shared vocabulary, and its default words.
# Any other state closes with its own name and no mark.
_VERDICTS = {
    'ready': ('complete', 'Ready'),
    'memory-ready': ('complete', 'Memory ready'),
    'complete': ('complete', 'Complete'),
    'partial': ('partial', 'Needs attention'),
    'interrupted': ('interrupted', 'Cancelled'),
    'failed': ('failed', 'Failed'),
    'skip': ('skip', 'Skipped'),
}

_INTERRUPT_RECEIPT: ContextVar[bool] = ContextVar('daecore_interrupt_receipt', default=False)


def _mark_interrupt_receipt() -> None:
    _INTERRUPT_RECEIPT.set(True)


def reset_interrupt_receipt() -> None:
    _INTERRUPT_RECEIPT.set(False)


def consume_interrupt_receipt() -> bool:
    rendered = _INTERRUPT_RECEIPT.get()
    _INTERRUPT_RECEIPT.set(False)
    return rendered


def succeeded(status: str) -> bool:
    return _VERDICTS.get(status, ('', ''))[0] == 'complete'


@dataclass(frozen=True)
class Verdict:
    """How a command ended: its state, its time, its own words and what a reader should know with them. ``also`` stands
    on the same line without the result's colour."""

    status: str
    elapsed: str
    title: str | None = None
    detail: str | None = None
    also: str = ''

    def _line(self, stream) -> str:
        outcome, words = _VERDICTS.get(self.status, (None, self.status.replace('-', ' ').capitalize()))
        result = verdict_line(outcome, self.title or words, stream)
        return with_elapsed(with_elapsed(result, self.also, stream), self.elapsed, stream)

    def lines(self, stream, *, beside: bool) -> list[str]:
        """The verdict with its detail beneath it as a sentence, or ``beside`` it while the row holds both."""
        tty, width = is_terminal(stream), live_width(stream)
        line, detail = self._line(stream), self.detail
        inline = with_reason(line, detail, stream)
        # Captured output keeps the result one complete line, as on a wide terminal.
        if beside and (not tty or visible_len(inline) <= width):
            line, detail = inline, None
        # Titles may be outcome-specific; wrap under the verdict, never drop words.
        rows = [wrap_row(line, width, hang='  ') if tty else line]
        if detail:
            room = max(8, width - 2) if tty else 0
            rows.extend('  ' + marked(chunk, ('dim',), stream) for chunk in wrap_copy(as_sentence(detail), room))
        return rows


def cancelled(note: str = '', *, stream=None) -> None:
    """Close a command stopped outside a titled flow, by Ctrl-C or a declined plan.

    One result line after a blank one, as restart's reads: ``‒ Cancelled``,
    the command's time, and ``note``, what survived, beside it while it fits.
    Output defaults to stderr, because stdout may be piped data.
    """
    s = stream if stream is not None else sys.stderr
    started = COMMAND_STARTED.get()
    elapsed = fmt_secs(max(0.0, time.monotonic() - started)) if started is not None else ''
    verdict = Verdict('interrupted', elapsed, detail=safe_text(note).strip() or None)
    emit_text(s, '\n' + '\n'.join(verdict.lines(s, beside=True)) + '\n')
