"""Stage 4 — Compose: render gated candidates into a pedigree-tagged reminder.

Template-only (no mini-model). Each surfaced candidate renders with its
epistemic-class pedigree tag (so the agent calibrates trust) and an authority
prefix derived from its action_vector. Candidate text is untrusted relative to
the reminder frame — a stored record could contain the closing fence or
directive text — so it is neutralized (the reminder delimiters are escaped, as
``wrap_excerpt`` does for corpus excerpts) and each candidate's content is
capped to the remaining token budget (the structural ``- [tag] prefix`` is added
on top) so no single record can break out of, or flood, the reminder. Token
counting is a coarse chars/token estimate; the daemon enforces the real
per-session token budget upstream.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from daecore.salience.candidate import SalienceCandidate

_AUTHORITY_PREFIX = {
    'require': 'MUST: ',
    'guard': 'Caution: ',
    'recommend': 'Consider: ',
    'inform': '',
}
_CHARS_PER_TOKEN = 4
_DEFAULT_MAX_TOKENS = 500

# The fixed <system-reminder> open/close wrapper. Reserved against the budget so
# ``max_tokens`` bounds the TOTAL rendered reminder (wrapper + body), not just the
# body — the engine charges the whole reminder and budgets compose by the
# session's remaining tokens, so the wrapper must not ride for free.
_WRAPPER_CHARS = len('<system-reminder>\n') + len('\n</system-reminder>')

# Any attempt to open or close the reminder fence inside candidate content is
# neutralized so a stored record cannot break out of the trust boundary.
_FENCE_RE = re.compile(r'<\s*/?\s*system-reminder\s*>?', re.IGNORECASE)


def _authority_prefix(action_vector: str | None) -> str:
    return _AUTHORITY_PREFIX.get(action_vector or 'inform', '')


def _neutralize(text: str) -> str:
    return _FENCE_RE.sub(lambda m: m.group(0).replace('<', '&lt;').replace('>', '&gt;'), text)


def _render_line(candidate: SalienceCandidate, *, max_chars: int) -> str:
    tag = f"[{candidate.epistemic_class or 'unknown'}]"
    prefix = _authority_prefix(candidate.action_vector)
    content = _neutralize(' '.join((candidate.content or '').split()))
    if len(content) > max_chars:
        content = content[:max_chars].rstrip() + '…'
    return f"- {tag} {prefix}{content}".rstrip()


@dataclass(frozen=True)
class ComposedReminder:
    """Render output: the reminder text + the candidates that actually appear.

    The per-reminder budget can truncate the tail of the input, so ``rendered``
    is the subset the engine commits as fired — a truncated-away candidate
    leaves no phantom fire/dedup mark.
    """

    text: str = ''
    rendered: tuple[SalienceCandidate, ...] = ()


def render(
    candidates: Sequence[SalienceCandidate],
    *,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    chars_per_token: int = _CHARS_PER_TOKEN,
) -> ComposedReminder:
    """Render survivors as a pedigree-tagged ``<system-reminder>`` within budget,
    reporting exactly which candidates appear.

    ``max_tokens`` reserves the wrapper up front and caps each candidate's
    *content* to the remaining budget. This closes the gross overshoot — a budget
    too small for the wrapper renders nothing, not a full reminder — but the fit
    is NOT exact: the structural ``- [tag] prefix`` is added on top of the
    content cap, so the committed reminder can exceed ``max_tokens`` by at most
    one line's prefix overhead. That residual is bounded, one-time, and
    non-compounding (the next near-budget call clamps to zero remaining and
    renders nothing); the budget the daemon enforces upstream is the real cap.
    Content is fence-neutralized so no candidate can break out of the reminder.
    An empty input, a zero budget, or a budget too small for the wrapper renders
    the empty string with no candidates. ``chars_per_token`` must match the
    caller's token accounting so the cap and the charge share one ratio.
    """
    if not candidates:
        return ComposedReminder()
    budget_chars = max(0, max_tokens) * max(1, chars_per_token)
    lines: list[str] = []
    rendered: list[SalienceCandidate] = []
    used = _WRAPPER_CHARS  # reserve the wrapper so the budget bounds the whole reminder
    for candidate in candidates:
        remaining = budget_chars - used
        if remaining <= 0:
            break
        line = _render_line(candidate, max_chars=remaining)
        lines.append(line)
        rendered.append(candidate)
        used += len(line) + 1  # +1 for the newline join
    if not lines:
        return ComposedReminder()
    body = '\n'.join(lines)
    return ComposedReminder(f"<system-reminder>\n{body}\n</system-reminder>", tuple(rendered))


# The generic adoption nudge — a fixed, non-directive suggestion to use Daecore's
# recall/remember habit. It is NOT a stored record and carries no pedigree tag:
# it is a Consider:-style prompt, never a MUST. Frequency-capped by the gate's
# nudge cooldown so it never repeats within a window.
_NUDGE_TEXT = (
    '<system-reminder>\n'
    '- Consider: query Daecore (recall_*) for prior decisions, rules, or past '
    'failures relevant to this work, and remember durable insights as you go.\n'
    '</system-reminder>'
)


def render_nudge() -> str:
    """Return the fixed adoption-nudge reminder text.

    Pure and template-only — the gate decides *whether* to nudge (cooldown), the
    engine commits the cooldown; this only supplies the text.
    """
    return _NUDGE_TEXT


__all__ = ['ComposedReminder', 'render', 'render_nudge']
