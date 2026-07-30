"""Interactive confirmation at the terminal boundary.

The richer prompt widgets (``ask``/``choose``/``typed_confirm``) live in the
``_prompt`` satellite; this module holds the dependency-free yes/no gate that
mutating verbs call before proceeding.
"""
from __future__ import annotations

import sys

from daecore.term.live_region import (
    _resume_lifecycle_rail,
    _suspend_lifecycle_rail,
)


def confirm(
    prompt: str,
    *,
    default: bool = False,
    assume_yes: bool = False,
    stream=None,
    input_fn=None,
) -> bool:
    """Ask a yes/no question on the terminal. ASCII-only, dependency-free.

    `assume_yes` (the `--yes` flag) returns True without prompting. On a
    non-interactive stream WITHOUT `assume_yes` and without an injected
    `input_fn`, this raises `RuntimeError` rather than hang on a dead stdin —
    the caller is expected to surface "pass --yes to proceed". `input_fn` is
    an injection seam for tests; when set, the TTY check is skipped.
    """
    out = stream if stream is not None else sys.stderr
    if assume_yes:
        return True
    if input_fn is None:
        try:
            is_tty = bool(sys.stdin.isatty())
        except Exception:  # noqa: BLE001 — a stream without isatty is non-interactive
            is_tty = False
        if not is_tty:
            raise RuntimeError(
                'refusing to prompt for confirmation on a non-interactive '
                'stream; pass --yes to proceed without confirmation'
            )
        input_fn = input
    suffix = '[Y/n]' if default else '[y/N]'
    token = _suspend_lifecycle_rail(out)
    try:
        out.write(f'{prompt} {suffix} ')
        out.flush()
        try:
            raw = (input_fn() or '').strip().lower()
        except EOFError as exc:
            raise RuntimeError(
                'refusing to prompt for confirmation: input stream closed; '
                'pass --yes to proceed without confirmation'
            ) from exc
    finally:
        _resume_lifecycle_rail(token)
    if not raw:
        return default
    return raw in ('y', 'yes')
