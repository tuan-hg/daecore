"""The crash log: the full traceback behind a failure people saw in one line."""
from __future__ import annotations

import io
import re
import traceback


def write_crash_log(exc: BaseException, argv: list[str]) -> str | None:
    """Append ``exc``'s traceback to the crash log and return the log's path.

    ``argv`` is the command line after the program name. Only its first word
    and its option names are recorded; positional values can hold memory text.
    Best-effort: a failure to write never masks the original error.
    """
    try:
        from daecore import exception_text
        from daecore.observability.rotate import append_with_rotation
        from daecore.paths import home

        # Appending creates a missing home through its control path, private from the start.
        path = home() / 'cli-crash.log'
        raw_command = argv[0] if argv else ''
        command = raw_command if re.fullmatch(r'[A-Za-z0-9_-]{1,64}', raw_command) else '<redacted>'
        flags = [token.partition('=')[0] for token in argv if token.startswith('-')]
        payload = io.StringIO()
        payload.write(
            f'\n--- {exception_text.diagnostic_text(exc)} | '
            f'command: {command} | argc: {len(argv)} | flags: {flags} ---\n'
        )
        traceback.print_exception(exc, file=payload)
        # One serialized write keeps concurrent traceback blocks intact; the
        # shared bounded-log policy prevents crash diagnostics growing forever.
        append_with_rotation(path, payload.getvalue())
        return str(path)
    except Exception:  # noqa: BLE001 - logging failure must preserve the original command error
        return None
