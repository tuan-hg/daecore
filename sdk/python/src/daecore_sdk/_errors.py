"""The exception that every failed call raises."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

# What to do after an error: the instruction, who follows it ('agent' or 'operator'), and whether a retry can help.
NextStep = tuple[str, str, bool]

RUN_DOCTOR: NextStep = ('Run `daecore doctor`.', 'operator', False)


class DaecoreError(Exception):
    """A call to Daecore failed. Print the error to see what went wrong and what to do next.

    Attributes:
        code: A short name for the problem, such as ``turned_off``.
        message: What went wrong.
        action: What to do next.
        action_by: Who should do it: ``agent`` for your program, ``operator`` for the person who runs Daecore.
        retryable: Whether the same call can succeed later.
        unconfirmed: Whether the call may have saved a change even though it failed. If ``retryable`` is also true,
            you can safely make the same call again.
        retry_after_ms: How long to wait before a retry, if Daecore said so. The failed call changed nothing.
        field: The argument that caused the error, if there is one.
        reply: The complete error that Daecore sent, or ``None`` if the error comes from this package.
    """

    def __init__(self, code: str, message: str, next_step: NextStep = RUN_DOCTOR, *, unconfirmed: bool = False,
                 field: str | None = None, retry_after_ms: int | None = None,
                 reply: dict[str, Any] | None = None) -> None:
        super().__init__(code, message)
        self.code = code
        self.message = message
        self.action, self.action_by, self.retryable = next_step
        self.unconfirmed = unconfirmed
        self.field = field
        self.retry_after_ms = retry_after_ms
        self.reply = reply

    def __str__(self) -> str:
        return f'{self.message} {self.action}'.strip()


def error_from_daecore(message: str, fields: Mapping[str, Any], reply: Mapping[str, Any] | None = None) -> DaecoreError:
    """Convert an error that Daecore sent.

    Every error that Daecore itself raises has a code. Without one, it is unknown whether the call ran.
    """
    has_code = 'code' in fields
    return DaecoreError(
        fields.get('code', 'protocol_error'), message,
        (fields.get('action', RUN_DOCTOR[0]), fields.get('action_by', RUN_DOCTOR[1]),
         has_code and fields.get('retryable', False)),
        unconfirmed=fields.get('unconfirmed', not has_code), field=fields.get('field'),
        retry_after_ms=fields.get('retry_after_ms'), reply=dict(fields if reply is None else reply),
    )
