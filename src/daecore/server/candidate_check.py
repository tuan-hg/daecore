"""Prove, inside a staged runtime, that it can serve the live installation.

The process staging a runtime still has its own release imported, so it runs
this module in the candidate's interpreter (``python -I -m
daecore.server.candidate_check``) with the live home in ``DAECORE_HOME``. The
checks read saved state and change nothing. The answer is exactly one JSON
object on stdout: ``{"schema_version": 1, "ok": true}``, or ``"ok": false``
with the failed ``check`` and its ``error``, and a nonzero exit.

An updater from one release runs this module in the next, so the module name,
its empty argument list and that answer stay stable; fields are only added.
"""
from __future__ import annotations

import contextlib
import json
import sys

from daecore import exception_text

CANDIDATE_CHECK_SCHEMA = 1


def _stored_state() -> None:
    from daecore.config import load_daemon_config
    from daecore.daemon.candidate_checks import validate_runtime_state_compatibility

    validate_runtime_state_compatibility(load_daemon_config())


def _server_import() -> None:
    from mcp.server.mcpserver import MCPServer

    from daecore.agent_use.features import AgentFeatures
    from daecore.server.application import create_application

    for installed in (False, True):
        server = create_application(AgentFeatures(classifier_installed=installed))
        if not isinstance(server, MCPServer):
            raise RuntimeError('the server factory did not build an MCP server')


# Saved state first, so a key-access or schema refusal names its file before
# any server import can fail.
_CHECKS = (('stored-state compatibility', _stored_state), ('server import', _server_import))


def run_checks() -> dict[str, object]:
    for label, check in _CHECKS:
        try:
            check()
        except Exception as exc:  # noqa: BLE001 - every refusal becomes the answer
            return {'schema_version': CANDIDATE_CHECK_SCHEMA, 'ok': False,
                    'check': label, 'error': exception_text.reason(exc)}
    return {'schema_version': CANDIDATE_CHECK_SCHEMA, 'ok': True}


def main(argv: list[str] | None = None) -> int:
    from daecore.daemon import admission_barriers

    admission_barriers.install()
    args = sys.argv[1:] if argv is None else argv
    if args:
        answer = {'schema_version': CANDIDATE_CHECK_SCHEMA, 'ok': False,
                  'check': 'arguments', 'error': 'the candidate check takes no arguments'}
    else:
        # Only the answer reaches stdout; anything a check prints goes to stderr.
        with contextlib.redirect_stdout(sys.stderr):
            answer = run_checks()
    print(json.dumps(answer))
    return 0 if answer['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
