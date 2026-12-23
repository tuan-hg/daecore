"""Write and read log lines sealed with a test telemetry key."""
from __future__ import annotations

import json

_TELEMETRY_TEST_KEY = b'k' * 32


def pin_telemetry_key() -> bytes:
    from daecore.observability.telemetry_seal import configure_telemetry_key

    configure_telemetry_key(_TELEMETRY_TEST_KEY)
    return _TELEMETRY_TEST_KEY


def sealed_line(payload: dict) -> str:
    from daecore.observability.telemetry_seal import seal_line

    return seal_line(json.dumps(payload), pin_telemetry_key()) + '\n'


def log_rows(path):
    from daecore.observability.telemetry_seal import is_sealed_line, open_line

    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        if is_sealed_line(line):
            opened = open_line(line, pin_telemetry_key())
            assert opened is not None, 'sealed test line must open with the pinned key'
            line = opened
        rows.append(json.loads(line))
    return rows
