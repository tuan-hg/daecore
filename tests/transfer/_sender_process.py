"""Run one source-side transfer attempt in its own interpreter.

Usage: ``python _sender_process.py RECEIVE_FILE [approve|decline]``. The
process resolves its own home from ``DAECORE_HOME`` and its own key custody,
so a test can give the source a master key the destination never sees. The
typed outcome is printed as the last stdout line.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    from daecore.config import load_config
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.transfer.sender import send_continuity

    receive_file = Path(sys.argv[1])
    decision = sys.argv[2] if len(sys.argv) > 2 else 'approve'
    if decision == 'approve-window-one':
        from daecore.transfer import sender
        sender.SEND_WINDOW = 1
    # Admitted exactly as the CLI dispatcher admits `daecore memory send`.
    (operation_type,) = CLI_ENTRYPOINT_OPERATION_TYPES['memory send']
    with operation_scope(operation_type, initiator=Initiator.CLI):
        outcome = send_continuity(
            load_config(),
            receive_file=receive_file,
            approve_recipient=lambda _request: decision in {'approve', 'approve-window-one'},
            progress=lambda stage, detail: print(f'[{stage}] {detail}', file=sys.stderr),
        )
    try:
        import psutil

        peak = psutil.Process().memory_info().peak_wset / (1024 * 1024)
        print(f'[peak_rss_mb] {peak:.1f}', file=sys.stderr)
    except (ImportError, AttributeError):
        pass
    print(json.dumps(outcome.to_dict(), sort_keys=True))
    return 0 if outcome.ok else 2


if __name__ == '__main__':
    from daecore.daemon import admission_barriers

    admission_barriers.install()
    raise SystemExit(main())
