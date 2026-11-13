"""Run the destination side in its own interpreter for crash drills.

Usage: ``python _receiver_process.py RECEIVE_FILE`` with the repository root
and ``src`` on ``PYTHONPATH``, as the transfer harness runs it. The process
resolves its home from ``DAECORE_HOME``; ``DAECORE_CRASHPOINT`` arms one
publication boundary. Model I/O and the host-memory residency probe are
replaced by the same offline stand-ins the in-process suite pins, so the index
rebuild never loads a release model and never depends on the drill host's free
memory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    from daecore.config import load_config
    from daecore.relay_support import identity
    from daecore.retrieval import resource_posture
    from daecore.retrieval.build import residency as build_residency
    from daecore.transfer.receiver import receive_continuity
    from tests._helpers.memory_capacity import roomy_build_memory
    from tests._helpers.model_stubs import model_free_release_stack

    identity.tcp_alive = lambda *_args, **_kwargs: False
    build_residency.capture_build_memory = roomy_build_memory
    from daecore.daemon.identity import runtime_fingerprint

    print(f'[runtime] {runtime_fingerprint()} {Path(resource_posture.__file__).parent.parent}', file=sys.stderr)
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    # Admitted exactly as the CLI dispatcher admits `daecore memory receive`.
    (operation_type,) = CLI_ENTRYPOINT_OPERATION_TYPES['memory receive']
    with model_free_release_stack(), operation_scope(operation_type, initiator=Initiator.CLI):
        outcome = receive_continuity(
            load_config(),
            receive_file=Path(sys.argv[1]),
            listen_host='127.0.0.1',
            listen_port=None,
            approve_transfer=lambda _presentation: True,
            progress=lambda stage, detail: print(f'[{stage}] {detail}', file=sys.stderr),
        )
    print(json.dumps(outcome.to_dict(), sort_keys=True))
    return 0 if outcome.ok else 2


if __name__ == '__main__':
    from daecore.daemon import admission_barriers

    admission_barriers.install()
    raise SystemExit(main())
