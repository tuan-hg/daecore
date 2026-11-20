"""Run a file import in an isolated interpreter for publication crash tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    from daecore.config import load_config
    from daecore.relay_support import identity
    from daecore.retrieval import resource_posture
    from daecore.retrieval.build import residency as build_residency
    from daecore.transfer.import_flow import import_memories
    from tests._helpers.embedders import FakeEmbedder
    from tests._helpers.memory_capacity import roomy_build_memory
    from tests._helpers.model_stubs import model_free_release_stack

    identity.tcp_alive = lambda *_args, **_kwargs: False
    build_residency.capture_build_memory = roomy_build_memory
    from daecore.daemon.identity import runtime_fingerprint

    print(f'[runtime] {runtime_fingerprint()} {Path(resource_posture.__file__).parent.parent}', file=sys.stderr)
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    # Admitted exactly as the CLI dispatcher admits `daecore memory import`.
    (operation_type,) = CLI_ENTRYPOINT_OPERATION_TYPES['memory import']
    with model_free_release_stack(embedder=FakeEmbedder(dim=768)), operation_scope(operation_type, initiator=Initiator.CLI):
        outcome = import_memories(
            load_config(), file=Path(sys.argv[1]), enter_code=lambda *_: sys.stdin.readline().strip(),
            approve=lambda _: True, approve_link=lambda _: True,
            progress=lambda stage, detail: print(f'[{stage}] {detail}', file=sys.stderr),
        )
    print(json.dumps(outcome.to_dict(), sort_keys=True))
    return 0 if outcome.ok else 2


if __name__ == '__main__':
    from daecore.daemon import operation_hooks

    operation_hooks.install()
    raise SystemExit(main())
