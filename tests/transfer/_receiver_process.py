"""Run the destination side in its own interpreter for crash drills.

Usage: ``python _receiver_process.py RECEIVE_FILE``. The process resolves its
home from ``DAECORE_HOME``; ``DAECORE_CRASHPOINT`` arms one publication
boundary. Model I/O and the host-memory residency probe are replaced by the
same offline stand-ins the in-process suite pins, so the index rebuild never
loads a release model and never depends on the drill host's free memory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    from daecore.config import load_config
    from daecore.inference.accelerator import MemorySnapshot
    from daecore.operations import resource_posture
    from daecore.retrieval import indexer
    from daecore.retrieval.build import pipeline
    from daecore.scripts import mcp_launcher
    from daecore.transfer import receive_continuity
    from tests._helpers.model_stubs import model_free_release_stack

    roomy = MemorySnapshot(
        vram_total_mb=49152.0,
        vram_free_mb=40960.0,
        vram_source='test-roomy',
        ram_total_mb=65536.0,
        ram_available_mb=49152.0,
        ram_source='test-roomy',
    )
    mcp_launcher.daemon_endpoint_alive = lambda *_args, **_kwargs: False
    for module in (indexer, pipeline, resource_posture):
        module.probe_memory_snapshot = lambda **_k: roomy
    from daecore.daemon.identity import runtime_fingerprint

    print(f'[runtime] {runtime_fingerprint()} {Path(indexer.__file__).parent.parent}', file=sys.stderr)
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import _cli_types
    from daecore.operations.runtime import operation_scope

    # Admitted exactly as the CLI dispatcher admits `daecore store import`.
    (operation_type,) = _cli_types('store import')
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
    raise SystemExit(main())
