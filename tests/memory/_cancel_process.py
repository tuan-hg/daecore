"""A real isolated writer used by cancellation durability and handoff tests."""
from __future__ import annotations

import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from daecore.memory.correction import revert_correction
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import INTERNAL_OPERATION_TYPES
from daecore.operations.runtime import operation_scope


def main():
    root = Path(sys.argv[1])
    config = SimpleNamespace(memory_root=root / '.daecore' / 'memory', repo_root=root)
    with operation_scope(INTERNAL_OPERATION_TYPES['canonical-store-mutation'], initiator=Initiator.INTERNAL):
        with closing(MemoryStore(config)) as store:
            print('ready', flush=True)
            revert_correction(store, sys.argv[2])
            print('canceled', flush=True)


if __name__ == '__main__':
    from daecore.daemon import admission_barriers

    admission_barriers.install()
    main()
