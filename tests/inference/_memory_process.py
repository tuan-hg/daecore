"""One child publishes a footprint, then waits for its test-owned release file."""
import json
import os
import sys
import time
from pathlib import Path

from daecore.inference.execution import MODEL_SCHEDULER
from daecore.inference.hardware import CPU_PROVIDER, CUDA_PROVIDER
from daecore.inference.memory_budget import MEMORY_BUDGET, DeviceMemory


def main():
    root, label = Path(sys.argv[1]), sys.argv[2]
    own = int(sys.argv[3])
    provider = CPU_PROVIDER if sys.argv[4:] == ['ram'] else CUDA_PROVIDER
    with MODEL_SCHEDULER.hold():
        before = DeviceMemory(provider, 'shared-adapter', 10000, 6000, None, 0, ('fake',))
        after = DeviceMemory(provider, 'shared-adapter', 10000, 6000, None, own, ('fake',))
        MEMORY_BUDGET.publish(provider, before, after, session=label, model=label, fallback=None)
    # The test reads this file as soon as it exists, so it must appear whole.
    pending = root / (label + '.pending')
    pending.write_text(json.dumps({'pid': os.getpid()}))
    pending.replace(root / (label + '.ready'))
    deadline = time.monotonic() + 15
    while not (root / (label + '.release')).exists():
        if time.monotonic() > deadline:
            raise TimeoutError('test did not release footprint child')
        time.sleep(.005)


if __name__ == '__main__':
    from daecore.daemon import operation_hooks

    operation_hooks.install()
    main()
