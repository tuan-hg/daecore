"""Explicit capacity evidence for tests of consumers, independent of host probes."""
import time

from daecore.inference.memory_budget import Capacity


def roomy_build_memory(*_args, **_kwargs):
    """The same fixed build evidence in pytest and model-free child processes."""
    from daecore.inference.residency import BuildMemory, ModelNeed

    reading = Capacity('CPUExecutionProvider', 'test', 64 << 30, 0, 0, 0, 0,
                       64 << 30, 48 << 30, None, 'test', 1)
    need = ModelNeed(1 << 30)
    return BuildMemory(reading, reading, need, need, need, need)


def capacity(available=7 << 30, *, provider='CUDAExecutionProvider', resident=0, total=8 << 30,
             at=None, sources=('test',), adapter='test'):
    return Capacity(provider, adapter, total, None, None, 0, 0, available, available,
                    None, 'test' if available is not None else 'unknown',
                    time.perf_counter_ns() if at is None else at, resident, sources)


def build_memory(*, device=16 << 30, host=32 << 30, cpu=False,
                 embed=3 << 30, classifier=2 << 30):
    from daecore.inference.residency import BuildMemory, ModelNeed
    return BuildMemory(capacity(host, provider='CPUExecutionProvider'),
                       None if cpu else capacity(device), ModelNeed(embed), ModelNeed(classifier),
                       ModelNeed(embed), ModelNeed(classifier), 'cpu' if cpu else 'accelerator')
