"""Hardware wording uses actual device facts and discloses unavailable facts."""
from types import SimpleNamespace

import pytest

from daecore.inference import system
from tests._helpers.simulated_host import simulate_host


@pytest.mark.parametrize('response,expected', [('16384', '16 GiB'), ('unavailable', 'memory unavailable')])
def test_nvidia_memory_query_is_bound_to_the_named_adapter(monkeypatch, response, expected):
    simulate_host(monkeypatch, 'linux')
    calls = []
    monkeypatch.setattr(system, 'find_executable', lambda _: 'nvidia-smi')
    monkeypatch.setattr(system.subprocess, 'run', lambda command, **kw:
                        calls.append((command, kw)) or SimpleNamespace(returncode=0, stdout=response))
    rendered = '\n'.join(system.system_details(SimpleNamespace(gpu_detail='GPU 1: NVIDIA GeForce RTX 4080 (UUID: GPU-device-two)')))
    assert 'NVIDIA GeForce RTX 4080' in rendered and expected in rendered
    assert len(calls) == 1
    assert calls[0][0][1:3] == ['--id', 'GPU-device-two']
    assert calls[0][1]['timeout'] == 3


def test_missing_device_probe_stays_unknown_and_does_not_query_another_gpu(monkeypatch):
    simulate_host(monkeypatch, 'linux')
    monkeypatch.setattr(system.subprocess, 'run', lambda *a, **kw: pytest.fail('no device identity to query'))
    assert 'GPU: AMD Radeon detected' in system.system_details(SimpleNamespace(gpu_detail='AMD Radeon detected'))
    assert 'GPU: No supported GPU detected' in system.system_details(SimpleNamespace(gpu_detail=None))


def test_capacity_probe_failure_preserves_the_remaining_system_facts(monkeypatch):
    import psutil
    monkeypatch.setattr(psutil, 'cpu_count', lambda **kw: 8)
    def denied():
        raise OSError('unreadable capacity')
    monkeypatch.setattr(psutil, 'virtual_memory', denied)
    rows = system.system_details(None)
    assert any(row.startswith('Processor: ') and row.endswith(' · 8 cores') for row in rows)
    assert 'Memory: Unavailable' in rows
    assert 'GPU: Detection unavailable' in rows
