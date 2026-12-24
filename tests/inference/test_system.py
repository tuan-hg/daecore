"""Hardware wording uses actual device facts and discloses unavailable facts."""
from types import SimpleNamespace

import pytest

from daecore.inference import system
from tests._helpers.simulated_host import simulate_host


@pytest.mark.parametrize('response,expected', [('16384', ' · 16 GiB'), ('unavailable', '')])
def test_nvidia_memory_query_is_bound_to_the_named_adapter(monkeypatch, response, expected):
    simulate_host(monkeypatch, 'linux')
    calls = []
    monkeypatch.setattr(system, 'find_executable', lambda _: 'nvidia-smi')
    monkeypatch.setattr(system.subprocess, 'run', lambda command, **kw:
                        calls.append((command, kw)) or SimpleNamespace(returncode=0, stdout=response))
    rendered = '\n'.join(system.system_details(SimpleNamespace(gpu_detail='GPU 1: NVIDIA GeForce RTX 4080 (UUID: GPU-device-two)')))
    assert rendered.endswith('GPU: NVIDIA GeForce RTX 4080' + expected)
    assert len(calls) == 1
    assert calls[0][0][1:3] == ['--id', 'GPU-device-two']
    assert calls[0][1]['timeout'] == 3


@pytest.mark.parametrize('reported,shown', [
    ('12th Gen Intel(R) Core(TM) i7-12700F', 'Intel Core i7-12700F'),
    ('Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz', 'Intel Core i7-9750H'),
    ('Intel(R) Core(TM) Ultra 7 155H', 'Intel Core Ultra 7 155H'),
    ('AMD Ryzen 9 7950X 16-Core Processor', 'AMD Ryzen 9 7950X'),
    ('AMD Ryzen 7 PRO 7840U w/ Radeon 780M Graphics', 'AMD Ryzen 7 PRO 7840U w/ Radeon 780M Graphics'),
    ('Apple M3 Pro', 'Apple M3 Pro'), ('Processor', 'Processor'),
])
def test_a_processor_is_shown_by_its_plain_name(reported, shown):
    assert system.plain_name(reported) == shown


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
