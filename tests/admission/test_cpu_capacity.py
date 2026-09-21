"""CPU topology must not overrule a narrower process allocation."""
from types import SimpleNamespace

import pytest

from daecore import cpu_capacity


@pytest.mark.parametrize(("host", "allowed", "expected"), [
    (20, [2, 3], 2), (4, [0, 1, 2, 3, 4], 4),
    (None, [4, 5, 6], 3), (None, [], 1), (6, [], 6),
])
def test_available_cpu_count_uses_the_narrowest_known_allocation(monkeypatch, host, allowed, expected):
    import psutil

    monkeypatch.setattr(cpu_capacity.os, "cpu_count", lambda: host)
    monkeypatch.setattr(psutil, "Process", lambda: SimpleNamespace(cpu_affinity=lambda: allowed))
    assert cpu_capacity.available_cpu_count() == expected


@pytest.mark.parametrize('failure', [OSError, RuntimeError])
def test_unavailable_affinity_uses_the_host_count_with_a_diagnostic(monkeypatch, caplog, failure):
    import psutil

    def unavailable():
        raise failure("affinity unavailable")

    monkeypatch.setattr(cpu_capacity.os, "cpu_count", lambda: 3)
    monkeypatch.setattr(psutil, "Process", unavailable)
    assert cpu_capacity.available_cpu_count() == 3
    assert 'CPU affinity could not be read; using the host CPU count' in caplog.text
    assert any(record.exc_info and record.exc_info[0] is failure for record in caplog.records)


@pytest.mark.parametrize('unsupported', ['missing', 'not_implemented'])
def test_expected_platform_affinity_absence_is_quiet(monkeypatch, caplog, unsupported):
    import psutil

    def unavailable():
        raise NotImplementedError

    process = SimpleNamespace() if unsupported == 'missing' else SimpleNamespace(cpu_affinity=unavailable)
    monkeypatch.setattr(psutil, 'Process', lambda: process)
    monkeypatch.setattr(cpu_capacity.os, 'cpu_count', lambda: 6)
    assert cpu_capacity.available_cpu_count() == 6
    assert not caplog.records
