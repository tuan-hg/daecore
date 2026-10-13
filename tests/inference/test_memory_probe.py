"""Memory-snapshot probe tests: ladder order, never-raise, TTL memo, kill switch.

The probe shells out and imports optional native libs, so faults are injected by
monkeypatching each rung's internals (a fake ``pynvml`` module, a fake
``subprocess.run``) never by requiring real hardware. The one whole-rung fault retains its
private seam to prove the outer containment boundary. Cache reset uses the
published refresh operation with probing disabled.
"""
from __future__ import annotations

import sys
import types

import pytest

from daecore.inference import hardware
from daecore.inference.hardware import MemorySnapshot
from daecore.relay_support import startup


@pytest.fixture(autouse=True)
def isolated_probes(monkeypatch):
    """No hardware or shell probe may escape the library fakes."""
    monkeypatch.setitem(sys.modules, "pynvml", None)
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(
        virtual_memory=lambda: _raise(RuntimeError("unavailable")),
    ))
    monkeypatch.setattr(startup, "find_executable", lambda _name: None)
    monkeypatch.setattr(hardware.subprocess, "run", lambda *_a, **_k: pytest.fail("unconfigured shell"))
    with monkeypatch.context() as patch:
        patch.setenv("DAECORE_RESIDENCY_PROBE", "off")
        hardware.probe_memory_snapshot(refresh=True)
    yield
    with monkeypatch.context() as patch:
        patch.setenv("DAECORE_RESIDENCY_PROBE", "off")
        hardware.probe_memory_snapshot(refresh=True)


def _shell_probes(monkeypatch, *, smi=None, registry=None):
    monkeypatch.setattr(hardware, "sys", types.SimpleNamespace(platform="win32"))
    executables = {"nvidia-smi": smi, "powershell": registry}
    monkeypatch.setattr(startup, "find_executable", lambda name: name if executables.get(name) else None)
    calls = []

    def run(args, **_kwargs):
        calls.append(args)
        return types.SimpleNamespace(returncode=0, stdout=executables[args[0]])

    monkeypatch.setattr(hardware.subprocess, "run", run)
    return calls


def _ram(monkeypatch, total, available):
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(
        virtual_memory=lambda: types.SimpleNamespace(
            total=total * 1024 ** 2, available=available * 1024 ** 2,
        ),
    ))


def _raise(exc):
    raise exc


def _install_fake_pynvml(monkeypatch, *, init=None, mem=None):
    """Insert a controllable fake ``pynvml`` into sys.modules and return the list
    of calls it recorded (so tests can assert nvmlShutdown pairing)."""
    module = types.ModuleType("pynvml")
    events: list = []

    def nvmlInit():
        events.append("init")
        if init is not None:
            init()

    def nvmlDeviceGetHandleByIndex(index):
        events.append(("handle", index))
        return object()

    def nvmlDeviceGetMemoryInfo(_handle):
        events.append("mem")
        if mem is not None:
            return mem()
        info = types.SimpleNamespace(total=8 * 1024 ** 3, free=6 * 1024 ** 3)
        return info

    def nvmlShutdown():
        events.append("shutdown")

    module.nvmlInit = nvmlInit
    module.nvmlDeviceGetHandleByIndex = nvmlDeviceGetHandleByIndex
    module.nvmlDeviceGetMemoryInfo = nvmlDeviceGetMemoryInfo
    module.nvmlShutdown = nvmlShutdown
    monkeypatch.setitem(sys.modules, "pynvml", module)
    return events


# ---------------------------------------------------------------------------
# VRAM ladder ordering + source labels
# ---------------------------------------------------------------------------

def test_ladder_pynvml_wins_over_nvidia_smi(monkeypatch):
    """Behavior: pynvml is the top rung — when it answers, nvidia-smi/registry are
    not consulted and their (deliberately different) values never surface.
    Mutation killed: reordering the ladder to try nvidia-smi first would return
    (1,1). Existing suite: no probe ladder test exists."""
    _install_fake_pynvml(monkeypatch, mem=lambda: types.SimpleNamespace(
        total=8192 * 1024 ** 2, free=6000 * 1024 ** 2,
    ))
    shell_calls = _shell_probes(monkeypatch, smi="1, 1", registry=str(99 * 1024 ** 3))
    _ram(monkeypatch, 16000, 8000)

    s = hardware.probe_memory_snapshot(refresh=True)

    assert not shell_calls
    assert s.vram_source == "pynvml"
    assert (s.vram_total_mb, s.vram_free_mb) == (8192.0, 6000.0)
    assert s.ram_source == "psutil"
    assert (s.ram_total_mb, s.ram_available_mb) == (16000.0, 8000.0)


def test_ladder_falls_to_nvidia_smi_when_pynvml_absent(monkeypatch):
    """Behavior: pynvml None -> nvidia-smi rung supplies total+free. Mutation
    killed: skipping the nvidia-smi rung would fall to registry/none."""
    _shell_probes(monkeypatch, smi="4096, 2048", registry=str(99 * 1024 ** 3))

    s = hardware.probe_memory_snapshot(refresh=True)

    assert s.vram_source == "nvidia-smi"
    assert (s.vram_total_mb, s.vram_free_mb) == (4096.0, 2048.0)
    assert s.ram_source == "none"


def test_ladder_falls_to_registry_total_only(monkeypatch):
    """Behavior: with only the registry rung answering, total is reported (GiB ->
    MiB) and free stays None with the 'registry-total-only' label — the registry
    cannot see free VRAM. Mutation killed: fabricating a free value, or forgetting
    the *1024 GiB->MiB conversion (would report 8.0, not 8192.0)."""
    _shell_probes(monkeypatch, registry=str(8 * 1024 ** 3))
    _ram(monkeypatch, 16000, 4000)

    s = hardware.probe_memory_snapshot(refresh=True)

    assert s.vram_source == "registry-total-only"
    assert s.vram_total_mb == 8192.0
    assert s.vram_free_mb is None


def test_ladder_all_unknown_is_none_source(monkeypatch):
    """Behavior: every rung failing yields an all-None snapshot with 'none'
    sources — a valid conservative signal, not an error. Mutation killed:
    defaulting a source to a probe name when nothing answered."""

    s = hardware.probe_memory_snapshot(refresh=True)

    assert (s.vram_total_mb, s.vram_free_mb, s.vram_source) == (None, None, "none")
    assert (s.ram_total_mb, s.ram_available_mb, s.ram_source) == (None, None, "none")


# ---------------------------------------------------------------------------
# pynvml rung: bytes->MiB, shutdown pairing, never-raise
# ---------------------------------------------------------------------------

def test_pynvml_reads_total_free_and_shuts_down(monkeypatch):
    """Behavior: the real pynvml rung converts bytes->MiB for device 0 and pairs
    nvmlShutdown after a successful init (ref-counted, so safe alongside a live
    NVML user). Mutation killed: a wrong divisor, or dropping the shutdown."""
    events = _install_fake_pynvml(monkeypatch)

    snapshot = hardware.probe_memory_snapshot(refresh=True)
    assert (snapshot.vram_total_mb, snapshot.vram_free_mb) == (8192.0, 6144.0)
    assert events[0] == "init"
    assert "shutdown" in events


def test_pynvml_query_failure_returns_none_but_still_shuts_down(monkeypatch):
    """Behavior: a failure AFTER a successful init returns None yet still runs
    nvmlShutdown (finally), so a leaked NVML init cannot accumulate. Mutation
    killed: moving shutdown out of the finally would skip it here."""
    events = _install_fake_pynvml(
        monkeypatch, mem=lambda: _raise(RuntimeError("driver hiccup")),
    )

    snapshot = hardware.probe_memory_snapshot(refresh=True)
    assert snapshot.vram_source == "none" and snapshot.vram_total_mb is None
    assert "shutdown" in events


def test_pynvml_init_failure_falls_through_to_nvidia_smi(monkeypatch):
    """Never-raise fault #1 (inner call raises): nvmlInit raising makes the real
    pynvml rung return None so the ladder advances to nvidia-smi; shutdown is NOT
    called because init never succeeded. Mutation killed: letting an init error
    propagate, or calling shutdown after a failed init."""
    events = _install_fake_pynvml(
        monkeypatch, init=lambda: _raise(RuntimeError("no driver")),
    )
    _shell_probes(monkeypatch, smi="4096, 2048")

    s = hardware.probe_memory_snapshot(refresh=True)

    assert s.vram_source == "nvidia-smi"
    assert (s.vram_total_mb, s.vram_free_mb) == (4096.0, 2048.0)
    assert "shutdown" not in events


def test_probe_never_raises_when_a_rung_raises_outright(monkeypatch):
    """Never-raise fault #2 (whole rung raises): a rung that raises instead of
    returning None is caught by the outer guard, yielding an all-None snapshot
    with no exception. Mutation killed: dropping the outer try/except in
    probe_memory_snapshot would propagate the RuntimeError."""
    monkeypatch.setattr(
        hardware, "_pynvml_vram_mb", lambda: _raise(RuntimeError("nvml exploded")),
    )

    s = hardware.probe_memory_snapshot(refresh=True)  # must not raise

    assert isinstance(s, MemorySnapshot)
    assert s.vram_source == "none"
    assert s.vram_total_mb is None and s.ram_source == "none"


# ---------------------------------------------------------------------------
# nvidia-smi rung parsing
# ---------------------------------------------------------------------------

def test_nvidia_smi_parses_total_and_free(monkeypatch):
    """Behavior: the two-field CSV 'total, free' line parses to (total, free) MiB.
    Mutation killed: parsing only the first column, or swapping the fields."""
    monkeypatch.setattr(startup, "find_executable", lambda name: "nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(
        hardware.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout="8192, 6144\n"),
    )
    snapshot = hardware.probe_memory_snapshot(refresh=True)
    assert snapshot.vram_source == "nvidia-smi"
    assert (snapshot.vram_total_mb, snapshot.vram_free_mb) == (8192.0, 6144.0)


def test_nvidia_smi_nonzero_exit_is_none(monkeypatch):
    """Behavior: a nonzero nvidia-smi exit yields None (fall-through). Mutation
    killed: trusting stdout regardless of returncode."""
    monkeypatch.setattr(startup, "find_executable", lambda name: "nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(
        hardware.subprocess, "run",
        lambda *a, **k: types.SimpleNamespace(returncode=9, stdout="8192, 6144"),
    )
    snapshot = hardware.probe_memory_snapshot(refresh=True)
    assert snapshot.vram_source == "none" and snapshot.vram_total_mb is None


def test_nvidia_smi_absent_is_none(monkeypatch):
    """Behavior: no nvidia-smi on PATH -> None without shelling out. Mutation
    killed: attempting subprocess.run on a None executable."""
    monkeypatch.setattr(startup, "find_executable", lambda name: None)
    snapshot = hardware.probe_memory_snapshot(refresh=True)
    assert snapshot.vram_source == "none" and snapshot.vram_total_mb is None


def test_nvidia_smi_subprocess_error_is_none(monkeypatch):
    """Behavior: a subprocess failure (timeout/OSError) is swallowed to None.
    Mutation killed: narrowing the except would let the error escape."""
    monkeypatch.setattr(startup, "find_executable", lambda name: "nvidia-smi" if name == "nvidia-smi" else None)
    monkeypatch.setattr(
        hardware.subprocess, "run", lambda *a, **k: _raise(OSError("boom")),
    )
    snapshot = hardware.probe_memory_snapshot(refresh=True)
    assert snapshot.vram_source == "none" and snapshot.vram_total_mb is None


# ---------------------------------------------------------------------------
# TTL memo + refresh bypass
# ---------------------------------------------------------------------------

def test_memoizes_within_ttl_refresh_and_expiry(monkeypatch):
    """Behavior: results are memoized for the TTL window; ``refresh=True`` bypasses
    it; and once the monotonic clock passes the TTL the snapshot recomputes.
    Driven by a fake clock (no sleep). Mutation killed independently: dropping the
    memo (recomputes every call), dropping the refresh bypass (stale on refresh),
    or dropping the TTL comparison (never expires)."""
    clock = {"t": 1000.0}
    monkeypatch.setattr(hardware.time, "monotonic", lambda: clock["t"])
    calls = {"n": 0}

    def memory():
        calls["n"] += 1
        return types.SimpleNamespace(total=calls["n"] * 1024 ** 2, free=0)

    _install_fake_pynvml(monkeypatch, mem=memory)
    first = hardware.probe_memory_snapshot(refresh=True)
    cached = hardware.probe_memory_snapshot()
    assert calls["n"] == 1            # served from memo
    assert cached is first

    bypass = hardware.probe_memory_snapshot(refresh=True)
    assert calls["n"] == 2            # refresh forced a recompute
    assert bypass.vram_total_mb == 2.0

    clock["t"] += 2.0                 # advance past the 1s TTL
    expired = hardware.probe_memory_snapshot()
    assert calls["n"] == 3            # memo went stale -> recompute
    assert expired.vram_total_mb == 3.0


# ---------------------------------------------------------------------------
# DAECORE_RESIDENCY_PROBE=off kill switch
# ---------------------------------------------------------------------------

def test_off_hook_forces_disabled_without_probing(monkeypatch):
    """Behavior: DAECORE_RESIDENCY_PROBE=off short-circuits to an all-unknown
    snapshot labeled vram_source='disabled' and touches NO rung (kill switch).
    Mutation killed: ignoring the switch would call the rungs (here booby-trapped)
    and label the source 'none', not 'disabled'."""
    def forbidden(*_a, **_k):
        raise AssertionError("rung ran while residency probe was disabled")

    events = _install_fake_pynvml(monkeypatch, init=forbidden)
    monkeypatch.setattr(startup, "find_executable", forbidden)
    monkeypatch.setitem(sys.modules, "psutil", types.SimpleNamespace(virtual_memory=forbidden))
    monkeypatch.setenv("DAECORE_RESIDENCY_PROBE", "off")

    s = hardware.probe_memory_snapshot(refresh=True)

    assert not events
    assert s.vram_source == "disabled"
    assert (s.vram_total_mb, s.vram_free_mb) == (None, None)
    assert s.ram_source == "none"
    assert s.ram_available_mb is None


def test_probe_enabled_by_default_runs_rungs(monkeypatch):
    """Behavior: without the kill switch the rungs DO run (guards the off-hook
    isn't inverted). Mutation killed: a disabled-by-default probe would never
    consult pynvml."""
    events = _install_fake_pynvml(monkeypatch)
    s = hardware.probe_memory_snapshot(refresh=True)
    assert "mem" in events
    assert s.vram_source == "pynvml"


def test_probe_env_var_registered():
    """Behavior: DAECORE_RESIDENCY_PROBE must be registered or doctor's
    unknown-env check warns and the typed read falls over. Mutation killed:
    forgetting the registration."""
    from daecore import envconf

    spec = envconf.REGISTRY["DAECORE_RESIDENCY_PROBE"]
    assert spec.type_ is str and spec.default == "auto"
    assert spec.owner is envconf.OwnerCategory.SEARCH
