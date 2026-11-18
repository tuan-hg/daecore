"""Boot-time execution-profile reassertion and the /health snapshot.

The daemon never re-derives its profile from whatever provider happens to
import: boot completes or abandons a crashed transition, then checks that
this process realizes the recorded mode, persisting a profile-wide suspect
marker on mismatch and clearing a stale one on match.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore import runtime_contracts
from daecore.inference import profile as execution_profile
from daecore.inference.hardware import ONNX_RUNTIME_VERSION, WEBGPU_PLUGIN_VERSION
from daecore.inference.profile import ModelRole
from daecore.server import boot as server_boot
from daecore.server import health as server_health
from tests._helpers.boot import isolated_content_plane


@pytest.fixture()
def profile_home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(runtime_contracts, 'sys', SimpleNamespace(platform='win32'))
    execution_profile.invalidate_cache()
    isolated_content_plane(monkeypatch)
    yield tmp_path / "home"
    execution_profile.invalidate_cache()


def _record(profile_id: str) -> None:
    execution_profile.write_activation(
        requested_mode="auto",
        requested_source="auto",
        profile=execution_profile.get_profile(profile_id),
        runtime_target=None,
        onnx_runtime_version=ONNX_RUNTIME_VERSION,
        selection_reason="test",
        verification_detail="test",
    )


def _providers(monkeypatch, values):
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: list(values))
    monkeypatch.setattr("onnxruntime.__version__", ONNX_RUNTIME_VERSION)
    monkeypatch.setattr("importlib.metadata.version", lambda _name: ONNX_RUNTIME_VERSION)
    monkeypatch.setattr("onnxruntime.get_ep_devices", lambda: [])


@pytest.mark.parametrize('plugin_version', [WEBGPU_PLUGIN_VERSION, '0.3.0', None])
def test_boot_discovers_plugin_and_checks_its_own_version(profile_home, monkeypatch, plugin_version):
    from importlib.metadata import PackageNotFoundError
    from types import SimpleNamespace

    _record('vulkan.r1')
    _providers(monkeypatch, ['CPUExecutionProvider'])
    queried = []
    def version(name):
        queried.append(name)
        if name == 'onnxruntime-ep-webgpu':
            if plugin_version is None:
                raise PackageNotFoundError(name)
            return plugin_version
        return ONNX_RUNTIME_VERSION
    monkeypatch.setattr('importlib.metadata.version', version)
    monkeypatch.setattr('daecore.inference.webgpu.registered_devices',
                        lambda: [SimpleNamespace(ep_name='WebGpuExecutionProvider')])
    server_boot.common_boot(start_lifecycle_services=False)
    record = execution_profile.load_state_strict()
    assert {'onnxruntime', 'onnxruntime-ep-webgpu'} <= set(queried)
    if plugin_version == '0.4.0':
        assert record.suspect is None
    else:
        assert 'onnxruntime-ep-webgpu' in record.suspect['profile']['reason']


def test_unrealized_recorded_mode_is_marked_suspect(profile_home, monkeypatch):
    _record("vulkan.r1")
    _providers(monkeypatch, ["CPUExecutionProvider"])

    server_boot.common_boot(start_lifecycle_services=False)

    record = execution_profile.load_state().record
    assert record.suspect is not None
    marker = record.suspect["profile"]
    assert "realizes CPUExecutionProvider" in marker["reason"]
    assert execution_profile.PROFILE_STATE_REPAIR in marker["reason"]


@pytest.mark.parametrize('profile_id,platform,healthy', [
    ('metal.r1', 'darwin', True), ('metal.r1', 'linux', False), ('vulkan.r1', 'darwin', False),
])
def test_boot_checks_the_native_backend_behind_webgpu(profile_home, monkeypatch, profile_id, platform, healthy):
    _record(profile_id)
    monkeypatch.setattr(runtime_contracts, 'sys', SimpleNamespace(platform=platform))
    _providers(monkeypatch, ['WebGpuExecutionProvider', 'CPUExecutionProvider'])
    monkeypatch.setattr('importlib.metadata.version', lambda name:
                        WEBGPU_PLUGIN_VERSION if name == 'onnxruntime-ep-webgpu' else ONNX_RUNTIME_VERSION)
    server_boot.common_boot(start_lifecycle_services=False)
    record = execution_profile.load_state_strict()
    if healthy:
        assert record.suspect is None
    else:
        assert 'native backend is' in record.suspect['profile']['reason']


def test_realized_mode_clears_a_stale_boot_suspect(profile_home, monkeypatch):
    _record("cpu.r4")
    execution_profile.record_suspect("profile", "stale marker from a prior boot")
    _providers(monkeypatch, ["CPUExecutionProvider"])

    server_boot.common_boot(start_lifecycle_services=False)

    assert execution_profile.load_state().record.suspect is None


def test_unknown_release_profile_is_reported_without_rewriting_update_metadata(profile_home, monkeypatch):
    _record("cpu.r4")
    path = execution_profile.state_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['active_profile'] = 'earlier-release'
    path.write_text(json.dumps(payload), encoding='utf-8')
    before = path.read_bytes()
    execution_profile.invalidate_cache()
    _providers(monkeypatch, ["CPUExecutionProvider"])

    server_boot.common_boot(start_lifecycle_services=False)

    assert path.read_bytes() == before
    active = execution_profile.active_profile()
    assert active.provenance == 'corrupt' and active.profile.mode == 'cpu'
    assert 'not served by this release' in active.detail
    assert 'run `daecore update`' in active.detail


def test_role_scoped_suspect_survives_a_clean_boot(profile_home, monkeypatch):
    # Only the boot-scoped profile-wide marker clears on realization: a
    # steady-state role degradation (a retired reranker session) is not
    # disproven by the provider list existing.
    _record("cpu.r4")
    execution_profile.record_suspect(ModelRole.RERANKING, "device removed")
    _providers(monkeypatch, ["CPUExecutionProvider"])

    server_boot.common_boot(start_lifecycle_services=False)

    record = execution_profile.load_state().record
    assert record.suspect is not None
    assert "reranking" in record.suspect


@pytest.mark.parametrize('provider', ['WebGpuExecutionProvider', 'DmlExecutionProvider'])
def test_cpu_profile_refuses_an_accelerated_runtime_overlay(
    profile_home, monkeypatch, provider,
):
    # Runtime flavor is part of profile identity. Merely passing an explicit
    # CPU chain would hide a plugin or a retired wheel in the wrong runtime.
    _record("cpu.r4")
    execution_profile.record_suspect('profile', 'previous overlay mismatch')
    _providers(
        monkeypatch,
        [provider, "AzureExecutionProvider",
         "CPUExecutionProvider"],
    )

    server_boot.common_boot(start_lifecycle_services=False)

    marker = execution_profile.load_state().record.suspect['profile']
    assert f'realizes {provider}' in marker['reason']


@pytest.mark.parametrize('profile_id, lead', [
    ('cuda-hybrid.r3', 'CUDAExecutionProvider'),
    ('vulkan.r1', 'WebGpuExecutionProvider'),
])
def test_an_accelerated_profile_refuses_a_runtime_that_also_offers_directml(
    profile_home, monkeypatch, profile_id, lead,
):
    # An overlay, or the Vulkan plugin registering beside any native wheel, can
    # put the recorded lead next to the retired wheel; that is still a mismatch.
    _record(profile_id)
    _providers(monkeypatch, [lead, 'CPUExecutionProvider'])
    monkeypatch.setattr(
        'importlib.metadata.version',
        lambda name: WEBGPU_PLUGIN_VERSION if name == 'onnxruntime-ep-webgpu' else ONNX_RUNTIME_VERSION,
    )
    server_boot.common_boot(start_lifecycle_services=False)
    assert execution_profile.load_state().record.suspect is None

    monkeypatch.setattr(
        'onnxruntime.get_available_providers',
        lambda: [lead, 'DmlExecutionProvider', 'CPUExecutionProvider'],
    )
    server_boot.common_boot(start_lifecycle_services=False)

    reason = execution_profile.load_state().record.suspect['profile']['reason']
    assert reason.startswith(
        f'recorded profile is {profile_id} but this runtime realizes DmlExecutionProvider'
    )


def test_two_degraded_scopes_coexist_and_clear_independently(
    profile_home, monkeypatch,
):
    _record("vulkan.r1")
    execution_profile.record_suspect(ModelRole.RERANKING, "device removed")
    execution_profile.record_suspect(
        ModelRole.CORPUS_EMBEDDING, "allocator exhausted",
    )
    record = execution_profile.load_state().record
    assert set(record.suspect) == {"reranking", "corpus_embedding"}

    # One role's recovery clears only its own marker.
    for _ in range(execution_profile.LATCH_AFTER_CONSECUTIVE_FAILURES):
        execution_profile.note_failure(ModelRole.CORPUS_EMBEDDING, "boom")
    execution_profile.note_success(ModelRole.CORPUS_EMBEDDING)
    record = execution_profile.load_state().record
    assert set(record.suspect) == {"reranking"}


def test_uninspectable_runtime_is_itself_suspect(profile_home, monkeypatch):
    _record("vulkan.r1")

    def explode():
        raise RuntimeError("DLL load failed")

    monkeypatch.setattr("onnxruntime.get_available_providers", explode)

    server_boot.common_boot(start_lifecycle_services=False)

    record = execution_profile.load_state().record
    assert record.suspect is not None
    assert "could not be inspected" in record.suspect["profile"]["reason"]


def test_unconfigured_installation_boots_without_writing_state(
    profile_home, monkeypatch,
):
    _providers(
        monkeypatch,
        ["WebGpuExecutionProvider", "CPUExecutionProvider"],
    )

    server_boot.common_boot(start_lifecycle_services=False)

    assert not execution_profile.state_path().exists()


def test_authenticated_health_carries_each_models_live_state(profile_home, monkeypatch):
    """HTTP health reads the producer MCP health reads; a broken one leaves the block out."""
    _record("vulkan.r1")
    from daecore.server import model_health

    monkeypatch.setattr(model_health, 'model_states',
                        lambda _serving: ({'reranker': {'state': 'degraded'}}, [{'code': 'x', 'message': 'y'}]))
    assert server_health.build_health_snapshot()['models'] == {'reranker': {'state': 'degraded'}}
    assert 'models' not in server_health.build_health_snapshot(include_private=False)
    monkeypatch.setattr(model_health, 'model_states', lambda _serving: (_ for _ in ()).throw(RuntimeError('boom')))
    assert server_health.build_health_snapshot()['models'] is None


def test_health_snapshot_renders_and_never_raises(profile_home, monkeypatch):
    _record("vulkan.r1")

    snapshot = server_health.build_health_snapshot()['execution_profile']

    assert snapshot["active_profile"] == "vulkan.r1"
    assert snapshot["roles"]["reranking"] == {"provider": "WebGpuExecutionProvider", "realization": "vulkan-fp32"}

    monkeypatch.setattr(
        "daecore.inference.profile.status_snapshot",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert server_health.build_health_snapshot()['execution_profile'] is None
