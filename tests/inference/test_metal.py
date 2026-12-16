"""Apple Silicon selects, records and executes a distinct native WebGPU backend."""
import json
from types import SimpleNamespace

import pytest

from daecore import runtime_contracts
from daecore.inference import hardware, profile


def apple(machine='ARM64', detail='Apple M2'):
    return profile.HardwareSnapshot('darwin', machine, True, detail, 'apple')


@pytest.mark.parametrize('machine', ['ARM64', 'AARCH64'])
def test_apple_silicon_selects_metal_automatically_and_explicitly(machine):
    snapshot = apple(machine)
    selected = profile.resolve_auto(snapshot).profile
    assert selected.mode == 'metal'
    assert profile.resolve_requested('metal', snapshot).profile == selected
    assert profile.supported_modes(snapshot) == ('auto', 'cpu', 'metal')
    assert selected.placement(profile.ModelRole.QUERY_EMBEDDING).provider == hardware.CPU_PROVIDER
    for role in (profile.ModelRole.CORPUS_EMBEDDING, profile.ModelRole.RERANKING,
                 profile.ModelRole.BULK_CLASSIFICATION):
        assert selected.placement(role).provider == hardware.WEBGPU_PROVIDER


@pytest.mark.parametrize('snapshot', [
    apple('X86_64'),
    profile.HardwareSnapshot('darwin', 'ARM64', False, None, None),
    profile.HardwareSnapshot('win32', 'ARM64', True, 'Apple GPU', 'apple'),
])
def test_metal_refuses_unsupported_hardware(snapshot):
    assert profile.resolve_auto(snapshot).profile.mode == 'cpu'
    with pytest.raises(profile.ProfileNotSupported):
        profile.resolve_requested('metal', snapshot)


def test_native_metal_probe_identifies_the_hosted_apple_device(monkeypatch):
    monkeypatch.setattr(hardware, 'sys', SimpleNamespace(platform='darwin'))
    calls = []

    def inventory(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=json.dumps({
            'name': 'Apple Paravirtual device',
        }))

    monkeypatch.setattr(hardware.subprocess, 'run', inventory)
    assert hardware.detect_gpu_hardware()[:2] == (True, 'Apple Paravirtual device')
    assert profile.classify_gpu_vendor('Apple Paravirtual device') == 'apple'
    assert 'MTLCreateSystemDefaultDevice' in calls[0][0][-1]
    assert 'CoreGraphics.framework' in calls[0][0][-1]
    assert 'onnxruntime' not in calls[0][0][-1]
    assert calls[0][1]['timeout'] == 5.0


@pytest.mark.parametrize('output', ['invalid', '{}', '{"name": null}'])
def test_absent_or_invalid_native_device_cannot_select_a_gpu(monkeypatch, output):
    monkeypatch.setattr(hardware, 'sys', SimpleNamespace(platform='darwin'))
    monkeypatch.setattr(hardware.subprocess, 'run', lambda *a, **k:
                        SimpleNamespace(returncode=0, stdout=output))
    assert hardware.detect_gpu_hardware()[:2] == (False, None)


def test_persisted_mode_disambiguates_the_shared_plugin_and_old_profile(tmp_path):
    metal = profile.profile_for_mode('metal')
    record = profile.write_activation(
        requested_mode='auto', requested_source='auto', profile=metal, runtime_target=None,
        onnx_runtime_version=hardware.ONNX_RUNTIME_VERSION, selection_reason='Apple Silicon',
        verification_detail='verified', home=tmp_path,
    )
    assert record.mode == 'metal'
    assert record.active_runtime['distribution'] == profile.distribution_for_mode('vulkan')
    payload = record.payload()
    payload['active_profile'] = 'earlier-metal-profile'
    previous = profile.record_from_payload(payload)
    assert previous.mode == 'metal'
    assert profile.select_update_target(None, previous, None)[0] is metal
    payload['active_runtime']['mode'] = 'cuda'
    with pytest.raises(ValueError, match='distribution does not match'):
        profile.record_from_payload(payload)


def test_record_refuses_the_old_ambiguous_format_and_wrong_native_backend(tmp_path):
    record = profile.build_activation_record(
        requested_mode='metal', requested_source='explicit', profile=profile.profile_for_mode('metal'),
        runtime_target=None, onnx_runtime_version=hardware.ONNX_RUNTIME_VERSION,
        selection_reason='test', verification_detail='test',
    )
    payload = record.payload()
    payload['active_runtime']['mode'] = 'vulkan'
    with pytest.raises(ValueError, match='mode does not match the active profile'):
        profile.record_from_payload(payload)
    payload = record.payload()
    payload['schema'] = 1
    del payload['active_runtime']['mode']
    with pytest.raises(ValueError, match='unsupported schema'):
        profile.record_from_payload(payload)


def test_cross_process_identity_uses_the_probed_platform(monkeypatch):
    monkeypatch.setattr(hardware.subprocess, 'run', lambda *a, **k: SimpleNamespace(
        returncode=0, stderr='', stdout=json.dumps({
            'platform': 'darwin', 'providers': [hardware.WEBGPU_PROVIDER, hardware.CPU_PROVIDER],
            'version': hardware.ONNX_RUNTIME_VERSION,
        }),
    ))
    assert hardware.inspect_runtime_identity('other-python') == ('metal', hardware.ONNX_RUNTIME_VERSION)


def test_model_selection_keeps_metal_and_vulkan_apart(monkeypatch):
    from daecore.inference.roles import classifier_artifacts, lora_reranker

    spec = next(iter(lora_reranker.RERANK_BUNDLE_SPECS.values()))
    monkeypatch.setattr(runtime_contracts, 'sys', SimpleNamespace(platform='linux'))
    vulkan = lora_reranker.select_serving_realization(spec, [hardware.WEBGPU_PROVIDER])
    assert vulkan.realization == 'vulkan-fp32'
    assert spec.serving_identity(vulkan)['sha256'] == 'a1d037891dca831da132f5c81e19e6ec6e4ba348df9dbaf23d92639e3369adfa'
    monkeypatch.setattr(runtime_contracts, 'sys', SimpleNamespace(platform='darwin'))
    metal = lora_reranker.select_serving_realization(spec, [hardware.WEBGPU_PROVIDER])
    assert metal.realization == 'metal-fp32'
    assert metal.pad_multiple_of_four is True and vulkan.pad_multiple_of_four is False
    assert metal.onnx_file == vulkan.onnx_file
    assert vulkan.packaged_graph_sha256 and not metal.packaged_graph_sha256
    assert spec.serving_identity(metal)['sha256'] != spec.serving_identity(vulkan)['sha256']
    selected = classifier_artifacts.CLASSIFIER_BUNDLE.realization_for(hardware.WEBGPU_PROVIDER)
    assert selected.key == 'gliclass-fp32-metal' and selected.geometry.max_rows == 1
    assert runtime_contracts.provider_label(hardware.WEBGPU_PROVIDER) == 'Metal'
    # A recorded Vulkan snapshot stays Vulkan even when displayed on a Mac.
    assert runtime_contracts.provider_label(hardware.WEBGPU_PROVIDER, mode='vulkan') == 'Vulkan'
