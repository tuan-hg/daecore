"""DirectML is not a supported runtime: its records, runtimes and update requests are refused, never read as
another mode."""
import json
import subprocess

import pytest

from daecore.inference import accelerator, hardware, profile


def directml_payload():
    current = profile.build_activation_record(
        requested_mode='vulkan', requested_source='explicit',
        profile=profile.profile_for_mode('vulkan'), runtime_target='predecessor',
        onnx_runtime_version='1.24.4', selection_reason='explicit --accelerator dml',
        verification_detail='predecessor qualified',
    ).payload()
    current['requested_mode'] = 'dml'
    current['active_profile'] = 'dml.r2'
    current['active_runtime']['distribution'] = 'onnxruntime-directml'
    current['embedding_compatibility'] = 'embeddinggemma-300m-memory-ft-v1-fp32.query-fp32.v1'
    for placement in current['roles'].values():
        if placement['provider'] == 'WebGpuExecutionProvider':
            placement['provider'] = 'DmlExecutionProvider'
            placement['realization'] = placement['realization'].replace('vulkan', 'dml')
    return current


def test_a_directml_record_is_refused_and_serving_falls_back_to_cpu(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.state_path().write_text(json.dumps(directml_payload()), encoding='utf-8')
    with pytest.raises(profile.ProfileStateError, match='unreadable'):
        profile.load_state_strict()
    active = profile.active_profile()
    assert (active.provenance, active.profile.mode) == ('corrupt', 'cpu')


@pytest.mark.parametrize('field', ['requested', 'pending'])
def test_a_record_requesting_directml_alone_is_refused(tmp_path, monkeypatch, field):
    # Its profile, runtime and placements are valid, so only the requested-mode check stands in the way.
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    vulkan = profile.profile_for_mode('vulkan')
    profile.write_activation(
        requested_mode='vulkan', requested_source='explicit', profile=vulkan, runtime_target=None,
        onnx_runtime_version='1.24.4', selection_reason='test', verification_detail='test',
    )
    profile.record_pending(profile=vulkan, runtime_target='candidate', reason='staged', served_generation=None)
    record = profile.load_state_strict()
    assert (record.requested_mode, record.pending['requested_mode']) == ('vulkan', 'vulkan')
    payload = json.loads(profile.state_path().read_text(encoding='utf-8'))
    (payload['pending'] if field == 'pending' else payload)['requested_mode'] = 'dml'
    profile.state_path().write_text(json.dumps(payload), encoding='utf-8')
    profile.invalidate_cache()
    with pytest.raises(profile.ProfileStateError, match='requested_mode'):
        profile.load_state_strict()


@pytest.mark.parametrize('providers', [
    ['DmlExecutionProvider', 'CPUExecutionProvider'],
    ['DmlExecutionProvider', 'CPUExecutionProvider', 'WebGpuExecutionProvider'],
    ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider'],
])
def test_a_directml_runtime_is_refused_whatever_else_it_offers(monkeypatch, providers):
    def run(command, **_kwargs):
        payload = {'platform': 'win32', 'providers': providers, 'version': '1.24.4'}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(payload), stderr='')

    monkeypatch.setattr(hardware.subprocess, 'run', run)
    with pytest.raises(RuntimeError, match='DirectML build'):
        hardware.inspect_runtime_identity('predecessor-python')


def test_directml_has_no_selectable_profile_or_install_plan():
    assert 'dml' not in profile.SUPPORTED_MODES
    assert profile.get_profile('dml.r2') is None
    with pytest.raises(ValueError, match='unknown accelerator mode'):
        profile.profile_for_mode('dml')
    with pytest.raises(ValueError, match='unsupported accelerator mode'):
        accelerator.runtime_install_plan('dml')
