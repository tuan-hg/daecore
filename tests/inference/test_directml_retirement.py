"""DirectML metadata is readable for update and recovery, never executable here."""
import json

import pytest

from daecore.inference import accelerator, profile
from daecore.inference import hardware as _hardware


def predecessor_payload():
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


def test_existing_directml_record_migrates_without_mutating_its_recovery_copy(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    path = profile.state_path()
    path.write_text(json.dumps(predecessor_payload()), encoding='utf-8')
    previous_bytes = path.read_bytes()
    previous = profile.load_state_strict()
    target, mode, source, reason = profile.select_update_target(None, previous, 'unused-python')
    assert target.profile_id == 'vulkan.r1' and mode == 'vulkan' and source == 'explicit'
    assert 'DirectML retired' in reason
    assert path.read_bytes() == previous_bytes
    profile.write_activation(
        requested_mode=mode, requested_source=source, profile=target,
        runtime_target='candidate', onnx_runtime_version='1.24.4',
        selection_reason=reason, verification_detail='candidate qualified',
    )
    assert profile.active_profile().profile.mode == 'vulkan'
    profile.restore_record(previous)
    restored = profile.load_state_strict()
    assert restored.active_profile == 'dml.r2' and restored.mode == 'dml'
    assert restored.roles == previous.roles
    assert profile.active_profile().provenance == 'corrupt'
    assert profile.active_profile().profile.mode == 'cpu'


def test_unrecorded_directml_predecessor_is_adopted_as_vulkan(monkeypatch):
    monkeypatch.setattr(_hardware, 'detect_runtime_mode', lambda _python: 'dml')
    selected, mode, source, reason = profile.select_update_target(None, None, 'predecessor-python')
    assert (selected.mode, mode, source) == ('vulkan', 'auto', 'auto')
    assert 'DirectML retired' in reason


def test_directml_has_no_selectable_profile_or_install_plan():
    assert 'dml' not in profile.SUPPORTED_MODES
    assert profile.get_profile('dml.r2') is None
    with pytest.raises(ValueError, match='unknown accelerator mode'):
        profile.profile_for_mode('dml')
    with pytest.raises(ValueError, match='unsupported accelerator mode'):
        accelerator.runtime_install_plan('dml')


@pytest.mark.parametrize('vendor,mode', [('0x1002', 'vulkan'), ('0x8086', 'vulkan'), ('0x10de', 'cuda'), ('0xffff', 'cpu')])
def test_linux_drm_vendor_detection_feeds_profile_resolution(tmp_path, monkeypatch, vendor, mode):
    from pathlib import Path

    identity = tmp_path / 'vendor'
    identity.write_text(vendor + '\n', encoding='ascii')
    monkeypatch.setattr(_hardware.sys, 'platform', 'linux')
    monkeypatch.setattr(_hardware.shutil, 'which', lambda _name: None)
    original = Path.glob
    def glob(path, pattern):
        if str(path).replace('\\', '/') == '/sys/class/drm':
            assert pattern == 'renderD*/device/vendor'
            return iter([identity])
        return original(path, pattern)
    monkeypatch.setattr(Path, 'glob', glob)
    detected, detail = _hardware.detect_gpu_hardware()
    hardware = profile.HardwareSnapshot('linux', 'X86_64', detected, detail,
        profile.classify_gpu_vendor(detail))
    assert profile.resolve_auto(hardware).profile.mode == mode
