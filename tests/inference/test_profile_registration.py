"""Updates read recorded metadata without retaining old serving implementations."""
import json
import sys

import pytest

from daecore.inference import profile as execution_profile

CPU_PROFILE, CUDA_PROFILE, VULKAN_PROFILE = (
    execution_profile.profile_for_mode(mode) for mode in ('cpu', 'cuda', 'vulkan')
)


def _record(home, profile=CUDA_PROFILE):
    record = execution_profile.write_activation(
        requested_mode='auto', requested_source='auto', profile=profile,
        runtime_target=str(home / 'runtime'), onnx_runtime_version='1.24.4',
        selection_reason='selected on this host', verification_detail='verified', home=home,
    )
    return record.payload()


def _write(home, payload):
    execution_profile.state_path(home).write_text(json.dumps(payload), encoding='utf-8')
    execution_profile.invalidate_cache()


def test_only_current_profiles_can_be_resolved():
    assert execution_profile.get_profile('earlier-release') is None
    assert execution_profile.FLOOR_PROFILE is CPU_PROFILE
    with pytest.raises(ValueError):
        execution_profile.profile_for_mode('unregistered-accelerator')


def test_update_preserves_the_recorded_accelerator_without_loading_old_models(tmp_path, monkeypatch):
    from daecore.inference import profile
    from daecore.inference.profile import select_update_target

    payload = _record(tmp_path)
    payload['active_profile'] = 'earlier-release'
    payload['embedding_compatibility'] = 'earlier-embedding-space'
    payload['roles']['corpus_embedding'] = {'provider': 'CPUExecutionProvider', 'realization': 'earlier-cpu-graph'}
    _write(tmp_path, payload)
    previous = execution_profile.load_state_strict(tmp_path)
    assert previous.payload() == payload
    assert previous.mode == 'cuda'
    active = execution_profile.active_profile(tmp_path)
    assert active.provenance == 'corrupt' and active.profile is CPU_PROFILE
    assert 'not served by this release' in active.detail
    monkeypatch.setattr(profile, 'resolve_requested', lambda *args: pytest.fail('ordinary updates must not probe hardware again'))
    selected, mode, source, reason = select_update_target(None, previous, None)
    assert selected is CUDA_PROFILE
    assert (mode, source) == ('auto', 'auto') and 'kept cuda' in reason


def test_current_profile_update_preserves_selection_metadata(tmp_path):
    from daecore.inference.profile import select_update_target

    _record(tmp_path, VULKAN_PROFILE)
    record = execution_profile.load_state_strict(tmp_path)
    selected, mode, source, reason = select_update_target(None, record, None)
    assert selected is VULKAN_PROFILE
    assert (mode, source, reason) == (record.requested_mode, record.requested_source, record.selection_reason)


def test_an_update_without_a_record_keeps_the_runtime_that_works(monkeypatch):
    """Vulkan on an NVIDIA GPU stays, although a new choice there would be CUDA."""
    monkeypatch.setattr('daecore.inference.hardware.detect_runtime_mode', lambda python: 'vulkan')
    selected, mode, source, reason = execution_profile.select_update_target(None, None, 'python')
    assert selected is VULKAN_PROFILE
    assert (mode, source) == ('auto', 'auto') and 'adopted' in reason


@pytest.mark.parametrize('change', [
    {'active_runtime': {'distribution': 'unregistered', 'onnx_runtime_version': '1', 'runtime_target': None}},
    {'embedding_compatibility': ''},
    {'roles': {}},
])
def test_unknown_profile_does_not_waive_record_validation(tmp_path, change):
    payload = _record(tmp_path)
    payload['active_profile'] = 'earlier-release'
    payload.update(change)
    _write(tmp_path, payload)
    assert execution_profile.load_state(tmp_path).kind == 'corrupt'
    with pytest.raises(execution_profile.ProfileStateError):
        execution_profile.load_state_strict(tmp_path)


@pytest.mark.parametrize('inside', [True, False], ids=['inside', 'outside'])
def test_pending_runtime_uses_only_its_own_release_profile(tmp_path, inside):
    payload = _record(tmp_path)
    payload['active_profile'] = 'earlier-release'
    payload['embedding_compatibility'] = 'earlier-space'
    _write(tmp_path, payload)
    # This interpreter runs inside the pending runtime only when the record names its own prefix.
    target = sys.prefix if inside else str(tmp_path / 'next')
    execution_profile.record_pending(profile=CUDA_PROFILE, runtime_target=target,
                                     reason='update', served_generation=None, home=tmp_path)
    active = execution_profile.active_profile(tmp_path)
    if inside:
        assert active.profile is CUDA_PROFILE and active.provenance == 'pending-candidate'
    else:
        assert active.provenance == 'corrupt'


def test_pending_unknown_profile_never_falls_back_to_the_recorded_profile(tmp_path):
    _record(tmp_path)
    execution_profile.record_pending(profile=CPU_PROFILE, runtime_target=sys.prefix,
                                     reason='update', served_generation=None, home=tmp_path)
    payload = execution_profile.load_state_strict(tmp_path).payload()
    payload['pending']['profile'] = 'another-release'
    _write(tmp_path, payload)
    active = execution_profile.active_profile(tmp_path)
    assert active.provenance == 'corrupt' and 'another-release' in active.detail
