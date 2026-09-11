"""Updates read recorded metadata without retaining old serving implementations."""
import json

import pytest

from daecore.inference.profile import registry, state


def _record(home, profile=registry.CUDA_PROFILE):
    record = state.write_activation(
        requested_mode='auto', requested_source='auto', profile=profile,
        runtime_target=str(home / 'runtime'), onnx_runtime_version='1.24.4',
        selection_reason='selected on this host', verification_detail='verified', home=home,
    )
    return record.payload()


def _write(home, payload):
    state.state_path(home).write_text(json.dumps(payload), encoding='utf-8')
    state.invalidate_cache()


def test_only_current_profiles_can_be_resolved():
    assert registry.get_profile('earlier-release') is None
    assert registry.FLOOR_PROFILE is registry.CPU_PROFILE
    with pytest.raises(ValueError):
        registry.profile_for_mode('metal')


def test_update_preserves_the_recorded_accelerator_without_loading_old_models(tmp_path, monkeypatch):
    from daecore.cli.update_commands import _select_target_profile
    from daecore.inference import profile

    payload = _record(tmp_path)
    payload['active_profile'] = 'earlier-release'
    payload['embedding_compatibility'] = 'earlier-embedding-space'
    payload['roles']['corpus_embedding'] = {'provider': 'CPUExecutionProvider', 'realization': 'earlier-cpu-graph'}
    _write(tmp_path, payload)
    previous = state.load_state_strict(tmp_path)
    assert previous.payload() == payload
    assert previous.mode == 'cuda'
    active = state.active_profile(tmp_path)
    assert active.provenance == 'corrupt' and active.profile is registry.CPU_PROFILE
    assert 'not served by this release' in active.detail
    monkeypatch.setattr(profile, 'resolve_requested', lambda *args: pytest.fail('ordinary updates must not probe hardware again'))
    selected, mode, source, reason = _select_target_profile(None, previous, None)
    assert selected is registry.CUDA_PROFILE
    assert (mode, source) == ('auto', 'auto') and 'kept cuda' in reason


def test_current_profile_update_preserves_selection_metadata(tmp_path):
    from daecore.cli.update_commands import _select_target_profile

    _record(tmp_path, registry.DML_PROFILE)
    record = state.load_state_strict(tmp_path)
    selected, mode, source, reason = _select_target_profile(None, record, None)
    assert selected is registry.DML_PROFILE
    assert (mode, source, reason) == (record.requested_mode, record.requested_source, record.selection_reason)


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
    assert state.load_state(tmp_path).kind == 'corrupt'
    with pytest.raises(state.ProfileStateError):
        state.load_state_strict(tmp_path)


def test_pending_runtime_uses_only_its_own_release_profile(tmp_path, monkeypatch):
    payload = _record(tmp_path)
    payload['active_profile'] = 'earlier-release'
    payload['embedding_compatibility'] = 'earlier-space'
    _write(tmp_path, payload)
    state.record_pending(profile=registry.CUDA_PROFILE, runtime_target=str(tmp_path / 'next'),
                         reason='update', served_generation=None, home=tmp_path)
    monkeypatch.setattr(state, '_running_inside', lambda target: target == str(tmp_path / 'next'))
    active = state.active_profile(tmp_path)
    assert active.profile is registry.CUDA_PROFILE and active.provenance == 'pending-candidate'
    monkeypatch.setattr(state, '_running_inside', lambda target: False)
    assert state.active_profile(tmp_path).provenance == 'corrupt'


def test_pending_unknown_profile_never_falls_back_to_the_recorded_profile(tmp_path, monkeypatch):
    _record(tmp_path)
    state.record_pending(profile=registry.CPU_PROFILE, runtime_target=str(tmp_path / 'next'),
                         reason='update', served_generation=None, home=tmp_path)
    payload = state.load_state_strict(tmp_path).payload()
    payload['pending']['profile'] = 'another-release'
    _write(tmp_path, payload)
    monkeypatch.setattr(state, '_running_inside', lambda target: True)
    active = state.active_profile(tmp_path)
    assert active.provenance == 'corrupt' and 'another-release' in active.detail
