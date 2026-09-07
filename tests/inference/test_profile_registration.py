"""Profiles are registered in three states: selectable, candidate, retained.

Resolution and update select only the selectable profile of a mode; a
candidate (the next milestone's bridge) and a retained one (the milestone
before) stay recognised so recorded state and rollback journals validate,
and an ordinary update converges a recorded non-selectable profile to its
mode's successor.
"""
import json

import pytest

from daecore.inference.profile import registry, state
from daecore.inference.profile.contracts import ModelRole


def test_the_three_families_each_carry_one_selectable_profile():
    modes = sorted(profile.mode for profile in registry.SELECTABLE_PROFILES.values())
    assert modes == ['cpu', 'cuda', 'dml']
    assert registry.RELEASE_PROFILES is registry.SELECTABLE_PROFILES
    assert set(registry.REGISTERED_PROFILES) == (
        set(registry.SELECTABLE_PROFILES) | set(registry.CANDIDATE_PROFILES) | set(registry.RETAINED_PROFILES)
    )
    assert not (set(registry.SELECTABLE_PROFILES) & set(registry.CANDIDATE_PROFILES))


def test_candidate_bridges_keep_their_predecessors_retrieval_placements():
    """A bridge profile changes only the classifier placements."""
    for candidate, predecessor in (
        (registry.CPU_C1, registry.CPU_V1),
        (registry.DML_C1, registry.DML_V1),
        (registry.CUDA_C1, registry.CUDA_V1),
    ):
        assert candidate.mode == predecessor.mode
        assert candidate.embedding_compatibility is predecessor.embedding_compatibility
        for role in (ModelRole.CORPUS_EMBEDDING, ModelRole.QUERY_EMBEDDING, ModelRole.RERANKING):
            assert candidate.placement(role) == predecessor.placement(role), (candidate.profile_id, role)
        for role in (ModelRole.BULK_CLASSIFICATION, ModelRole.WRITE_CLASSIFICATION):
            assert candidate.placement(role).realization != predecessor.placement(role).realization


def test_the_cuda_bridge_names_its_fallback_tiers_as_data():
    bulk = registry.CUDA_C1.placement(ModelRole.BULK_CLASSIFICATION)
    assert bulk.provider == 'CUDAExecutionProvider'
    assert bulk.fallback_realizations == (registry.CLASSIFY_GLICLASS_CPU,)  # never a second runtime
    write = registry.CUDA_C1.placement(ModelRole.WRITE_CLASSIFICATION)
    assert write.provider == 'CUDAExecutionProvider'
    assert write.fallback_realizations == (registry.CLASSIFY_GLICLASS_CPU,)
    assert registry.DML_C1.placement(ModelRole.BULK_CLASSIFICATION).fallback_realizations == (
        registry.CLASSIFY_GLICLASS_CPU,
    )
    assert registry.DML_C1.placement(ModelRole.WRITE_CLASSIFICATION).provider == 'CPUExecutionProvider'
    assert registry.CPU_C1.placement(ModelRole.BULK_CLASSIFICATION).fallback_realizations == ()


def test_registration_state_and_succession():
    assert registry.registration_state('cuda-hybrid.c1') == 'selectable'
    assert registry.registration_state('cuda-hybrid.v1') == 'retained'
    assert registry.registration_state('nope') is None
    assert registry.is_selectable('cpu.c1') and not registry.is_selectable('cpu.v1')
    assert registry.get_profile('dml.v1') is registry.DML_V1
    assert registry.profile_for_mode('dml') is registry.DML_C1
    assert registry.successor_for(registry.DML_V1) is registry.DML_C1
    assert registry.FLOOR_PROFILE is registry.CPU_C1
    with pytest.raises(ValueError):
        registry.profile_for_mode('metal')


def test_a_record_naming_a_retained_profile_validates_and_serves(tmp_path):
    """Recognition, not selectability, is what keeps a recorded profile valid:
    the B0 record survives the C1 source until an update converges it."""
    state.write_activation(
        requested_mode='cuda', requested_source='explicit',
        profile=registry.CUDA_V1, runtime_target=str(tmp_path / 'runtime'),
        onnx_runtime_version='1.24.4', selection_reason='test',
        verification_detail='test', home=tmp_path,
    )
    active = state.active_profile(tmp_path)
    assert active.profile is registry.CUDA_V1
    assert active.provenance == 'record'
    payload = json.loads((tmp_path / state.STATE_FILENAME).read_text(encoding='utf-8'))
    assert payload['roles']['bulk_classification']['realization'] == registry.CLASSIFY_FP32_CPU


class _Record:
    def __init__(self, active_profile: str, mode: str) -> None:
        self.active_profile = active_profile
        self.requested_mode = mode
        self.requested_source = 'explicit'
        self.selection_reason = f'explicit --accelerator {mode}'


def test_an_ordinary_update_converges_a_non_selectable_record_to_its_successor():
    """The recorded mode is authoritative; its profile id follows the registry."""
    from daecore.cli.update_commands import _select_target_profile

    target, mode, source, reason = _select_target_profile(None, _Record('cuda-hybrid.v1', 'cuda'), None)
    assert target is registry.CUDA_C1
    assert (mode, source) == ('cuda', 'explicit')
    assert reason == 'cuda-hybrid.v1 succeeded by cuda-hybrid.c1 for mode cuda'


def test_an_ordinary_update_keeps_a_selectable_record_as_is():
    from daecore.cli.update_commands import _select_target_profile

    target, mode, source, reason = _select_target_profile(None, _Record('dml.c1', 'dml'), None)
    assert target is registry.DML_C1
    assert (mode, source, reason) == ('dml', 'explicit', 'explicit --accelerator dml')


def test_an_unregistered_record_re_resolves_its_mode(monkeypatch):
    from daecore.cli import update_commands
    from daecore.inference import profile as execution_profile
    from daecore.inference.profile.contracts import Resolution

    monkeypatch.setattr(execution_profile, 'resolve_requested',
                        lambda mode: Resolution(profile=registry.CPU_C1, reason=f'{mode} on this host'))
    target, mode, source, reason = update_commands._select_target_profile(None, _Record('gone.v0', 'cpu'), None)
    assert target is registry.CPU_C1
    assert reason == 're-resolved: cpu on this host'
