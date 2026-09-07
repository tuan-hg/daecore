"""Execution-profile authority: resolution, state, breaker, registry binding.

Behavior is proven through the public profile interface — resolution rules
over explicit hardware snapshots, the persisted record's fail-safe
interpretation, the shared circuit-breaker policy — plus the drift guards
that bind the import-light registry literals to the model owners they
restate.
"""
from __future__ import annotations

import json

import pytest

import daecore.inference.profile as profile
from daecore.inference.profile import ModelRole, circuit
from daecore.inference.profile.contracts import HardwareSnapshot


def _hw(platform, machine, detected, detail):
    return HardwareSnapshot(
        platform=platform,
        machine=machine,
        gpu_detected=detected,
        gpu_detail=detail,
        gpu_vendor=profile.classify_gpu_vendor(detail) if detected else None,
    )


WIN_NVIDIA = _hw('win32', 'AMD64', True, 'NVIDIA GeForce RTX 3060 Ti')
WIN_AMD = _hw('win32', 'AMD64', True, 'AMD Radeon RX 7800')
WIN_INTEL = _hw('win32', 'AMD64', True, 'Intel Arc A770')
WIN_VIRTUAL = _hw('win32', 'AMD64', True, 'VMware SVGA 3D')
WIN_NO_GPU = _hw('win32', 'AMD64', False, None)
WIN_ARM = _hw('win32', 'ARM64', True, 'Qualcomm Adreno')
LINUX_NVIDIA = _hw('linux', 'X86_64', True, 'GPU 0: NVIDIA A10')
LINUX_NO_GPU = _hw('linux', 'X86_64', False, None)
LINUX_ARM_NVIDIA = _hw('linux', 'AARCH64', True, 'GPU 0: NVIDIA Orin')
MACOS = _hw('darwin', 'ARM64', False, None)


@pytest.mark.parametrize(
    ('snapshot', 'expected'),
    [
        (WIN_NVIDIA, 'cuda-hybrid.c1'),
        (WIN_AMD, 'dml.c1'),
        (WIN_INTEL, 'dml.c1'),
        (WIN_VIRTUAL, 'cpu.c1'),
        (WIN_NO_GPU, 'cpu.c1'),
        (WIN_ARM, 'cpu.c1'),
        (LINUX_NVIDIA, 'cuda-hybrid.c1'),
        (LINUX_NO_GPU, 'cpu.c1'),
        (LINUX_ARM_NVIDIA, 'cpu.c1'),
        (MACOS, 'cpu.c1'),
    ],
)
def test_automatic_resolution_is_deterministic(snapshot, expected):
    assert profile.resolve_auto(snapshot).profile.profile_id == expected


def test_windows_nvidia_auto_selects_cuda_and_directml_stays_explicit():
    """Resolution is vendor-based: NVIDIA hardware selects the CUDA profile
    on Windows as on Linux, DirectML remains an explicit choice there."""
    assert profile.resolve_auto(WIN_NVIDIA).profile.profile_id == 'cuda-hybrid.c1'
    explicit = profile.resolve_requested('dml', WIN_NVIDIA)
    assert explicit.profile.profile_id == 'dml.c1'
    assert profile.supported_modes(WIN_NVIDIA) == ('auto', 'cpu', 'dml', 'cuda')


@pytest.mark.parametrize(
    ('snapshot', 'mode'),
    [
        (LINUX_NO_GPU, 'dml'),
        (LINUX_NO_GPU, 'cuda'),
        (WIN_NO_GPU, 'dml'),
        (MACOS, 'cuda'),
        (WIN_ARM, 'dml'),
    ],
)
def test_unsupported_explicit_overrides_are_refused_with_the_supported_list(
    snapshot, mode,
):
    with pytest.raises(profile.ProfileNotSupported) as excinfo:
        profile.resolve_requested(mode, snapshot)
    assert 'supported modes here' in str(excinfo.value)
    assert 'cpu' in excinfo.value.supported_modes


def test_explicit_cpu_is_supported_everywhere():
    for snapshot in (WIN_NVIDIA, LINUX_NO_GPU, MACOS, WIN_ARM):
        assert profile.resolve_requested('cpu', snapshot).profile.profile_id == 'cpu.c1'


class TestPersistedState:
    def test_activation_round_trip_drives_placements(self, tmp_path):
        record = profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('dml.v1'),
            runtime_target='daecore-1.0+dml',
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        assert record.verification['result'] == 'pass'
        active = profile.active_profile(tmp_path)
        assert active.provenance == 'record'
        corpus = profile.placement(ModelRole.CORPUS_EMBEDDING, tmp_path)
        assert corpus.provider == 'DmlExecutionProvider'
        assert corpus.realization == 'int8-dml'
        assert profile.placement(
            ModelRole.QUERY_EMBEDDING, tmp_path,
        ).provider_chain == ('CPUExecutionProvider',)

    def test_missing_state_is_the_visible_unconfigured_floor(self, tmp_path):
        active = profile.active_profile(tmp_path)
        assert active.profile.profile_id == 'cpu.c1'
        assert active.provenance == 'unconfigured'
        assert active.repair == 'daecore update --accelerator auto'
        assert profile.load_state_strict(tmp_path) is None

    def test_corrupt_state_fails_safe_and_strict_readers_raise(self, tmp_path):
        path = profile.state_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{not json', encoding='utf-8')
        profile.invalidate_cache()
        active = profile.active_profile(tmp_path)
        assert active.provenance == 'corrupt'
        assert active.profile.profile_id == 'cpu.c1'
        with pytest.raises(profile.ProfileStateError, match='--accelerator auto'):
            profile.load_state_strict(tmp_path)

    def test_unreadable_state_is_corrupt_not_absent(self, tmp_path, monkeypatch):
        from daecore.inference.profile import state

        monkeypatch.setattr(
            state, '_stat_signature',
            lambda _path: (_ for _ in ()).throw(PermissionError('denied')),
        )

        assert profile.active_profile(tmp_path).provenance == 'corrupt'

    def test_unknown_keys_and_missing_keys_read_as_corrupt(self, tmp_path):
        profile.write_activation(
            requested_mode='cpu',
            requested_source='explicit',
            profile=profile.FLOOR_PROFILE,
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        path = profile.state_path(tmp_path)
        payload = json.loads(path.read_text(encoding='utf-8'))
        payload['surprise'] = True
        path.write_text(json.dumps(payload), encoding='utf-8')
        profile.invalidate_cache()
        assert profile.active_profile(tmp_path).provenance == 'corrupt'
        payload.pop('surprise')
        payload.pop('requested_mode')
        path.write_text(json.dumps(payload), encoding='utf-8')
        profile.invalidate_cache()
        assert profile.active_profile(tmp_path).provenance == 'corrupt'

    def test_recorded_roles_must_match_the_registered_profile(self, tmp_path):
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('dml.v1'),
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        path = profile.state_path(tmp_path)
        payload = json.loads(path.read_text(encoding='utf-8'))
        payload['roles']['corpus_embedding']['provider'] = 'CPUExecutionProvider'
        path.write_text(json.dumps(payload), encoding='utf-8')
        profile.invalidate_cache()

        active = profile.active_profile(tmp_path)
        assert active.provenance == 'corrupt'
        assert active.profile.profile_id == 'cpu.c1'

    @pytest.mark.parametrize(
        ('field', 'mutate'),
        [
            ('pending', lambda value: value.update(served_generation=0)),
            ('suspect', lambda value: value['reranking'].update(reason='')),
        ],
    )
    def test_invalid_nested_state_is_corrupt(self, tmp_path, field, mutate):
        profile.write_activation(
            requested_mode='auto', requested_source='auto',
            profile=profile.get_profile('dml.v1'), runtime_target=None,
            onnx_runtime_version='1.24.4', selection_reason='test',
            verification_detail='test', home=tmp_path,
        )
        profile.record_pending(
            profile=profile.get_profile('cpu.v1'), runtime_target='candidate',
            reason='change', served_generation=1, home=tmp_path,
        )
        profile.record_suspect(ModelRole.RERANKING, 'fault', tmp_path)
        path = profile.state_path(tmp_path)
        payload = json.loads(path.read_text(encoding='utf-8'))
        mutate(payload[field])
        path.write_text(json.dumps(payload), encoding='utf-8')
        profile.invalidate_cache()

        assert profile.active_profile(tmp_path).provenance == 'corrupt'

    def test_pending_and_suspect_round_trip_into_the_snapshot(self, tmp_path):
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('dml.v1'),
            runtime_target='daecore-1.0+dml',
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        profile.record_pending(
            profile=profile.get_profile('cpu.v1'),
            runtime_target='daecore-1.1',
            reason='corpus-execution-change',
            served_generation=7,
            home=tmp_path,
        )
        profile.record_suspect(ModelRole.RERANKING, 'device removed', tmp_path)
        snapshot = profile.status_snapshot(tmp_path, include_live=False)
        assert snapshot['pending']['served_generation'] == 7
        assert snapshot['suspect']['reranking']['reason'] == 'device removed'
        profile.clear_pending(tmp_path)
        profile.clear_suspect(home=tmp_path)
        snapshot = profile.status_snapshot(tmp_path, include_live=False)
        assert snapshot['pending'] is None and snapshot['suspect'] is None

    def test_acceleration_unfinished_is_a_distinct_recorded_outcome(self, tmp_path):
        record = profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.FLOOR_PROFILE,
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='windows x64 with supported GPU',
            verification_detail='DirectML overlay install failed',
            acceleration_unfinished={
                'profile': 'dml.v1',
                'reason': 'network unreachable',
                'repair': 'daecore update --accelerator auto',
                'recorded_at': '2026-08-21T00:00:00+00:00',
            },
            home=tmp_path,
        )
        assert record.verification['result'] == 'unfinished'
        snapshot = profile.status_snapshot(tmp_path, include_live=False)
        assert snapshot['acceleration_unfinished']['profile'] == 'dml.v1'

    def test_restore_and_remove_round_trip(self, tmp_path):
        record = profile.write_activation(
            requested_mode='dml',
            requested_source='explicit',
            profile=profile.get_profile('dml.v1'),
            runtime_target='daecore-1.0+dml',
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        profile.remove_state(tmp_path)
        assert profile.active_profile(tmp_path).provenance == 'unconfigured'
        profile.restore_record(record, tmp_path)
        restored = profile.active_profile(tmp_path)
        assert restored.provenance == 'record'
        assert restored.profile.profile_id == 'dml.v1'

    def test_a_staged_candidate_realizes_the_pending_profile_only_inside_itself(
        self, tmp_path, monkeypatch,
    ):
        candidate = tmp_path / 'runtime' / 'daecore-1.1+cuda'
        candidate.mkdir(parents=True)
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('dml.v1'),
            runtime_target='daecore-1.0+dml',
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        profile.record_pending(
            profile=profile.get_profile('cuda-hybrid.v1'),
            runtime_target=str(candidate),
            reason='corpus-execution-change',
            served_generation=None,
            home=tmp_path,
        )
        # Every ordinary process keeps the authoritative old profile...
        assert profile.active_profile(tmp_path).profile.profile_id == 'dml.v1'
        # ...while a process whose interpreter lives inside the staged
        # candidate realizes the pending profile — that is the "rebuild
        # through the candidate" mechanism.
        monkeypatch.setattr('sys.prefix', str(candidate))
        profile.invalidate_cache()
        active = profile.active_profile(tmp_path)
        assert active.provenance == 'pending-candidate'
        assert active.profile.profile_id == 'cuda-hybrid.v1'


class TestCircuitBreaker:
    @pytest.fixture(autouse=True)
    def _fresh(self):
        circuit.reset_all_for_tests()
        yield
        circuit.reset_all_for_tests()

    def test_failures_cool_down_then_latch_and_success_clears(self):
        role = ModelRole.RERANKING
        assert circuit.should_attempt(role)
        snapshot = circuit.note_failure(role, 'boom')
        assert snapshot.state == 'cooling'
        assert not circuit.should_attempt(role)
        for index in range(circuit.LATCH_AFTER_CONSECUTIVE_FAILURES - 1):
            snapshot = circuit.note_failure(role, f'boom {index}')
        assert snapshot.state == 'latched'
        assert not circuit.should_attempt(role)
        circuit.note_success(role)
        assert circuit.should_attempt(role)
        assert circuit.snapshot_all() == {}

    def test_latching_persists_a_suspect_marker_when_a_record_exists(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        profile.invalidate_cache()
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('dml.v1'),
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
        )
        for index in range(circuit.LATCH_AFTER_CONSECUTIVE_FAILURES):
            circuit.note_failure(ModelRole.RERANKING, f'device lost {index}')
        record = profile.load_state_strict()
        assert record.suspect is not None
        assert 'reranking' in record.suspect
        circuit.note_success(ModelRole.RERANKING)
        assert profile.load_state_strict().suspect is None

    def test_first_success_after_restart_clears_the_durable_marker(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        profile.invalidate_cache()
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('dml.v1'),
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
        )
        profile.record_suspect(ModelRole.RERANKING, 'prior process failed')
        circuit.reset_all_for_tests()

        circuit.note_success(ModelRole.RERANKING)

        assert profile.load_state_strict().suspect is None


class TestRegistryDriftGuards:
    """The import-light registry restates owner-pinned identity literals;
    these guards are what makes that restatement safe."""

    def test_model_ids_match_the_release_policy(self):
        from daecore.inference.classifier import CLASSIFIER_BUNDLE
        from daecore.inference.profile import registry
        from daecore.storage.model_policy import EMBED_MODEL, RERANKER_MODEL

        assert registry.EMBED_MODEL_ID == EMBED_MODEL
        assert registry.RERANKER_MODEL_ID == RERANKER_MODEL
        assert registry.CLASSIFIER_BUNDLE_ID == CLASSIFIER_BUNDLE.bundle_id

    def test_rerank_realization_keys_match_the_registered_specs(self):
        from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS
        from daecore.inference.profile import registry

        spec = RERANK_BUNDLE_SPECS[registry.RERANKER_MODEL_ID]
        keys = {
            realization.realization
            for realization in (spec, *spec.serving_realizations)
        }
        assert keys == {registry.RERANK_CUDA_FP16, registry.RERANK_DML_FP32}

    def test_compatibility_contract_pins_the_registered_embedder_graph(self):
        from daecore.inference.model.registry import get_embed_spec
        from daecore.inference.profile import registry

        spec = get_embed_spec(registry.EMBED_MODEL_ID)
        contract = registry.GTE_INT8_QUERY_CPU_V1
        assert contract.model_id == spec.model_id
        assert contract.revision == spec.revision
        assert contract.onnx_file == spec.onnx_file

    def test_every_profile_respects_embedder_provider_exclusions(self):
        from daecore.inference.model.registry import get_embed_spec
        from daecore.inference.profile import registry

        spec = get_embed_spec(registry.EMBED_MODEL_ID)
        assert 'CUDAExecutionProvider' in spec.unsupported_providers
        for profile_spec in registry.RELEASE_PROFILES.values():
            corpus = profile_spec.placement(ModelRole.CORPUS_EMBEDDING)
            assert corpus.provider not in spec.unsupported_providers

    def test_classifier_placements_use_only_qualified_providers(self):
        """A selectable profile names only realizations the pinned bundle
        serves; a candidate profile names only the candidate's qualified
        realizations, and every fallback tier is a registered key."""
        from daecore.inference.classifier import CLASSIFIER_BUNDLE
        from daecore.inference.profile import registry

        pinned = {entry.key: entry.provider for entry in CLASSIFIER_BUNDLE.realizations}
        assert registry.CANDIDATE_PROFILES == {}
        for family, keys in (
            (registry.SELECTABLE_PROFILES, pinned),
        ):
            for spec in family.values():
                for role in (
                    ModelRole.BULK_CLASSIFICATION,
                    ModelRole.WRITE_CLASSIFICATION,
                ):
                    entry = spec.placement(role)
                    assert keys[entry.realization] == entry.provider, (spec.profile_id, role)
                    for fallback in entry.fallback_realizations:
                        assert fallback in keys, (spec.profile_id, role, fallback)

    def test_every_profile_shares_the_single_release_contract(self):
        from daecore.inference.profile import registry

        for spec in registry.RELEASE_PROFILES.values():
            assert (
                spec.embedding_compatibility.contract_id
                == registry.GTE_INT8_QUERY_CPU_V1.contract_id
            )
            corpus = spec.placement(ModelRole.CORPUS_EMBEDDING)
            query = spec.placement(ModelRole.QUERY_EMBEDDING)
            assert spec.embedding_compatibility.approves_corpus(corpus.realization)
            assert spec.embedding_compatibility.approves_query(query.realization)
