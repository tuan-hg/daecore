"""Execution-profile authority: resolution, state, breaker, registry binding.

Behavior is proven through the public profile interface — resolution rules
over explicit hardware snapshots, the persisted record's fail-safe
interpretation, the shared circuit-breaker policy — plus the drift guards
that bind the import-light registry literals to the model owners they
restate.
"""
from __future__ import annotations

import json
import time

import pytest

import daecore.inference.profile as profile
from daecore.inference.profile import HardwareSnapshot, ModelRole

# Capacity, queue and request-budget pressure cools for its specified two seconds.
CAPACITY_COOLDOWN_SECONDS = 2.0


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
        (WIN_NVIDIA, 'cuda-hybrid.r3'),
        (WIN_AMD, 'vulkan.r1'),
        (WIN_INTEL, 'vulkan.r1'),
        (WIN_VIRTUAL, 'cpu.r4'),
        (WIN_NO_GPU, 'cpu.r4'),
        (WIN_ARM, 'cpu.r4'),
        (LINUX_NVIDIA, 'cuda-hybrid.r3'),
        (LINUX_NO_GPU, 'cpu.r4'),
        (LINUX_ARM_NVIDIA, 'cpu.r4'),
        (MACOS, 'cpu.r4'),
    ],
)
def test_automatic_resolution_is_deterministic(snapshot, expected):
    assert profile.resolve_auto(snapshot).profile.profile_id == expected


def test_windows_nvidia_auto_selects_cuda_and_vulkan_stays_explicit():
    """Resolution is vendor-based: NVIDIA hardware selects the CUDA profile
    on Windows as on Linux, Vulkan remains an explicit choice there."""
    assert profile.resolve_auto(WIN_NVIDIA).profile.profile_id == 'cuda-hybrid.r3'
    explicit = profile.resolve_requested('vulkan', WIN_NVIDIA)
    assert explicit.profile.profile_id == 'vulkan.r1'
    assert profile.supported_modes(WIN_NVIDIA) == ('auto', 'cpu', 'vulkan', 'cuda')


@pytest.mark.parametrize(
    ('snapshot', 'mode'),
    [
        (LINUX_NO_GPU, 'vulkan'),
        (LINUX_NO_GPU, 'cuda'),
        (WIN_NO_GPU, 'vulkan'),
        (MACOS, 'cuda'),
        (WIN_ARM, 'vulkan'),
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
        assert profile.resolve_requested('cpu', snapshot).profile.profile_id == 'cpu.r4'


class TestPersistedState:
    def test_activation_round_trip_drives_placements(self, tmp_path):
        record = profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('vulkan.r1'),
            runtime_target='daecore-1.0+vulkan',
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        assert record.verification['result'] == 'pass'
        active = profile.active_profile(tmp_path)
        assert active.provenance == 'record'
        corpus = profile.placement(ModelRole.CORPUS_EMBEDDING, tmp_path)
        assert corpus.provider == 'WebGpuExecutionProvider'
        assert corpus.realization == 'fp32-vulkan'
        assert profile.placement(
            ModelRole.QUERY_EMBEDDING, tmp_path,
        ).provider_chain == ('CPUExecutionProvider',)

    def test_missing_state_is_the_visible_unconfigured_floor(self, tmp_path):
        active = profile.active_profile(tmp_path)
        assert active.profile.profile_id == 'cpu.r4'
        assert active.provenance == 'unconfigured'
        assert active.repair == profile.PROFILE_STATE_REPAIR
        assert profile.load_state_strict(tmp_path) is None

    def test_corrupt_state_fails_safe_and_strict_readers_raise(self, tmp_path):
        path = profile.state_path(tmp_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{not json', encoding='utf-8')
        profile.invalidate_cache()
        active = profile.active_profile(tmp_path)
        assert active.provenance == 'corrupt'
        assert active.profile.profile_id == 'cpu.r4'
        assert active.repair == 'daecore doctor -v'
        with pytest.raises(profile.ProfileStateError, match='daecore doctor -v'):
            profile.load_state_strict(tmp_path)
        assert path.read_text(encoding='utf-8') == '{not json'

    def test_unreadable_state_is_corrupt_not_absent(self, tmp_path, monkeypatch):
        from pathlib import Path

        record = profile.state_path(tmp_path)
        stat = Path.stat

        def denied(path, *args, **kwargs):
            if path == record:
                raise PermissionError('denied')
            return stat(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'stat', denied)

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
            profile=profile.get_profile('vulkan.r1'),
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        path = profile.state_path(tmp_path)
        payload = json.loads(path.read_text(encoding='utf-8'))
        payload['roles']['corpus_embedding']['provider'] = 'CUDAExecutionProvider'
        path.write_text(json.dumps(payload), encoding='utf-8')
        profile.invalidate_cache()

        active = profile.active_profile(tmp_path)
        assert active.provenance == 'corrupt'
        assert active.profile.profile_id == 'cpu.r4'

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
            profile=profile.get_profile('vulkan.r1'), runtime_target=None,
            onnx_runtime_version='1.24.4', selection_reason='test',
            verification_detail='test', home=tmp_path,
        )
        profile.record_pending(
            profile=profile.get_profile('cpu.r4'), runtime_target='candidate',
            reason='change', served_generation=1, home=tmp_path,
        )
        profile.record_suspect(ModelRole.RERANKING, 'fault', tmp_path)
        path = profile.state_path(tmp_path)
        payload = json.loads(path.read_text(encoding='utf-8'))
        mutate(payload[field])
        path.write_text(json.dumps(payload), encoding='utf-8')
        profile.invalidate_cache()

        assert profile.active_profile(tmp_path).provenance == 'corrupt'

    def test_a_cpu_record_from_before_cpu_reranking_still_reads_and_update_keeps_the_choice(self, tmp_path):
        """An install from the release whose CPU profile served no reranker
        recorded `cpu.r3` with reranking unserved. Update must still read that
        record, keep the operator's explicit CPU choice and move it to the
        current CPU profile; rejecting it would re-select from the runtime."""
        import sys

        from daecore.daemon import embedding_transition

        profile.write_activation(
            requested_mode='cpu', requested_source='explicit', profile=profile.profile_for_mode('cpu'),
            runtime_target=None, onnx_runtime_version='1.24.4', selection_reason='operator chose CPU',
            verification_detail='test', home=tmp_path,
        )
        path = profile.state_path(tmp_path)
        payload = json.loads(path.read_text(encoding='utf-8'))
        payload['active_profile'] = 'cpu.r3'
        payload['roles']['reranking'] = {'provider': None, 'realization': None}
        path.write_text(json.dumps(payload), encoding='utf-8')
        profile.invalidate_cache()

        view = profile.load_state(tmp_path)
        assert view.kind == 'configured' and view.record.active_profile == 'cpu.r3'
        target, mode, source, reason = profile.select_update_target(None, view.record, sys.executable)
        assert (target.profile_id, mode, source) == ('cpu.r4', 'cpu', 'explicit')
        assert reason == 'cpu.r3 replaced by cpu.r4; kept cpu'
        assert embedding_transition.profile_record_needs_rewrite(
            view.record, target_profile=target, requested_mode=mode, requested_source=source,
            current_runtime=None, runtime_version='1.24.4', runtime_distribution=profile.distribution_for_mode('cpu'),
            profile_suspect=False,
        )

    def test_pending_and_suspect_round_trip_into_the_snapshot(self, tmp_path):
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('vulkan.r1'),
            runtime_target='daecore-1.0+vulkan',
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        profile.record_pending(
            profile=profile.get_profile('cpu.r4'),
            runtime_target='daecore-1.1',
            reason='corpus-execution-change',
            served_generation=7,
            home=tmp_path,
        )
        profile.record_suspect(ModelRole.RERANKING, 'device removed', tmp_path)
        snapshot = profile.status_snapshot(tmp_path, include_live=False)
        assert snapshot['pending']['served_generation'] == 7
        assert snapshot['suspect']['reranking']['reason'] == 'device removed'
        profile.clear_suspect(home=tmp_path)
        snapshot = profile.status_snapshot(tmp_path, include_live=False)
        assert snapshot['suspect'] is None
        assert snapshot['pending']['served_generation'] == 7
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('cpu.r4'),
            runtime_target='daecore-1.1',
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        snapshot = profile.status_snapshot(tmp_path, include_live=False)
        assert snapshot['pending'] is None

    def test_acceleration_unfinished_is_a_distinct_recorded_outcome(self, tmp_path):
        record = profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.FLOOR_PROFILE,
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='windows x64 with supported GPU',
            verification_detail='Vulkan overlay install failed',
            acceleration_unfinished={
                'profile': 'vulkan.r1',
                'reason': 'network unreachable',
                'repair': 'daecore setup --accelerator auto',
                'recorded_at': '2026-08-21T00:00:00+00:00',
            },
            home=tmp_path,
        )
        assert record.verification['result'] == 'unfinished'
        snapshot = profile.status_snapshot(tmp_path, include_live=False)
        assert snapshot['acceleration_unfinished']['profile'] == 'vulkan.r1'

    def test_restore_and_remove_round_trip(self, tmp_path):
        record = profile.write_activation(
            requested_mode='vulkan',
            requested_source='explicit',
            profile=profile.get_profile('vulkan.r1'),
            runtime_target='daecore-1.0+vulkan',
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
        assert restored.profile.profile_id == 'vulkan.r1'

    def test_a_staged_candidate_realizes_the_pending_profile_only_inside_itself(
        self, tmp_path, monkeypatch,
    ):
        candidate = tmp_path / 'runtime' / 'daecore-1.1+cuda'
        candidate.mkdir(parents=True)
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('vulkan.r1'),
            runtime_target='daecore-1.0+vulkan',
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
            home=tmp_path,
        )
        profile.record_pending(
            profile=profile.get_profile('cuda-hybrid.r3'),
            runtime_target=str(candidate),
            reason='corpus-execution-change',
            served_generation=None,
            home=tmp_path,
        )
        # Every ordinary process keeps the authoritative old profile...
        assert profile.active_profile(tmp_path).profile.profile_id == 'vulkan.r1'
        # ...while a process whose interpreter lives inside the staged
        # candidate realizes the pending profile — that is the "rebuild
        # through the candidate" mechanism.
        monkeypatch.setattr('sys.prefix', str(candidate))
        profile.invalidate_cache()
        active = profile.active_profile(tmp_path)
        assert active.provenance == 'pending-candidate'
        assert active.profile.profile_id == 'cuda-hybrid.r3'


class TestCircuitBreaker:
    @pytest.fixture(autouse=True)
    def _fresh(self):
        profile.reset_breakers_for_tests()
        yield
        profile.reset_breakers_for_tests()

    def test_failures_cool_down_then_latch_and_success_clears(self):
        role = ModelRole.RERANKING
        assert profile.should_attempt(role)
        snapshot = profile.note_failure(role, 'boom')
        assert snapshot.state == 'cooling'
        assert not profile.should_attempt(role)
        for index in range(profile.LATCH_AFTER_CONSECUTIVE_FAILURES - 1):
            snapshot = profile.note_failure(role, f'boom {index}')
        assert snapshot.state == 'latched'
        assert not profile.should_attempt(role)
        profile.note_success(role)
        assert profile.should_attempt(role)
        assert profile.breaker_snapshots() == {}

    @pytest.mark.parametrize('code', ['gpu_context_failed', 'gpu_worker_failed', 'gpu_worker_suspect'])
    def test_a_fault_the_worker_recovers_neither_counts_nor_cools_its_role(self, code):
        from daecore.inference.failures import AcceleratorError, FailureEvidence

        role = ModelRole.RERANKING
        reported = AcceleratorError(code, provider='CUDAExecutionProvider',
                                    evidence=FailureEvidence(scope='worker', worker_generation=3))
        # Its worker's recovery owner paces the retry; a role timer would add
        # a second, longer wait on top of it.
        for _ in range(profile.LATCH_AFTER_CONSECUTIVE_FAILURES):
            assert profile.note_failure(role, reported).state == 'closed'
        assert profile.should_attempt(role)
        assert profile.breaker_snapshots() == {}
        # The same fault from an in-process session has no recovery owner.
        local = AcceleratorError(code, provider='CUDAExecutionProvider', evidence=FailureEvidence(scope='worker'))
        assert profile.note_failure(role, local).state == 'cooling'

    @pytest.mark.parametrize('code', ['gpu_queue_timeout', 'gpu_request_deadline', 'gpu_availability_timeout'])
    def test_a_callers_spent_time_neither_cools_nor_pauses_its_role(self, monkeypatch, code):
        from daecore.inference.failures import AcceleratorError

        now = [100.]
        monkeypatch.setattr(time, 'monotonic', lambda: now[0])
        role = ModelRole.RERANKING
        spent = AcceleratorError(code, provider='CUDAExecutionProvider')
        assert profile.note_failure(role, spent).state == 'closed'
        assert profile.should_attempt(role) and profile.breaker_snapshots() == {}
        # Nor does it pause the retry a real fault's cooldown allows.
        profile.note_failure(role, 'device lost')
        now[0] += profile.RETRY_COOLDOWN_SECONDS - .5
        profile.note_failure(role, spent)
        now[0] += 1
        assert profile.should_attempt(role)
        assert profile.breaker_snapshot(role).last_failure_reason == 'device lost'

    def test_a_latched_role_retries_on_its_own_and_backs_off_when_it_still_fails(self, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr(time, 'monotonic', lambda: now[0])
        role = ModelRole.RERANKING
        for index in range(profile.LATCH_AFTER_CONSECUTIVE_FAILURES):
            snapshot = profile.note_failure(role, f'boom {index}')
        assert snapshot.state == 'latched'
        wait = profile.LATCHED_RETRY_SECONDS
        now[0] += wait - 1
        assert not profile.should_attempt(role)
        now[0] += 1
        # The next real use may try the model once the wait has passed.
        assert profile.should_attempt(role)
        assert profile.note_failure(role, 'still broken').state == 'latched'
        # A failed retry doubles the wait, up to its cap.
        for _ in range(12):
            wait = min(profile.LATCHED_RETRY_CAP_SECONDS, wait * 2)
            now[0] += wait - 1
            assert not profile.should_attempt(role)
            now[0] += 1
            assert profile.should_attempt(role)
            profile.note_failure(role, 'still broken')
        assert wait == profile.LATCHED_RETRY_CAP_SECONDS
        now[0] += wait
        profile.note_success(role)
        assert profile.should_attempt(role)
        assert profile.breaker_snapshots() == {}

    def _latch(self, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr(time, 'monotonic', lambda: now[0])
        for index in range(profile.LATCH_AFTER_CONSECUTIVE_FAILURES):
            profile.note_failure(ModelRole.RERANKING, f'boom {index}')
        return now

    def test_calls_failing_together_in_one_retry_double_the_wait_once(self, monkeypatch):
        role = ModelRole.RERANKING
        now = self._latch(monkeypatch)
        wait = profile.LATCHED_RETRY_SECONDS
        now[0] += wait
        # Calls already running share the retried session, so each may report its failure.
        profile.note_failure(role, 'still broken')
        now[0] += 1
        profile.note_failure(role, 'still broken')
        now[0] += 2 * wait - 2
        assert not profile.should_attempt(role)
        now[0] += 1
        assert profile.should_attempt(role)

    def test_memory_pressure_during_a_retry_pauses_it_without_counting_as_its_failure(self, monkeypatch):
        from daecore.inference.failures import AcceleratorError

        role = ModelRole.RERANKING
        pressure = AcceleratorError('gpu_memory_insufficient', provider='CUDAExecutionProvider')
        now = self._latch(monkeypatch)
        wait = profile.LATCHED_RETRY_SECONDS
        # Before the retry is due, pressure changes nothing.
        now[0] += 10
        profile.note_failure(role, pressure)
        now[0] += wait - 10
        assert profile.should_attempt(role)
        # A retry refused for memory waits briefly instead of running on every call.
        assert profile.note_failure(role, pressure).state == 'latched'
        assert not profile.should_attempt(role)
        now[0] += 1
        # A real failure inside that pause is still the retry's failure.
        profile.note_failure(role, 'still broken')
        now[0] += 2 * wait - 1
        assert not profile.should_attempt(role)
        now[0] += 1
        assert profile.should_attempt(role)
        # After the pause alone, the same retry may run again.
        profile.note_failure(role, pressure)
        assert not profile.should_attempt(role)
        now[0] += 2
        assert profile.should_attempt(role)

    @pytest.mark.parametrize('code', ['gpu_memory_insufficient', 'gpu_allocation_failed', 'gpu_capacity_unknown'])
    def test_pressure_recovers_without_latching_or_erasing_a_real_fault(self, monkeypatch, code):
        from daecore.inference.failures import AcceleratorError

        clock = [100.]
        monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
        role = ModelRole.RERANKING
        pressure = AcceleratorError(code, provider='CUDAExecutionProvider')
        for _ in range(profile.LATCH_AFTER_CONSECUTIVE_FAILURES + 1):
            snapshot = profile.note_failure(role, pressure)
            assert snapshot.state == 'cooling' and snapshot.temporary
            assert snapshot.consecutive_failures == 0
            assert profile.breaker_snapshots()[role.value]['temporary'] is True
            clock[0] += CAPACITY_COOLDOWN_SECONDS
            assert profile.should_attempt(role)
        profile.note_failure(role, RuntimeError('device lost'))
        clock[0] += 1
        snapshot = profile.note_failure(role, pressure)
        assert not snapshot.temporary and snapshot.last_failure_reason == 'device lost'
        assert snapshot.consecutive_failures == 1
        clock[0] += CAPACITY_COOLDOWN_SECONDS
        assert not profile.should_attempt(role), 'pressure cannot shorten a provider-fault cooldown'
        clock[0] += profile.RETRY_COOLDOWN_SECONDS
        assert profile.should_attempt(role)
        snapshot = profile.note_failure(role, pressure)
        assert not snapshot.temporary and snapshot.last_failure_reason == 'device lost'
        assert snapshot.consecutive_failures == 1, 'expiry of cooldown is not proof of recovery'
        profile.note_success(role)
        assert profile.should_attempt(role) and profile.breaker_snapshots() == {}

    def test_memory_pressure_after_a_real_fault_still_pauses_the_next_try(self, monkeypatch):
        from daecore.inference.failures import AcceleratorError

        clock = [100.]
        monkeypatch.setattr(time, 'monotonic', lambda: clock[0])
        role = ModelRole.RERANKING
        pressure = AcceleratorError('gpu_memory_insufficient', provider='CUDAExecutionProvider')
        profile.note_failure(role, RuntimeError('device lost'))
        clock[0] += profile.RETRY_COOLDOWN_SECONDS
        assert profile.should_attempt(role)
        profile.note_failure(role, pressure)
        # Without the pause, every request would load the model again while memory stays short.
        assert not profile.should_attempt(role)
        clock[0] += CAPACITY_COOLDOWN_SECONDS
        assert profile.should_attempt(role)

    def test_latching_persists_a_suspect_marker_when_a_record_exists(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        profile.invalidate_cache()
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('vulkan.r1'),
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
        )
        for index in range(profile.LATCH_AFTER_CONSECUTIVE_FAILURES):
            profile.note_failure(ModelRole.RERANKING, f'device lost {index}')
        record = profile.load_state_strict()
        assert record.suspect is not None
        assert 'reranking' in record.suspect
        profile.note_success(ModelRole.RERANKING)
        assert profile.load_state_strict().suspect is None

    def test_first_success_after_restart_clears_the_durable_marker(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        profile.invalidate_cache()
        profile.write_activation(
            requested_mode='auto',
            requested_source='auto',
            profile=profile.get_profile('vulkan.r1'),
            runtime_target=None,
            onnx_runtime_version='1.24.4',
            selection_reason='test',
            verification_detail='test',
        )
        profile.record_suspect(ModelRole.RERANKING, 'prior process failed')
        profile.reset_breakers_for_tests()

        profile.note_success(ModelRole.RERANKING)

        assert profile.load_state_strict().suspect is None


class TestRegistryDriftGuards:
    """The import-light registry restates owner-pinned identity literals;
    these guards are what makes that restatement safe."""

    def test_model_ids_match_the_release_policy(self):
        from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
        from daecore.storage.index.model_policy import EMBED_MODEL, RERANKER_MODEL

        owners = {
            ModelRole.CORPUS_EMBEDDING: EMBED_MODEL,
            ModelRole.QUERY_EMBEDDING: EMBED_MODEL,
            ModelRole.RERANKING: RERANKER_MODEL,
            ModelRole.BULK_CLASSIFICATION: CLASSIFIER_BUNDLE.bundle_id,
        }
        named = {
            (spec.profile_id, entry.role): entry.model_id
            for spec in profile.PROFILES.values() for entry in spec.placements
        }
        assert {role for _profile, role in named} == set(owners)
        for (profile_id, role), model_id in named.items():
            assert model_id == owners[role], (profile_id, role)




    def test_classifier_placements_use_only_qualified_providers(self):
        """A selectable profile names only realizations the pinned bundle
        serves, on the provider each is qualified for, and every fallback
        tier is one of them."""
        from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

        pinned = {entry.key: entry.provider for entry in CLASSIFIER_BUNDLE.realizations}
        for spec in profile.PROFILES.values():
            entry = spec.placement(ModelRole.BULK_CLASSIFICATION)
            assert pinned[entry.realization] == entry.provider, spec.profile_id
            for fallback in entry.fallback_realizations:
                assert fallback in pinned, (spec.profile_id, fallback)
