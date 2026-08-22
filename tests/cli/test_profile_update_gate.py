"""Profile updates rebuild on exact corpus execution changes."""
from pathlib import Path

from daecore.cli import update_commands
from daecore.inference import profile


def _identity(profile_id: str, *, generation: int = 7):
    selected = profile.get_profile(profile_id)
    corpus = selected.placement(profile.ModelRole.CORPUS_EMBEDDING)
    query = selected.placement(profile.ModelRole.QUERY_EMBEDDING)
    return update_commands._ServedEmbeddingIdentity(
        contract=selected.embedding_compatibility.contract_id,
        corpus_provider=str(corpus.provider),
        corpus_realization=str(corpus.realization),
        query_realization=str(query.realization),
        generation=generation,
    )


def test_same_contract_still_rebuilds_when_corpus_realization_changes():
    served = _identity('dml.v1')
    target = profile.get_profile('cuda-hybrid.v1')

    assert served.contract == target.embedding_compatibility.contract_id
    assert update_commands._embedding_transition_required(served, target)


def test_cpu_to_cuda_hybrid_keeps_the_exact_corpus_realization():
    served = _identity('cpu.v1')
    target = profile.get_profile('cuda-hybrid.v1')

    assert not update_commands._embedding_transition_required(served, target)


def test_no_served_index_needs_no_transition_rebuild():
    assert not update_commands._embedding_transition_required(
        None, profile.get_profile('dml.v1'),
    )


def test_profile_record_rewrites_when_its_runtime_target_is_stale():
    current = Path('C:/runtime/current')
    record = profile.build_activation_record(
        requested_mode='auto', requested_source='auto',
        profile=profile.get_profile('cpu.v1'),
        runtime_target='C:/runtime/old', onnx_runtime_version='1.24.4',
        selection_reason='test', verification_detail='test',
    )

    assert update_commands._profile_record_needs_rewrite(
        record,
        target_profile=profile.get_profile('cpu.v1'),
        requested_mode='auto', requested_source='auto',
        current_runtime=current, runtime_version='1.24.4',
        runtime_distribution='onnxruntime',
    )


def test_model_preparation_cannot_be_skipped_during_profile_activation():
    reason = update_commands._skip_models_refusal_reason(
        skip_models=True,
        accelerator_pending=True,
        profile_state_pending=False,
        embedding_execution_change=False,
    )

    assert 'activation prerequisite' in reason


def test_profile_only_drift_runs_its_registered_refresh_command():
    action = update_commands._ReconcileAction(
        'embedding-compatibility', ('refresh', '--all'),
    )

    assert update_commands._migration_commands('daecore', [action]) == [
        ['daecore', 'refresh', '--all'],
    ]
    assert update_commands._pending_reconcile_hint([action]) == (
        'run `daecore refresh --all`'
    )


def test_suspect_runtime_requires_a_fresh_proof(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    profile.write_activation(
        requested_mode='cpu', requested_source='explicit',
        profile=profile.get_profile('cpu.v1'), runtime_target=None,
        onnx_runtime_version='1.24.4', selection_reason='test',
        verification_detail='test',
    )
    profile.record_suspect(profile.ModelRole.CORPUS_EMBEDDING, 'device failure')
    record = profile.load_state_strict()

    assert update_commands._profile_record_needs_rewrite(
        record,
        target_profile=profile.get_profile('cpu.v1'),
        requested_mode='cpu', requested_source='explicit',
        current_runtime=None, runtime_version='1.24.4',
        runtime_distribution='onnxruntime',
    )
