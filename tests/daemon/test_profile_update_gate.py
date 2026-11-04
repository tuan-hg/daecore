"""Profile updates rebuild on exact corpus execution changes."""
from pathlib import Path

import pytest

from daecore.daemon import (
    embedding_transition,
)
from daecore.inference import profile


def _identity(profile_id: str, *, generation: int = 7):
    selected = profile.get_profile(profile_id)
    corpus = selected.placement(profile.ModelRole.CORPUS_EMBEDDING)
    query = selected.placement(profile.ModelRole.QUERY_EMBEDDING)
    return embedding_transition.ServedEmbeddingIdentity(
        contract=selected.embedding_compatibility.contract_id,
        corpus_provider=str(corpus.provider),
        corpus_realization=str(corpus.realization),
        query_realization=str(query.realization),
        generation=generation,
    )


@pytest.mark.parametrize('source', ['cpu.r3', 'vulkan.r1'])
def test_same_contract_still_rebuilds_when_corpus_realization_changes(source):
    served = _identity(source)
    target = profile.get_profile('cuda-hybrid.r3')

    assert served.contract == target.embedding_compatibility.contract_id
    assert embedding_transition.embedding_transition_required(served, target)


@pytest.mark.parametrize('profile_id', ['cpu.r3', 'vulkan.r1', 'cuda-hybrid.r3'])
def test_same_profile_keeps_the_exact_corpus_realization(profile_id):
    served = _identity(profile_id)
    target = profile.get_profile(profile_id)

    assert not embedding_transition.embedding_transition_required(served, target)


def test_no_served_index_needs_no_transition_rebuild():
    assert not embedding_transition.embedding_transition_required(
        None, profile.get_profile('vulkan.r1'),
    )


def test_present_base_index_is_debt_even_when_execution_stamps_match():
    assert embedding_transition.embedding_transition_required(
        _identity('cpu.r3', generation=None), profile.get_profile('cpu.r3'),
    )


def test_profile_record_rewrites_when_its_runtime_target_is_stale():
    current = Path('C:/runtime/current')
    record = profile.build_activation_record(
        requested_mode='auto', requested_source='auto',
        profile=profile.get_profile('cpu.r3'),
        runtime_target='C:/runtime/old', onnx_runtime_version='1.24.4',
        selection_reason='test', verification_detail='test',
    )

    assert embedding_transition.profile_record_needs_rewrite(
        record,
        target_profile=profile.get_profile('cpu.r3'),
        requested_mode='auto', requested_source='auto',
        current_runtime=current, runtime_version='1.24.4',
        runtime_distribution='onnxruntime',
        profile_suspect=False,
    )


def _resolve(root, version, **kwargs):
    kwargs.setdefault('protected', ())
    from daecore.daemon.runtime_install import resolve_candidate_target
    return resolve_candidate_target(root, version, **kwargs)


def test_candidate_target_reclaims_an_abandoned_attempt(tmp_path):
    from daecore.daemon.runtime import enroll_runtime

    # An interrupted or failed install leaves its directory behind; the next
    # attempt removes it and builds under the plain name instead of adding a
    # suffix that pushes the deepest installed file past the Windows limit.
    root = tmp_path / 'runtime'
    stale = root / 'daecore-0.2.0+srcabc.cuda'
    (stale / 'Lib').mkdir(parents=True)
    (stale / 'Lib' / 'left.py').write_text('x', encoding='utf-8')
    # Every attempt enrolls its environment before installing into it.
    enroll_runtime(stale)

    version, notes = _resolve(
        root, '0.2.0+srcabc.cuda', current_runtime=root / 'daecore-0.2.0+srcold',
    )

    assert version == '0.2.0+srcabc.cuda'
    assert not stale.exists()
    assert [level for level, _label, _detail in notes] == ['info']


def test_candidate_target_suffixes_the_active_runtime(tmp_path):
    root = tmp_path / 'runtime'
    active = root / 'daecore-0.2.0+srcabc.cuda'
    active.mkdir(parents=True)

    version, notes = _resolve(root, '0.2.0+srcabc.cuda', current_runtime=active)

    assert version == '0.2.0+srcabc.cuda.r1'
    assert active.exists()
    assert notes == []


def test_candidate_target_suffixes_a_dangling_pointer_target(tmp_path):
    root = tmp_path / 'runtime'
    root.mkdir()
    missing = root / 'daecore-0.2.0+srcabc.cuda'

    version, _notes = _resolve(root, '0.2.0+srcabc.cuda', current_runtime=missing)

    assert version == '0.2.0+srcabc.cuda.r1'


def test_candidate_target_protects_a_pending_candidate_and_counts_up(tmp_path):
    root = tmp_path / 'runtime'
    pending = root / 'daecore-0.2.0+srcabc.cuda'
    pending.mkdir(parents=True)
    (root / 'daecore-0.2.0+srcabc.cuda.r1').mkdir()

    version, notes = _resolve(
        root, '0.2.0+srcabc.cuda',
        current_runtime=root / 'daecore-old', protected=(pending,),
    )

    assert version == '0.2.0+srcabc.cuda.r2'
    assert pending.exists()
    assert notes == []


def test_candidate_target_suffixes_when_the_leftover_cannot_be_removed(
    tmp_path, monkeypatch,
):
    root = tmp_path / 'runtime'
    stuck = root / 'daecore-0.2.0+srcabc.cuda'
    stuck.mkdir(parents=True)
    monkeypatch.setattr('daecore.daemon.runtime_install.remove_runtime_tree', lambda path: False)

    version, notes = _resolve(root, '0.2.0+srcabc.cuda', current_runtime=root / 'daecore-old')

    assert version == '0.2.0+srcabc.cuda.r1'
    assert [level for level, _label, _detail in notes] == ['warn']


@pytest.mark.parametrize('protected_suffix', ['', '.r1'])
def test_candidate_target_never_selects_missing_protected_paths(tmp_path, protected_suffix):
    active = tmp_path / 'daecore-0.2.0'
    protected = tmp_path / f'daecore-0.2.0{protected_suffix}'

    version, _notes = _resolve(
        tmp_path, '0.2.0', current_runtime=active, protected=(protected,),
    )

    assert tmp_path / f'daecore-{version}' not in {active, protected}


def test_candidate_target_cannot_delete_when_identity_is_unreadable(tmp_path, monkeypatch):
    active = tmp_path / 'active-alias'
    active.mkdir()
    candidate = tmp_path / 'daecore-0.2.0'
    candidate.mkdir()
    sentinel = candidate / 'keep'
    sentinel.write_bytes(b'active')
    path_type = type(active)
    resolve = path_type.resolve

    def unreadable(path, *args, **kwargs):
        if path == active:
            raise OSError('identity unavailable')
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(path_type, 'resolve', unreadable)
    with pytest.raises(OSError, match='identity unavailable'):
        _resolve(tmp_path, '0.2.0', current_runtime=active)
    assert sentinel.read_bytes() == b'active'


def test_suspect_runtime_requires_a_fresh_proof(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    profile.invalidate_cache()
    profile.write_activation(
        requested_mode='cpu', requested_source='explicit',
        profile=profile.get_profile('cpu.r3'), runtime_target=None,
        onnx_runtime_version='1.24.4', selection_reason='test',
        verification_detail='test',
    )
    profile.record_suspect(profile.ModelRole.CORPUS_EMBEDDING, 'device failure')
    record = profile.load_state_strict()

    assert embedding_transition.profile_record_needs_rewrite(
        record,
        target_profile=profile.get_profile('cpu.r3'),
        requested_mode='cpu', requested_source='explicit',
        current_runtime=None, runtime_version='1.24.4',
        runtime_distribution='onnxruntime',
        profile_suspect=profile.effective_suspect(profile.active_profile()) is not None,
    )


def test_classifier_ledger_degradation_requires_fresh_update_proof(tmp_path, monkeypatch, configuration_authority):
    from daecore.classifier_installation import publish_installation

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    # Only an installed classifier's faults can degrade the selected profile.
    publish_installation(True)
    selected = profile.get_profile('cuda-hybrid.r3')
    profile.write_activation(
        requested_mode='cuda', requested_source='explicit', profile=selected,
        runtime_target=None, onnx_runtime_version='1.24.4', selection_reason='test', verification_detail='test',
    )
    record = profile.load_state_strict()
    assert record.suspect is None
    kwargs = dict(target_profile=selected, requested_mode='cuda', requested_source='explicit',
                  current_runtime=None, runtime_version='1.24.4', runtime_distribution='onnxruntime-gpu')
    assert not embedding_transition.profile_record_needs_rewrite(record, **kwargs, profile_suspect=False)
    profile.default_circuits().note_incident(profile.ModelRole.BULK_CLASSIFICATION, 'CUDAExecutionProvider', 'native fault')
    assert embedding_transition.profile_record_needs_rewrite(
        record, **kwargs, profile_suspect=profile.effective_suspect(profile.active_profile()) is not None,
    )
