"""Execution-profile metadata fixtures shared by index read/write tests."""
from daecore import storage
from daecore.inference.profile import (
    ModelRole,
    active_profile,
    get_profile,
    profile_for_mode,
    write_activation,
)


def write_execution_profile(mode: str = 'cpu', runtime_target=None):
    """Persist one complete profile record for an already-proven test runtime."""
    return write_activation(
        requested_mode=mode,
        requested_source='explicit',
        profile=profile_for_mode(mode),
        runtime_target=str(runtime_target) if runtime_target is not None else None,
        onnx_runtime_version='1.24.4',
        selection_reason='test fixture',
        verification_detail='provider and models proven by the fixture',
    )


def stamp_embedding_execution(connection, profile_id: str = 'cpu.v1') -> None:
    """Stamp one fixed registered profile without reading ambient user state."""
    selected = get_profile(profile_id)
    if selected is None:
        raise ValueError(f'unknown test execution profile: {profile_id}')
    _stamp(connection, selected)


def stamp_active_embedding_execution(connection) -> None:
    _stamp(connection, active_profile().profile)


def _stamp(connection, selected) -> None:
    corpus = selected.placement(ModelRole.CORPUS_EMBEDDING)
    query = selected.placement(ModelRole.QUERY_EMBEDDING)
    for key, value in (
        ('embed_compat_contract', selected.embedding_compatibility.contract_id),
        ('corpus_embed_provider', corpus.provider),
        ('corpus_embed_realization', corpus.realization),
        ('query_embed_realization', query.realization),
    ):
        storage.set_meta(connection, key, value)
def allow_cpu_rollback(monkeypatch, runtime_commands, rollback_target) -> None:
    """Pin one valid CPU rollback target for CLI behavior tests."""
    from types import SimpleNamespace

    from daecore.inference import profile

    monkeypatch.setattr(
        runtime_commands, '_resolve_rollback_profile',
        lambda _target: (profile, profile.get_profile('cpu.v1'), 'cpu', '1.24.4'),
    )
    monkeypatch.setattr(profile, 'load_state', lambda: SimpleNamespace(record=None))
    monkeypatch.setattr(profile, 'write_activation', lambda **_kwargs: None)
    monkeypatch.setattr(
        runtime_commands.runtime, 'health',
        lambda: SimpleNamespace(has_rollback=True, rollback_target=rollback_target),
    )
