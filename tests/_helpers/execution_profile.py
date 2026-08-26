"""Execution-profile metadata fixtures shared by index read/write tests."""
from daecore import paths, storage
from daecore.inference.profile import (
    ModelRole,
    active_profile,
    get_profile,
    profile_for_mode,
    write_activation,
)

ONNX_RUNTIME_VERSION = '1.24.4'


def write_execution_profile(mode: str = 'cpu', runtime_target=None):
    """Persist one complete profile record for an already-proven test runtime."""
    return write_activation(
        requested_mode=mode,
        requested_source='explicit',
        profile=profile_for_mode(mode),
        runtime_target=str(runtime_target) if runtime_target is not None else None,
        onnx_runtime_version=ONNX_RUNTIME_VERSION,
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


def allow_cpu_rollback(monkeypatch, rollback_target) -> None:
    """Satisfy the activation owner's rollback preflight for a CPU target.

    The owner refuses a rollback unless a recorded marker names the target,
    the active profile record is authoritative, and the target runtime
    realizes the same corpus embedding as the active one. Establishes all
    three against the caller's ``DAECORE_HOME``: a real ``current.rollback``
    marker, a persisted CPU record, and a runtime identity probe that answers
    CPU for the target's interpreter.
    """
    from daecore.inference import accelerator

    rollback_target.mkdir(parents=True, exist_ok=True)
    marker = paths.home() / 'runtime' / 'current.rollback'
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f'{rollback_target}\n', encoding='utf-8')
    monkeypatch.setattr(
        accelerator, 'inspect_runtime_identity',
        lambda _python: ('cpu', ONNX_RUNTIME_VERSION),
    )
    write_execution_profile('cpu')
