"""Execution-profile metadata fixtures shared by index read/write tests."""

from daecore.inference import profile as execution
from daecore.inference.hardware import ONNX_RUNTIME_VERSION
from daecore.inference.profile import (
    ModelRole,
    get_profile,
    profile_for_mode,
    write_activation,
)
from daecore.storage.index import metadata


def write_execution_profile(mode: str = 'cpu', runtime_target=None, *, home=None):
    """Persist one complete profile record for an already-proven test runtime."""
    return write_activation(
        home=home,
        requested_mode=mode,
        requested_source='explicit',
        profile=profile_for_mode(mode),
        runtime_target=str(runtime_target) if runtime_target is not None else None,
        onnx_runtime_version=ONNX_RUNTIME_VERSION,
        selection_reason='test fixture',
        verification_detail='provider and models proven by the fixture',
    )


def stamp_embedding_execution(connection, profile_id: str = 'cpu.r4') -> None:
    """Stamp one fixed registered profile without reading ambient user state."""
    selected = get_profile(profile_id)
    if selected is None:
        raise ValueError(f'unknown test execution profile: {profile_id}')
    _stamp(connection, selected)


def stamp_active_embedding_execution(connection) -> None:
    # Resolved per call, as a build would: a test that selects a profile gets its identity.
    _stamp(connection, execution.active_profile().profile)


def _stamp(connection, selected) -> None:
    corpus = selected.placement(ModelRole.CORPUS_EMBEDDING)
    query = selected.placement(ModelRole.QUERY_EMBEDDING)
    for key, value in (
        ('embed_compat_contract', selected.embedding_compatibility.contract_id),
        ('corpus_embed_provider', corpus.provider),
        ('corpus_embed_realization', corpus.realization),
        ('query_embed_realization', query.realization),
    ):
        metadata.set_meta(connection, key, value)
