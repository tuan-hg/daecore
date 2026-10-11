"""Operation-authority contract for canonical checkpoint creation."""
from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES, OPERATION_REGISTRY


def test_checkpoint_declares_exact_cross_layer_authority() -> None:
    backup = OPERATION_REGISTRY[CLI_ENTRYPOINT_OPERATION_TYPES["memory backup"][0]]

    assert backup.permits(Authority.CANONICAL_STORE, Effect.MUTATE)
    assert backup.permits(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    assert backup.permits(Authority.KEY_MATERIAL, Effect.OBSERVE)
    assert not backup.permits(Authority.INDEX_GENERATION, Effect.OBSERVE)
