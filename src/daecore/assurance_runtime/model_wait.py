"""Repeat Doctor's model test alone while it is only refused for now, as when memory is short."""
from __future__ import annotations


# Not in inference.model_preparation: an update tests the models again when any file that module imports has changed.
def wait_until_models_run(config) -> None:
    """Return once no model's test is refused for now, or when a :class:`MemoryWait` is over.

    Any other fault ends the wait too, so that the caller's own check can name it."""
    from daecore.assurance.providers import ObservationUnavailable
    from daecore.inference.assurance_provider import inspect_model_execution
    from daecore.inference.model_preparation import MemoryWait

    wait = MemoryWait()
    refused_at = wait.clock()
    while wait.clock() - refused_at < wait.seconds:
        wait.sleep(wait.interval)
        try:
            inspect_model_execution(config)
        except ObservationUnavailable:
            continue
        except Exception:  # noqa: BLE001 - the caller's own check names it
            pass
        return


__all__ = ['wait_until_models_run']
