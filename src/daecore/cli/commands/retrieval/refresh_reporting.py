"""What a refresh tells a person: warnings before and after its build, and the line it ends with."""
from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass

from daecore import exit_codes, term
from daecore.retrieval import rebuild_preflight
from daecore.retrieval.build.results import PublicationStatus

VERDICTS = {'complete': 'Index refreshed', 'partial': 'Index refreshed', 'failed': 'Index not refreshed'}


# Before the build.

def warn_before_build(config) -> None:
    """Tell what a person may want to repair or stop before the long work starts."""
    _warn_about_the_device(config)
    _warn_about_growth(config)


def _warn_about_the_device(config) -> None:
    """Warn when a computer with a GPU indexes on its CPU, unless setup timed both and kept the CPU."""
    from daecore.inference import profile
    from daecore.runtime_contracts import provider_label

    device = _gpu_name()
    loaded, used = _providers(config)
    if not device or used in ('WebGpuExecutionProvider', 'CUDAExecutionProvider'):
        return
    if used == 'CPUExecutionProvider' and loaded not in ('', 'CPUExecutionProvider'):
        term.step('warn', 'Indexing on the CPU', detail=f'the embedding model does not run on {provider_label(loaded)}',
                  stream=sys.stdout)
    elif not profile.cpu_kept_by_timing(profile.load_state().record, profile.load_speed_check()):
        term.step('warn', 'Indexing on the CPU', detail=f'{device} is here, but Daecore did not load its GPU support',
                  fix='daecore doctor', stream=sys.stdout)


def _gpu_name() -> str:
    from daecore.inference.accelerator import detect_accelerator_status

    try:
        return (detect_accelerator_status().gpu_hardware_detail or '').split(' (UUID')[0].strip()
    except Exception:  # noqa: BLE001 - it only chooses a warning
        return ''


def _providers(config) -> tuple[str, str]:
    """The provider that is loaded, and the one that the embedding model will run on. Empty when unknown."""
    from daecore.retrieval import embedders
    from daecore.storage.index import model_policy

    loaded: tuple[str, ...] = ()
    used: tuple[str, ...] = ()
    try:
        loaded = tuple(embedders.embedder_providers())
        used = tuple(embedders.embed_providers_for_model(
            getattr(config, 'embedder_model', None) or model_policy.EMBED_MODEL, loaded))
    except Exception:  # noqa: BLE001 - the build sets up its own providers, and tells when it cannot
        pass
    return next(iter(loaded), ''), next(iter(used), '')


def _warn_about_growth(config) -> None:
    """New files and workspaces make an index grow. Only a large jump can mean that it now takes in files that nobody
    meant."""
    stopped = rebuild_preflight.stopped_build(config)
    if stopped is None or stopped.held - stopped.served <= stopped.served // 4:
        return
    # The sources stay listed beneath it, so a person can act on the warning while the work is still young.
    term.step('warn', f"{term.count(stopped.held - stopped.served, 'more passage')} than the index serves now",
              detail='expected after adding files or workspaces; if the largest sources below are unexpected, '
                     'press Ctrl-C now', stream=sys.stdout)
    for path, passages in stopped.largest:
        term.paragraph(f"{path}  {term.count(passages, 'passage')}", indent=4, copy=True, stream=sys.stdout)


# After the build.

@dataclass(frozen=True)
class Refreshed:
    """A refresh whose build ended: the build's own facts, the id of the one workspace it was for, and whether a
    Daecore that runs could be restarted to serve it."""

    result: Mapping
    workspace: str | None = None
    restarted: bool = True

    @property
    def passages(self) -> int:
        return int(self.result.get('chunk_count', 0) or 0)

    @property
    def status(self) -> PublicationStatus:
        return PublicationStatus.from_result(self.result)

    @property
    def exit_code(self) -> int:
        if not self.restarted:
            return exit_codes.FAILED
        if self.status.incomplete or self.status.memory_degraded:
            return exit_codes.DRIFT
        return exit_codes.PARTIAL if self.status.unavailable else exit_codes.OK

    def close(self, flow) -> None:
        """End ``flow`` with what the index holds now. What else a person must know stands in the rows above."""
        if self.status.incomplete and not self.status.serving_incomplete:
            flow.finish('partial', title='New index not in use', detail='Searches still use the previous one')
            return
        whole = self.passages > 0 and self.exit_code == exit_codes.OK
        flow.finish('complete' if whole else 'partial',
                    detail=self._holds() + ('' if self.restarted else '; searches can still use the previous index'))

    def _holds(self) -> str:
        """How much the index holds now, in every workspace or in the one that was refreshed."""
        counts = self.result.get('workspace_chunks')
        if counts is not None and self.workspace is not None:
            name = _workspace_names().get(self.workspace, self.workspace)
            return f"Indexed {term.count(counts.get(self.workspace, 0), 'passage')} in {name}"
        filled = [passages for passages in (counts or {}).values() if passages]
        if filled:
            return f"Indexed {term.count(sum(filled), 'passage')} in {term.count(len(filled), 'workspace')}"
        return f"Indexed {term.count(self.passages, 'passage')}"


def partial_warnings(status: PublicationStatus) -> None:
    """Render the shared partial-publication verdict for every refresh path."""

    if status.incomplete:
        term.step(
            'warn',
            ('The new index is serving, but switching to it did not finish' if status.serving_incomplete
             else 'The new index was not switched in'),
            detail=status.incomplete,
            stream=sys.stderr,
        )
    if status.memory_degraded:
        term.step(
            'warn',
            'Memories left out of the new index',
            detail='it was published without embeddings for memories',
            stream=sys.stderr,
        )
    if status.incomplete or status.memory_degraded:
        term.fix_hint('daecore refresh --all', stream=sys.stderr)
    if status.unavailable:
        names = _workspace_names()
        term.step('warn', 'Some workspaces were not refreshed; they keep the files they last indexed',
                  detail='; '.join(f'{names.get(key, key)}: {_UNREFRESHED.get(value, value)}'
                                   for key, value in status.unavailable.items()),
                  stream=sys.stderr)
        term.fix_hint('daecore status', stream=sys.stderr)


# Why a workspace kept the files it last indexed, by the build's outcome for it.
_UNREFRESHED = {'unavailable': 'its folder could not be reached', 'root unlisted': 'its folder could not be listed'}


def _workspace_names() -> dict[str, str]:
    """Each workspace's name as screens show it, by its id; empty when the registry cannot be read."""
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import display_label

    try:
        registry = load_registry()
    except Exception:  # noqa: BLE001 - a warning never fails over the names it adds
        return {}
    return {entry.workspace_id: display_label(entry, registry) for entry in registry.workspaces}


def recovered(complete: bool, note: str, flow=None) -> int:
    """Tell how the end of a refresh that was interrupted earlier went, and close ``flow`` with it."""
    if not complete:
        term.step('fail', 'The interrupted refresh could not be finished', detail=note, fix='daecore refresh --all',
                  stream=sys.stderr)
        if flow is not None:
            flow.finish('partial', title='Refresh not finished')
        return exit_codes.DRIFT
    # Nothing else tells a person that the earlier refresh never ended.
    if flow is None:
        term.step('ok', 'Finished the refresh that was interrupted', persistent=True, stream=sys.stdout)
    else:
        flow.finish('complete', detail='The refresh that was interrupted is finished')
    return exit_codes.OK


def residency_refusal(exc) -> int:
    """A build beside a running Daecore turned out to need more memory. ``exc`` says so in one sentence fit to show.

    Running it again is a real remedy even at the lowest memory limit: that run
    stops Daecore first, and then measures memory that this one could not.
    """
    term.step('fail', 'This refresh needs Daecore stopped', detail=f'{exc} Running it again stops Daecore while it works.',
              fix='daecore refresh', stream=sys.stderr)
    return exit_codes.FAILED


def announce_build_wait(budget) -> None:
    term.step('info', 'Waiting for the automatic sync',
              detail=f'it stops at its next save point, in {int(budget)}s at most', stream=sys.stderr)


def no_workspace_registered(*, stream) -> None:
    term.step('fail', 'No workspace registered', fix='daecore add <path>', stream=stream)
