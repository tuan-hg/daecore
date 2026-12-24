"""Shared model preparation: download, verify, and functionally probe.

One operation prepares the selected model roles, and every surface
that needs prepared models — setup and update — calls these functions rather
than owning a private staging path. Doctor diagnoses and names
``daecore update --models``; it never prepares models. The daemon's first-use
loaders use the staging layer directly and add the exact bundle they select to
the runtime lease.

Preparation is an on-disk concern: bytes are delivered through the shared
managed-artifact layer, verified against exact registered manifests, and
probed with one minimal inference per role. Nothing here loads a model into
the daemon or claims the daemon is warm — in-memory residency belongs to the
daemon's own background loading.
"""
from __future__ import annotations

import contextlib
import math
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from daecore import disk_capacity, exception_text
from daecore.inference.model.cache import CacheCollectionReport
from daecore.relay_support.diagnostics import stderr_note

PREPARE_READY = "ready"
PREPARE_DEGRADED = "degraded"
PREPARE_FAILED = "failed"
MODEL_PREPARATION_HEADROOM_BYTES = 1024 * 1024

_STATE_SEVERITY = {PREPARE_READY: 0, PREPARE_DEGRADED: 1, PREPARE_FAILED: 2}


@dataclass(frozen=True, slots=True)
class MemoryWait:
    """How long one model's check waits for memory or model work to free up.

    A refusal for memory is temporary: the budget counts other programs'
    highest use of the last minute, so a refused check often passes once that
    minute is over. ``seconds`` bounds the wait for one model, counted from
    its first refusal, and defaults to three of those minutes. ``None`` lets a
    required model wait for memory until its check passes or the person stops
    the command, which only a run with someone at the terminal asks for; a
    refusal that is not about memory keeps the default bound. The check is tried again every ``interval`` seconds.
    """

    seconds: float | None = 180.0
    interval: float = 5.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep


@dataclass(frozen=True, slots=True)
class RolePrepareOutcome:
    """What actually happened to one role: ready, degraded, or failed."""

    role: str
    state: str
    detail: str
    # A refused folder and the change that clears it, shown on their own lines;
    # the screen adds the command to run again.
    path: str | None = None
    remedy: str | None = None


@dataclass(frozen=True, slots=True)
class PrepareResult:
    """Honest aggregate of one preparation run.

    ``state`` is the worst per-role outcome: a run in which any requested
    component failed is ``failed``, one serving a documented degraded posture
    (reranker without a supported accelerator) is ``degraded``, and only a run
    with every role verified and probed is ``ready``.
    """

    roles: tuple[RolePrepareOutcome, ...]
    cache: CacheCollectionReport | None = None

    @property
    def state(self) -> str:
        return max(
            (outcome.state for outcome in self.roles),
            key=lambda state: _STATE_SEVERITY[state],
            default=PREPARE_READY,
        )

    @property
    def servable(self) -> bool:
        """Each requested role prepared once, every one ready but the
        reranker, which may serve its documented degraded posture."""
        expected = {'embedder', 'reranker'}
        return (len(self.roles) == len(expected)
                and {outcome.role for outcome in self.roles} == expected
                and all(outcome.state == PREPARE_READY
                        or (outcome.role == 'reranker' and outcome.state == PREPARE_DEGRADED)
                        for outcome in self.roles))


def _all_finite(values) -> bool:
    return all(math.isfinite(float(value)) for value in values)


def _probe_embedder(instance, *, expected_dim: int) -> None:
    """Execute one real embedding and reject incomplete or non-finite output."""
    vectors = [list(vector) for vector in instance.embed(['Daecore model readiness probe.'])]
    if len(vectors) != 1:
        raise RuntimeError('embedder functional probe returned the wrong vector count')
    if not vectors[0] or not _all_finite(vectors[0]):
        raise RuntimeError('embedder functional probe returned an invalid vector')
    if len(vectors[0]) != expected_dim:
        raise RuntimeError(f'embedder functional probe returned dimension {len(vectors[0])}, expected {expected_dim}')


def _probe_reranker(instance) -> None:
    """Execute one complete rerank and require one finite score per passage."""
    size = int(getattr(instance, 'batch_size', 16))
    warmup_inputs = getattr(instance, 'warmup_inputs', None)
    if callable(warmup_inputs):
        query, passages = warmup_inputs(batch_size=size)
    else:
        query = 'probe retrieval query'
        passages = ['Probe context passage for local retrieval inference.'] * size
    scores = list(instance.rerank(query, passages, batch_size=size))
    if len(scores) != len(passages) or not _all_finite(scores):
        raise RuntimeError('reranker functional probe returned invalid scores')


def prepare_embedder(model_id: str) -> None:
    """Deliver the release embedder's bytes and prove they load and serve.

    Probes the active profile's corpus-embedding placement — the realization
    bulk indexing actually runs — and, when that placement is accelerated,
    additionally the CPU realization the query path serves, so both sides of
    the release embedding-compatibility contract have executed on this
    machine before the installation reports ready.
    """
    from daecore.inference.model.registry import (
        filter_embed_providers,
        get_embed_spec,
        register_embed_model,
    )
    from daecore.inference.providers import (
        embedder_providers,
        resident_intra_op_threads,
    )
    from daecore.inference.roles.embedding import create_embedder

    def construct_and_probe_embedder(providers, specific_path, *, expected_dim):
        return _probe_embedder(
            create_embedder(
                model_id,
                providers=providers,
                threads=resident_intra_op_threads(),
                specific_model_path=specific_path,
            ),
            expected_dim=expected_dim,
        )

    specific_path = register_embed_model(model_id)
    spec = get_embed_spec(model_id)
    if spec is None:  # defense in depth; register_embed_model already refuses
        raise ValueError(f'unregistered Daecore embedder: {model_id!r}')
    corpus_providers = filter_embed_providers(model_id, embedder_providers())
    construct_and_probe_embedder(
        corpus_providers,
        specific_path,
        expected_dim=spec.dim,
    )
    from daecore.inference.accelerator import accelerator_label
    from daecore.inference.placement import placement_failure, profiled_provider

    accelerated = profiled_provider(corpus_providers)
    if accelerated is not None:
        reason = placement_failure(
            Path(specific_path) / spec.onnx_file, corpus_providers,
        )
        if reason is not None:
            raise RuntimeError(
                f'embedder {accelerator_label(accelerated)} placement probe: '
                f'{reason}'
            )
    if corpus_providers != ['CPUExecutionProvider']:
        construct_and_probe_embedder(
            ['CPUExecutionProvider'],
            specific_path,
            expected_dim=spec.dim,
        )


def prepare_reranker(model_id: str):
    """Deliver the configured reranker's realization and execute one probe.

    Stages the release-fixed realization selected for this host's providers,
    constructs the exact serving session, and runs a real full-envelope rerank
    whose scores must be complete and finite. Returns the probed session's
    identities, which bind its relevance mapping. Raises
    :class:`~daecore.inference.roles.lora_reranker.RerankerProviderUnavailable` when
    no supported provider exists — the caller treats that as the documented
    fusion-only degradation, not a failure."""
    from daecore.inference.providers import rerank_providers
    from daecore.inference.roles.lora_reranker import make_reranker
    # Probe the session shape the searcher actually serves from. Omitting
    # providers builds a CPU session, not the release provider realization.
    instance = make_reranker(
        model_id=model_id,
        providers=rerank_providers(),
    )
    _probe_reranker(instance)
    identity = SimpleNamespace(**{name: getattr(instance, name, None) for name in (
        'realization', 'model_manifest_sha256', 'serving_realization_sha256', 'ranking_contract_sha256')})
    from daecore.inference.accelerator import accelerator_label
    from daecore.inference.placement import placement_failure

    # Prove the chain the realization declares: its accelerated provider,
    # plus CPU only when it allows the shape/control borrowing ONNX Runtime
    # needs. The proof runs on the exact served graph with the serving
    # session already released: a CUDA session lives in this process, and
    # two of them would hold the graph on the device twice.
    required = getattr(instance, 'required_provider', None)
    if required is None:
        return identity
    chain = [required]
    if getattr(instance, 'include_cpu_control_provider', False):
        chain.append('CPUExecutionProvider')
    weights_path = Path(str(instance.weights_path))
    del instance
    reason = placement_failure(weights_path, chain)
    if reason is not None:
        raise RuntimeError(
            f'reranker {accelerator_label(required)} placement probe: {reason}'
        )
    return identity


@dataclass(frozen=True, slots=True)
class PlannedTransfer:
    """One role's owed delivery: which artifacts and how many bytes."""

    role: str
    identity: str
    artifacts: tuple[str, ...]
    download_bytes: int | None
    installed_bytes: int | None


@dataclass(frozen=True, slots=True)
class PreparePlan:
    """What a preparation run would transfer, disclosed before any transfer.

    Derived from the same status authority (`inference.model_status`) whose
    role and bundle resolution :func:`prepare_models` executes against, so
    the disclosed bundles and sizes cannot diverge from the work. Healthy
    verified bytes never appear here — only missing or corrupt artifacts are
    owed. Sizes sum over what is KNOWN and flag the rest: one role with an
    unknown remote size must not erase the gigabytes that are known, and the
    known lower bound still proves a shortfall on its own. Unknown remainders
    are reported as unknown, never invented.
    """

    transfers: tuple[PlannedTransfer, ...]
    free_disk_bytes: int | None

    @property
    def has_unknown_sizes(self) -> bool:
        return any(
            item.download_bytes is None or item.installed_bytes is None
            for item in self.transfers
        )

    @property
    def known_download_bytes(self) -> int:
        """Lower bound: the download bytes of every size-known transfer."""
        return sum(item.download_bytes or 0 for item in self.transfers)

    @property
    def known_required_disk_bytes(self) -> int:
        """Staging and publication coexist; keep headroom for ownership metadata."""
        return MODEL_PREPARATION_HEADROOM_BYTES + sum(
            (item.download_bytes or 0) + (item.installed_bytes or 0)
            for item in self.transfers
        )

    @property
    def known_installed_bytes(self) -> int:
        """Expected payload of the owed files, not a net change in allocation."""
        return sum(item.installed_bytes or 0 for item in self.transfers)

    @property
    def disk_sufficient(self) -> bool | None:
        """False only on a provable shortfall — the KNOWN bytes alone exceed
        free space, whatever the unknown remainder adds; ``True`` only when
        every size is known and fits; ``None`` otherwise."""
        return disk_capacity.capacity_sufficient(
            self.known_required_disk_bytes, self.free_disk_bytes,
            complete=not self.has_unknown_sizes,
        )


def preparation_plan(config) -> PreparePlan:
    """Resolve the owed transfers for `config` from exact on-disk evidence.

    Reads through :func:`daecore.inference.model_status.model_role_statuses`
    — the same registered-bundle resolution preparation stages — and probes
    free space at the models home. Read-only: nothing is downloaded, staged,
    or written. The plan trusts the persisted verification stamp exactly the
    way the serving gate does, so disclosing "nothing owed" on a healthy
    install never re-streams every bundle; the staging engine re-proves
    under its lock before fetching anything.
    """
    from daecore.inference.model_status import model_role_statuses
    from daecore.paths import models_home

    transfers: list[PlannedTransfer] = []
    for record in model_role_statuses(config, trust_persisted_stamp=True):
        if record.state == 'verified':
            continue
        owed = (*record.missing, *record.corrupt)
        transfers.append(PlannedTransfer(
            role=record.role,
            identity=(
                f'{record.model_id} [{record.realization}]'
                if record.realization else record.model_id
            ),
            artifacts=owed,
            download_bytes=record.missing_download_bytes,
            installed_bytes=record.missing_installed_bytes,
        ))
    # A fresh install has no models directory yet; the volume that matters is
    # the one the nearest existing ancestor lives on.
    probe = models_home()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        free_disk = int(disk_capacity.free_bytes(probe))
    except OSError:
        free_disk = None
    return PreparePlan(transfers=tuple(transfers), free_disk_bytes=free_disk)


# Files that describe a model without being loaded as its weights.
_NOT_WEIGHTS = ('.json', '.txt', '.md', '.lock')


@dataclass(frozen=True, slots=True)
class MemoryNeed:
    """What the models a profile runs on the processor need in memory, beside
    what this device has. ``needed_bytes`` is each such model's weights plus
    the largest single row of work among them, from the release's registered
    sizes; nothing here is a fixed figure. A device reading that could not be
    taken is ``None``, and then neither answer below is claimed."""

    needed_bytes: int
    installed_bytes: int | None
    free_bytes: int | None

    @property
    def device_too_small(self) -> bool:
        """The installed memory is below the models' own need, so no amount of waiting can help."""
        return self.installed_bytes is not None and self.installed_bytes < self.needed_bytes

    @property
    def low_now(self) -> bool:
        return self.free_bytes is not None and self.free_bytes < self.needed_bytes


def _processor_models(config, profile) -> Iterator[tuple[tuple, list]]:
    """The files of each model ``profile`` runs on the processor, and how its work there is shaped."""
    from daecore.inference.hardware import CPU_PROVIDER
    from daecore.inference.model.registry import get_embed_spec
    from daecore.inference.profile import ModelRole
    from daecore.inference.roles.reranker_bundle import RERANK_BUNDLE_SPECS

    def on_processor(*roles) -> bool:
        return any(profile.placement(role).provider == CPU_PROVIDER for role in roles)

    embed = get_embed_spec(str(config.embedder_model))
    if embed is not None and on_processor(ModelRole.CORPUS_EMBEDDING, ModelRole.QUERY_EMBEDDING):
        yield embed.artifacts, [geometry for provider, geometry in embed.batch_geometry if provider == CPU_PROVIDER]
    rerank = RERANK_BUNDLE_SPECS.get(str(config.reranker_model))
    if rerank is not None and on_processor(ModelRole.RERANKING):
        yield rerank.artifacts, [item.geometry for item in rerank.realizations if item.required_provider == CPU_PROVIDER]


def processor_memory_need(config, profile) -> MemoryNeed | None:
    """The memory ``profile`` needs for the models it runs on the processor,
    read before anything is downloaded; ``None`` when it runs none there, as
    a profile that keeps both models on a GPU does. Read-only."""
    from daecore.inference.hardware import CPU_PROVIDER
    from daecore.inference.memory_budget import MEMORY_BUDGET

    weights, rows = 0, [0]
    for artifacts, geometries in _processor_models(config, profile):
        weights += sum(item.local_bytes for item in artifacts if not item.local_path.endswith(_NOT_WEIGHTS))
        rows += [geometry.batch_bytes(geometry.floor_rows, geometry.max_tokens) for geometry in geometries]
    if not weights:
        return None
    # The budget's own reading, so the screens and the model check see one device.
    reading = MEMORY_BUDGET.reading(CPU_PROVIDER)
    if reading is None:
        return MemoryNeed(weights + max(rows), installed_bytes=None, free_bytes=None)
    used = reading.device_used_bytes
    return MemoryNeed(weights + max(rows), installed_bytes=reading.total_bytes,
                      free_bytes=None if used is None else reading.total_bytes - used)


@contextlib.contextmanager
def _null_observe(role: str, detail: str):
    yield lambda outcome: None


def retry_with_every_file(exc: BaseException) -> bool:
    """Whether a model that could not run in this runtime is worth one more try.

    This release leaves out the package files its models never loaded on the GPUs it was tested on
    (`unused_package_files`). Another device may want one, so the first real failure puts them back.
    Memory, a busy queue, a lock or a file problem says nothing about them. The model workers start
    again, because a process does not look twice for a library it could not load.
    """
    from daecore.inference.accelerator import restore_every_file
    from daecore.inference.failures import accelerator_failure
    from daecore.inference.sessions.model_worker import restart_model_workers

    fault = accelerator_failure(exc)
    # A crashed worker's error can wrap a broken pipe, so the typed failure decides first.
    if (fault.temporary if fault is not None else isinstance(exc, OSError)) or not restore_every_file(Path(sys.prefix)):
        return False
    restart_model_workers()
    return True


def _no_device_for_reranker(exc: Exception) -> bool:
    """Whether the reranker has nothing to run on here. Only an accelerator can be missing: a CPU reranker that
    cannot be built has failed, whatever error the session construction raised."""
    from daecore.inference.providers import rerank_providers
    from daecore.inference.roles.lora_reranker import RerankerProviderUnavailable

    try:
        return isinstance(exc, RerankerProviderUnavailable) and rerank_providers()[:1] != ['CPUExecutionProvider']
    except Exception:  # noqa: BLE001 - the model's own failure is the one to report
        return False


def _failed_outcome(role: str, model: str, exc: Exception) -> RolePrepareOutcome:
    """What a model's last error means for the run, and what clears it when something can."""
    from daecore.inference.failures import memory_refusal
    from daecore.inference.model.hub_transfer import HubUnreachable
    from daecore.private_files import ControlCustodyError, custody_refusal

    if role == 'reranker' and _no_device_for_reranker(exc):
        return RolePrepareOutcome(role, PREPARE_DEGRADED, f'{exc}; search ranks results without it')
    if isinstance(exc, HubUnreachable):
        return RolePrepareOutcome(role, PREPARE_FAILED, str(exc), remedy=exc.remedy or None)
    if isinstance(exc, ControlCustodyError):
        problem, remedy = custody_refusal(exc)
        return RolePrepareOutcome(role, PREPARE_FAILED, problem, exc.path, remedy)
    problem, remedy = memory_refusal(exc) or (f'{model}: {exc}', None)
    return RolePrepareOutcome(role, PREPARE_FAILED, problem, remedy=remedy)


class _Tries:
    """The tries one model's work gets: again while a refusal is temporary, and once more with every package file back."""

    def __init__(self, wait: MemoryWait, announce, runs_with_every_file: Callable[[Exception], bool]) -> None:
        self._wait, self._announce, self._runs_with_every_file = wait, announce, runs_with_every_file
        # Measured from the first refusal: the download before it can take minutes and must not use the wait up.
        self._refused_at: float | None = None
        self._restored = False

    def next_in(self, exc: Exception) -> float | None:
        """Seconds until the try after ``exc``, or ``None`` when that was the last."""
        if self._worth_waiting(exc):
            if self._announce is not None:
                self._announce(exc)
            return self._wait.interval
        if self._restored or not self._runs_with_every_file(exc):
            return None
        self._restored = True
        return 0.0

    def _worth_waiting(self, exc: Exception) -> bool:
        from daecore.inference.failures import AcceleratorError

        if not isinstance(exc, AcceleratorError) or not exc.temporary:
            return False
        if self._refused_at is None:
            self._refused_at = self._wait.clock()
        limit = self._wait.seconds
        if limit is None and not exc.capacity_refused:
            limit = MemoryWait().seconds  # Only memory a person can free is worth a wait without a limit.
        return limit is None or self._wait.clock() - self._refused_at < limit


class _Preparation:
    """One run over both models, and what became of each."""

    def __init__(self, config, observe, wait: MemoryWait) -> None:
        self.embedder, self.reranker = str(config.embedder_model), str(config.reranker_model)
        self._observe, self._wait = observe, wait
        self.outcomes: list[RolePrepareOutcome] = []

    def prepare(self, role: str, model: str, work: Callable[[], object]) -> RolePrepareOutcome:
        with self._observe(role, model) as report:
            tries = _Tries(self._wait, getattr(report, 'waiting', None), partial(self._runs_with_every_file, role))
            outcome = self._settle(role, model, work, tries)
            report(outcome)
        self.outcomes.append(outcome)
        return outcome

    def _settle(self, role: str, model: str, work, tries: _Tries) -> RolePrepareOutcome:
        while True:
            try:
                work()
                return RolePrepareOutcome(role, PREPARE_READY, model)
            except Exception as exc:  # noqa: BLE001 - the outcome record carries the evidence
                pause = tries.next_in(exc)
                if pause is None:
                    return _failed_outcome(role, model, exc)
            # Outside the handler: the refused attempt's error, and what it still references, is released before the wait.
            if pause:
                self._wait.sleep(pause)

    def _runs_with_every_file(self, role: str, exc: Exception) -> bool:
        """Only a model whose own files arrived whole can be missing a package file."""
        from daecore.inference.model.bundle_state import bundle_ready

        try:
            bundle = _role_bundles(self.embedder, self.reranker)[('embedder', 'reranker').index(role)]
            return bundle is not None and bundle_ready(bundle) and retry_with_every_file(exc)
        except Exception as failed:  # noqa: BLE001 - the model's own failure is the one to report
            stderr_note(f'daecore: the {role} check could not be tried again: {failed}')
            return False

    def finish(self, collect: Callable[[], CacheCollectionReport]) -> PrepareResult:
        """Record which files this runtime uses, then collect those no runtime does."""
        try:
            self._record_ownership()
        except Exception as exc:  # noqa: BLE001 - ownership must affect the verdict
            self.outcomes.append(RolePrepareOutcome(
                'model ownership', PREPARE_DEGRADED,
                f'model ownership was not recorded ({exc}); cache collection skipped',
            ))
            return self.result(CacheCollectionReport(
                blockers=('model ownership was not recorded; collection skipped',),
            ))
        try:
            cache = collect()
        except Exception as exc:  # noqa: BLE001 - collection remains advisory
            cache = CacheCollectionReport(errors=(exception_text.reason(exc),))
        return self.result(cache)

    def _record_ownership(self) -> None:
        # One complete runtime snapshot before anything is collected. Successful live loaders also add their selected
        # bundle, so a later provider change cannot leave daemon ownership frozen at this snapshot.
        from daecore.inference.model.bundle_state import bundle_ready
        from daecore.inference.model.cache import record_runtime_lease

        ready = {outcome.role for outcome in self.outcomes if outcome.state == PREPARE_READY}
        embedder, reranker = _role_bundles(self.embedder, self.reranker)
        bundles = [embedder] if embedder is not None and 'embedder' in ready else []
        # Keep the release bundle leased while any resident role may use it.
        if reranker is not None and bundle_ready(reranker):
            bundles.append(reranker)
        degraded = any(outcome.state == PREPARE_DEGRADED for outcome in self.outcomes)
        record_runtime_lease(bundles, preserve_existing=degraded)

    def result(self, cache: CacheCollectionReport | None = None) -> PrepareResult:
        return PrepareResult(tuple(self.outcomes), cache=cache)


def prepare_models(config, *, observe=None, collect, require_mapping,
                   memory_wait: MemoryWait | None = None) -> PrepareResult:
    """Prepare every configured role; report what actually happened.

    THE preparation orchestration: setup and update both run their roles
    through this function, so the same fault yields
    the same on-disk state everywhere. The release-model
    refusal raises ``ValueError`` before any network use — callers surface it
    as a failure with the offending id. Per-role outcomes never collapse into
    a blanket success: a failed embedder fails the run and stops it (nothing
    downstream can serve without one); a hard reranker failure fails the run;
    a provider-gated reranker degrades it.

    ``observe`` customizes progress presentation only: ``observe(role,
    detail)`` must return a context manager entered around that role's work,
    whose value is called with the final :class:`RolePrepareOutcome` before
    exit. No exception escapes into the observer: outcomes are decided here,
    once. When that value has a ``waiting`` method it
    also receives the refusal behind each wait below.

    A check refused for memory, or because other model work holds the queue,
    is temporary by the error's own account, so the role waits and tries
    again for as long as ``memory_wait`` allows before the refusal counts as
    its failure. A refusal for memory then reads as what the check needs
    against what is free, with the change that clears it.

    A model whose files are in place but that cannot run is tried once more
    with the package files this release leaves out put back, in case this
    device needs one (:func:`retry_with_every_file`).

    ``collect`` runs cache collection once this runtime's ownership is
    recorded. Collection must know the runtimes that runtime custody selects,
    which loading code never imports, so every caller supplies it already
    bound. ``require_mapping`` receives the probed reranker's identities and
    raises when no packaged relevance mapping reads its scores; retrieval owns
    that catalog, so it arrives bound the same way."""
    from daecore.storage.index import model_policy

    run = _Preparation(config, observe or _null_observe, memory_wait or MemoryWait())
    model_policy.check_model_allowed(run.embedder, model_policy.ALLOWED_EMBEDDER_MODELS, 'embedder')
    model_policy.check_model_allowed(run.reranker, model_policy.ALLOWED_RERANKER_MODELS, 'reranker')
    roles = (('embedder', run.embedder, lambda: prepare_embedder(run.embedder)),
             ('reranker', run.reranker, lambda: require_mapping(prepare_reranker(run.reranker))))
    for role, model, work in roles:
        if run.prepare(role, model, work).state == PREPARE_FAILED:
            return run.result()
    return run.finish(collect)


def _role_bundles(embedder: str, reranker: str) -> tuple:
    """The managed bundles serving these models: the embedder's, and the
    reranker's when the release registers one."""
    from daecore.inference.model.registry import embed_bundle
    from daecore.inference.roles.reranker_bundle import RERANK_BUNDLE_SPECS

    spec = RERANK_BUNDLE_SPECS.get(reranker)
    return embed_bundle(embedder), spec.managed_bundle() if spec is not None else None


def lease_prepared_models(config) -> bool:
    """Bind this runtime to the configured models' bundles without preparing
    or testing them again.

    False, with nothing recorded, when a model has no managed bundle or a
    bundle no longer verifies; the caller then prepares the models in full,
    which reports any problem itself.
    """
    from daecore.inference.model.cache import record_runtime_lease

    bundles = _role_bundles(str(config.embedder_model), str(config.reranker_model))
    if any(bundle is None for bundle in bundles):
        return False
    try:
        record_runtime_lease(bundles)
    except Exception:  # noqa: BLE001 - full preparation repeats and reports the lease
        return False
    return True


__all__ = [
    "PREPARE_DEGRADED",
    "PREPARE_FAILED",
    "PREPARE_READY",
    "MemoryNeed",
    "MemoryWait",
    "PlannedTransfer",
    "PreparePlan",
    "PrepareResult",
    "RolePrepareOutcome",
    "lease_prepared_models",
    "preparation_plan",
    "prepare_embedder",
    "prepare_models",
    "prepare_reranker",
    "processor_memory_need",
    "retry_with_every_file",
]
