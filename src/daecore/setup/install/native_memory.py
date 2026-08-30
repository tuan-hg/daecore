"""Native-memory selection: store detection, bundle adoption, source intake

Sibling module of :mod:`daecore.setup.install`. The facade re-exports every
name defined here, and bodies resolve patchable collaborators back through
``daecore.setup.install`` at call time, so patches applied to the facade
keep reaching the moved implementations.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from daecore import term
from daecore.memory.native_import.providers import (
    NATIVE_MEMORY_PROVIDERS,
    provider_for_kind,
)

if TYPE_CHECKING:
    from daecore.setup.install import (
        InstallOptions,
        InstallReadiness,
        NativeMemoryPlan,
        PlanApplyOutcome,
    )


def _detect_and_report_memory_store(*, quiet: bool = False) -> None:
    """Probe the canonical encrypted store and print the install banner.

    Retired plaintext backend artifacts are a refusal, never a second readable
    layout. Probe failures propagate to the bootstrap safety gate and refuse
    before mutation. ``quiet`` suppresses the banner after an encrypted-bundle
    adoption has already announced the restore.
    """
    from daecore.paths import (
        home,
        retired_plaintext_memory_residues,
        store_presence,
    )
    residues = retired_plaintext_memory_residues(home())
    if residues:
        raise RuntimeError(
            'retired plaintext memory artifacts require manual disposition: '
            + ', '.join(str(path) for path in residues)
        )
    presence, detail = store_presence()
    if presence == 'error':
        raise OSError(
            'current memory-store presence probe failed: '
            f'{detail or "unknown filesystem error"}'
        )
    notice = (
        '[daecore install] existing encrypted memory store detected '
        '— preserving and validating it during install.'
        if presence == 'present'
        else (
            '[daecore install] no existing memory store — an encrypted store '
            'will be created on first write.'
        )
    )
    if not quiet:
        term.step(
            'info',
            'memory store',
            detail=notice,
            stream=sys.stdout,
        )


def _adopt_orphaned_bundle() -> dict | None:
    """Inspect an orphaned memory bundle left by uninstall and announce it.

    Uninstall reduces the home to the encrypted store + sealed key + an
    `orphaned.json` manifest; install probes that manifest BEFORE
    provisioning and announces the restore loudly. The manifest remains in
    place until live daemon + MCP readiness is verified, so a partial or failed
    reinstall remains recoverable and visibly orphaned.

    The store is adopted STRUCTURALLY — the provisioning steps build a fresh
    index/config/runtime around the surviving store and never delete it — so a
    missing or malformed manifest degrades only the announcement, never the
    data. Best-effort: any failure is logged and install proceeds.
    """
    try:
        from daecore.setup.uninstall import (
            read_orphaned_manifest,
        )
        manifest = read_orphaned_manifest()
        if manifest is None:
            return None
        count = manifest.get('record_count')
        saved = manifest.get('created_at')
        saved_txt = f', saved {saved[:10]}' if isinstance(saved, str) and saved else ''
        count_txt = f'{count} records' if isinstance(count, int) else 'prior memory'
        term.step(
            'ok',
            'restored memory store',
            detail=f'{count_txt}{saved_txt}',
            persistent=True,
            stream=sys.stdout,
        )
        return manifest
    except Exception as exc:  # noqa: BLE001 — adoption is best-effort, never blocks install
        term.step(
            'warn',
            'orphaned-bundle adoption skipped',
            detail=str(exc),
            stream=sys.stderr,
        )
        return None


def _finalize_orphaned_bundle(
    manifest: dict | None,
    readiness: InstallReadiness,
) -> PlanApplyOutcome | None:
    """Clear the orphan marker only after a complete live-readiness proof.

    A failed marker removal leaves the recovered store intact and visible, but
    it is still an incomplete install finalization and must not be reported as
    fully ready.
    """
    import daecore.setup.install as _install
    if manifest is None or not readiness.verified:
        return None
    try:
        from daecore.config import load_config
        from daecore.memory.erasure_ledger import (
            daecore_home_for,
            erasure_admission,
        )
        from daecore.memory.store import MemoryStore
        from daecore.setup.uninstall import delete_orphaned_manifest

        config = load_config()
        store = MemoryStore(config)
        try:
            floor = store.backend.erasure_generation_floor()
            snapshot = erasure_admission(
                daecore_home_for(config),
                generation_floor=floor,
                key_config=config,
            )
            if snapshot.generation != floor:
                raise RuntimeError(
                    'the restored store has not applied the current erasure '
                    'generation'
                )
        finally:
            store.close()
        delete_orphaned_manifest()
        term.step(
            'ok',
            'restored memory store finalized',
            detail='live readiness verified',
            persistent=True,
            stream=sys.stdout,
        )
        return _install.PlanApplyOutcome(True, 'orphaned manifest cleared')
    except Exception as exc:  # noqa: BLE001 - data remains safe and visibly orphaned
        detail = f'could not clear orphaned manifest ({exc})'
        term.step(
            'warn',
            'restored memory store remains intact',
            detail=detail,
            stream=sys.stderr,
        )
        return _install.PlanApplyOutcome(False, detail)


def _resolve_native_memory_plan(
    opts: InstallOptions,
    *,
    registry: object | None = None,
) -> NativeMemoryPlan:
    """Discover and select native-memory sources without writing consent/data."""
    import daecore.setup.install as _install
    try:
        from daecore.memory.native_import import (
            consent_state,
            discover_native_memory_sources,
            has_consent,
        )
    except Exception as exc:  # noqa: BLE001
        return _install.NativeMemoryPlan(
            error=f'native import unavailable ({exc})',
        )

    try:
        sources = discover_native_memory_sources(
            project_root=opts.project_root,
            registry=registry,
        )
    except Exception as exc:  # noqa: BLE001
        return _install.NativeMemoryPlan(error=f'discovery failed ({exc})')
    if not sources:
        supported = ', '.join(
            provider.display_name for provider in NATIVE_MEMORY_PROVIDERS
        )
        term.step(
            'skip',
            'external memory',
            detail=f'no importable native memory detected for {supported}',
            stream=sys.stdout,
        )
        return _install.NativeMemoryPlan()

    _print_native_memory_sources(sources)
    state = consent_state()
    selected = [source for source in sources if has_consent(source, state)]
    new_sources = [source for source in sources if source.consent_key not in state]
    newly_selected: list[Any] = []
    if new_sources:
        newly_selected = _confirm_native_memory_sources(opts, new_sources)
        selected.extend(newly_selected)

    if not selected:
        term.step(
            'skip',
            'external memory',
            detail='detected sources were not imported',
            stream=sys.stdout,
        )
    return _install.NativeMemoryPlan(
        discovered=tuple(sources),
        selected=tuple(selected),
        newly_selected=tuple(newly_selected),
    )


def _apply_native_memory_plan(
    plan: NativeMemoryPlan,
    *,
    project_root: Path,
) -> PlanApplyOutcome:
    """Persist consent and import exactly the preselected native sources."""
    import daecore.setup.install as _install
    if plan.error:
        term.step(
            'warn',
            'external-memory intake unavailable',
            detail=f'{plan.error}; continuing',
            stream=sys.stderr,
        )
        return _install.PlanApplyOutcome(False, plan.error)

    from daecore.memory.native_import import (
        consent_state,
        import_native_memory_sources,
    )
    from daecore.sync.consent import grant_install_sources
    from daecore.sync.discovery import persist_native_discovery
    from daecore.workspace.registry import load_registry

    consent_errors: list[str] = []
    selected = list(plan.selected)
    newly_selected_keys = {
        source.consent_key for source in plan.newly_selected
    }
    try:
        registry = load_registry()
        persist_native_discovery(
            plan.discovered,
            complete_scan=False,
            workspace_display={
                entry.workspace_id: entry.display_name
                for entry in (registry.workspaces if registry is not None else ())
            },
            existing_consent=consent_state(),
        )
        if not selected:
            return _install.PlanApplyOutcome(
                True,
                'native sources discovered; none selected',
            )
        grant_install_sources(
            list(plan.newly_selected),
            names={
                entry.workspace_id: entry.display_name
                for entry in (registry.workspaces if registry is not None else ())
            },
        )
    except Exception as exc:  # noqa: BLE001
        consent_errors.append(str(exc))
        selected = [
            source
            for source in selected
            if source.consent_key not in newly_selected_keys
        ]
        term.step(
            'warn',
            'external-memory consent was not persisted',
            detail=str(exc),
            stream=sys.stderr,
        )

    if not selected:
        return _install.PlanApplyOutcome(
            False,
            '; '.join(consent_errors) or 'native-memory consent was not persisted',
        )

    try:
        report = import_native_memory_sources(
            project_root,
            selected,
            touch_unchanged=False,
            # Install discovers the calling project, not every physical route
            # in an already-connected workspace source. Preserve unscanned
            # sibling routes and reconcile only what this plan reviewed.
            complete_source_set=False,
        )
    except Exception as exc:  # noqa: BLE001
        term.step(
            'warn',
            'external-memory import failed',
            detail=f'{exc}; continuing',
            stream=sys.stderr,
        )
        return _install.PlanApplyOutcome(False, f'external-memory import was not persisted: {exc}')
    term.step(
        'ok',
        'external memory import',
        detail=(
            f'{report.records_imported} new, {report.records_updated} updated, '
            f'{report.records_withdrawn} withdrawn, '
            f'{report.records_pending_removal} awaiting confirmation, '
            f'{report.skipped_unchanged} unchanged'
        ),
        stream=sys.stdout,
    )
    if report.errors:
        term.step(
            'warn',
            'external memory import',
            detail=f'{len(report.errors)} file error(s); continuing',
            stream=sys.stderr,
        )
    problems = consent_errors + [str(error) for error in report.errors]
    skipped_oversize = int(getattr(report, 'skipped_oversize', 0) or 0)
    if skipped_oversize:
        problems.append(
            f'{skipped_oversize} native-memory chunk(s) exceeded the size limit'
        )
    if int(getattr(report, 'transient_unavailable_sources', 0) or 0):
        problems.append('one or more native-memory directories could not be fully read')
    return _install.PlanApplyOutcome(
        not problems,
        '; '.join(problems) if problems else 'selected native-memory sources imported',
    )


def _print_native_memory_sources(sources) -> None:
    rows: list[tuple[str, str, str]] = []
    for source in sources:
        label = provider_for_kind(source.kind).display_name
        counts = ', '.join(
            f'{name}={count}' for name, count in sorted(source.prefix_counts.items())
        )
        detail = f'{len(source.files)} file(s) at {source.path}'
        if counts:
            detail += f'; {counts}'
        rows.append(('info', label, detail))
    term.step('info', 'external memory detected', stream=sys.stdout)
    term.report(rows, stream=sys.stdout)


def _confirm_native_memory_sources(
    opts: InstallOptions,
    sources,
) -> list:
    if opts.confirm_detected:
        return list(sources)
    if opts.yes:
        term.step(
            'warn',
            'external memory',
            detail=(
                '--yes does not select among detected sources; pass '
                '--confirm-detected to import every newly detected source'
            ),
            stream=sys.stdout,
        )
        return []
    if not sys.stdin.isatty():
        term.step(
            'warn',
            'external memory',
            detail=(
                'non-interactive terminal; pass --confirm-detected to import '
                'newly detected native memories'
            ),
            stream=sys.stdout,
        )
        return []
    return _prompt_native_memory_sources(sources)


def _prompt_native_memory_sources(sources) -> list:
    try:
        import questionary

        from daecore.term._questionary import (
            CHECKLIST_INSTRUCTION,
            checklist_style,
            checklist_title,
        )

        labels = [
            (provider_for_kind(source.kind).display_name,
             f'{len(source.files)} file' + ('s' if len(source.files) != 1 else ''),
             str(source.path),
             source)
            for source in sources
        ]
        name_width = max(len(name) for name, _meta, _detail, _source in labels)
        meta_width = max(len(meta) for _name, meta, _detail, _source in labels)
        choices = [
            questionary.Choice(
                title=checklist_title(
                    name,
                    meta,
                    detail,
                    name_width=name_width,
                    meta_width=meta_width,
                ),
                value=source,
                checked=True,
            )
            for name, meta, detail, source in labels
        ]
        with term.suspend_live_output(stream=sys.stderr):
            answer = questionary.checkbox(
                'Select native memory sources:',
                choices=choices,
                instruction=CHECKLIST_INSTRUCTION,
                style=checklist_style(),
            ).ask()
        if answer is None:
            raise KeyboardInterrupt
        return list(answer)
    except Exception:  # noqa: BLE001
        selected = []
        for source in sources:
            label = f'{source.kind}: {len(source.files)} file(s) at {source.path}'
            try:
                approved = term.confirm(
                    f'Import {label}?',
                    stream=sys.stderr,
                )
            except (EOFError, RuntimeError):
                return selected
            except KeyboardInterrupt:
                raise
            if approved:
                selected.append(source)
        return selected
