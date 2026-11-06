"""Native-memory selection: store detection, bundle adoption, source intake."""
from __future__ import annotations

import sys
from typing import Any

from daecore import term
from daecore.memory.native_providers import (
    NATIVE_MEMORY_PROVIDERS,
    provider_for_kind,
)
from daecore.setup.bootstrap.types import (
    InstallOptions,
    InstallReadiness,
    NativeMemoryPlan,
    PlanApplyOutcome,
)


def _detect_and_report_memory_store(*, quiet: bool = False) -> str:
    """Probe the canonical encrypted store and print the install banner.

    Probe failures propagate to the bootstrap safety gate and refuse
    before mutation. ``quiet`` suppresses the banner after an encrypted-bundle
    adoption has already announced the restore.
    """
    from daecore.paths import store_presence

    presence, detail = store_presence()
    if presence == 'error':
        raise OSError(
            'current memory-store presence probe failed: '
            f'{detail or "unknown filesystem error"}'
        )
    notice = (
        'Existing encrypted memory store detected. Its contents will be preserved and verified.'
        if presence == 'present'
        else (
            'No existing memory store. An encrypted store '
            'will be created on first write.'
        )
    )
    if not quiet:
        term.step(
            'info',
            'Memory store',
            detail=notice,
            stream=sys.stdout,
        )
    return notice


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
        from daecore.time_utils import calendar, parse_time
        manifest = read_orphaned_manifest()
        if manifest is None:
            return None
        count = manifest.get('record_count')
        saved = parse_time(manifest.get('created_at'))
        saved_txt = f', saved {calendar().wall(saved).date().isoformat()}' if saved is not None else ''
        count_txt = term.count(count, 'record') if isinstance(count, int) else 'prior memory'
        term.step(
            'info',
            'Retained memory store found',
            detail=f'{count_txt}{saved_txt}; recovery will be verified during installation',
            persistent=True,
            stream=sys.stdout,
        )
        return manifest
    except Exception as exc:  # noqa: BLE001 — adoption is best-effort, never blocks install
        term.step(
            'warn',
            'Orphaned-bundle adoption skipped',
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
    if manifest is None or not readiness.verified:
        return None
    try:
        from daecore.config import load_config
        from daecore.memory.canonical.erasure_ledger import (
            daecore_home_for,
            erasure_admission,
        )
        from daecore.memory.store import MemoryStore
        from daecore.setup.uninstall import delete_orphaned_manifest, read_orphaned_manifest

        if read_orphaned_manifest() != manifest:
            raise RuntimeError('the orphaned manifest changed during installation')

        config = load_config()
        store = MemoryStore(config)
        try:
            floor = store.database.erasure_generation_floor()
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
        if not delete_orphaned_manifest():
            raise OSError('the orphaned manifest could not be removed')
        term.step(
            'ok',
            'Restored memory store finalized',
            detail='live readiness verified',
            persistent=True,
            stream=sys.stdout,
        )
        return PlanApplyOutcome(True, 'orphaned manifest cleared')
    except Exception as exc:  # noqa: BLE001 - data remains safe and visibly orphaned
        detail = f'could not clear orphaned manifest ({exc})'
        term.step(
            'warn',
            'Restored memory store remains intact',
            detail=detail,
            stream=sys.stderr,
        )
        return PlanApplyOutcome(False, detail)


def _resolve_native_memory_plan(
    opts: InstallOptions,
    *,
    registry: object | None = None,
    select_sources=None,
) -> NativeMemoryPlan:
    """Discover and select native-memory sources without writing consent/data."""
    try:
        from daecore.memory.consent import consent_state
        from daecore.memory.native_import import (
            discover_native_memory_sources,
            select_consented_native_memory_sources,
        )
    except ImportError as exc:
        return NativeMemoryPlan(
            error=f'native import unavailable ({exc})',
        )

    try:
        sources = discover_native_memory_sources(
            include_empty=True,
            registry=registry,
        )
        state = consent_state()
        selected = select_consented_native_memory_sources(sources, state=state, include_all_consent=True)
    except Exception as exc:  # noqa: BLE001 - discovery failure is reported in the plan
        return NativeMemoryPlan(error=f'discovery failed ({exc})')
    if not sources and not selected:
        supported = ', '.join(
            provider.display_name for provider in NATIVE_MEMORY_PROVIDERS
        )
        term.step(
            'skip',
            'External memory',
            detail=f'no importable native memory detected for {supported}',
            stream=sys.stdout,
        )
        return NativeMemoryPlan()

    _print_native_memory_sources(sources)
    for source in selected:
        if not source.readable:
            term.step('warn', 'Connected memory source unavailable', detail=str(source.path), stream=sys.stdout)
    new_sources = [source for source in sources if source.consent_key not in state]
    newly_selected: list[Any] = []
    declined: list[Any] = []
    if new_sources:
        if select_sources is not None and not opts.yes and not opts.confirm_detected:
            newly_selected = select_sources(new_sources)
            refused = _left_out(new_sources, newly_selected)
        else:
            newly_selected, refused = _confirm_native_memory_sources(opts, new_sources)
        selected.extend(newly_selected)
        declined = [source for source in refused if source.workspace_id]

    if not selected:
        term.step(
            'skip',
            'External memory',
            detail='detected sources were not imported',
            stream=sys.stdout,
        )
    return NativeMemoryPlan(
        discovered=tuple(sources),
        selected=tuple(selected),
        newly_selected=tuple(newly_selected),
        declined=tuple(declined),
    )


def _apply_native_memory_plan(
    plan: NativeMemoryPlan,
    *,
    config,
) -> PlanApplyOutcome:
    """Persist consent and import exactly the preselected native sources."""
    if plan.error:
        term.step(
            'warn',
            'External-memory intake unavailable',
            detail=f'{plan.error}; continuing',
            stream=sys.stderr,
        )
        return PlanApplyOutcome(False, plan.error)

    from daecore.memory.native_import import (
        import_native_memory_sources,
    )
    from daecore.sync.consent import decline_install_sources, grant_install_sources
    from daecore.sync.discovery import persist_native_discovery
    from daecore.workspace.registry import load_registry

    consent_errors: list[str] = []
    selected = list(plan.selected)
    newly_selected_keys = {
        source.consent_key for source in plan.newly_selected
    }
    try:
        registry = load_registry()
        names = {
            entry.workspace_id: entry.display_name
            for entry in (registry.workspaces if registry is not None else ())
        }
        persist_native_discovery(
            plan.discovered,
            complete_scan=True,
            touch_unchanged=False,
            workspace_display=names,
        )
        decline_install_sources(list(plan.declined), names=names)
        if not selected:
            return PlanApplyOutcome(
                True,
                'native sources discovered; none selected',
            )
        grant_install_sources(list(plan.newly_selected), names=names)
    except Exception as exc:  # noqa: BLE001 - a consent failure is reported and its sources dropped
        consent_errors.append(str(exc))
        selected = [
            source
            for source in selected
            if source.consent_key not in newly_selected_keys
        ]
        term.step(
            'warn',
            'External-memory consent was not persisted',
            detail=str(exc),
            stream=sys.stderr,
        )

    if not selected:
        return PlanApplyOutcome(
            False,
            '; '.join(consent_errors) or 'native-memory consent was not persisted',
        )

    try:
        report = import_native_memory_sources(
            config,
            selected,
            touch_unchanged=False,
            # The reviewed plan contains the full account-wide source census.
            complete_source_set=True,
        )
    except Exception as exc:  # noqa: BLE001 - an import failure is reported; install continues
        term.step(
            'warn',
            'External-memory import failed',
            detail=f'{exc}; continuing',
            stream=sys.stderr,
        )
        return PlanApplyOutcome(False, f'external-memory import was not persisted: {exc}')
    term.step(
        'ok',
        'External memory import',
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
            'External memory import',
            detail=f'{term.count(len(report.errors), "file error")}; continuing',
            stream=sys.stderr,
        )
    for item in getattr(report, 'skipped', ()) or ():
        term.step('warn', 'External memory import', detail=f'skipped {item}', stream=sys.stderr)
    problems = consent_errors + [str(error) for error in report.errors]
    if int(getattr(report, 'transient_unavailable_sources', 0) or 0):
        problems.append('one or more native-memory directories could not be fully read')
    return PlanApplyOutcome(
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
        detail = f'{term.count(len(source.files), "file")} at {source.path}'
        if counts:
            detail += f'; {counts}'
        rows.append(('info', label, detail))
    term.step('info', 'External memory detected', stream=sys.stdout)
    term.report(rows, stream=sys.stdout)


def _left_out(sources, chosen) -> list:
    keys = {source.consent_key for source in chosen}
    return [source for source in sources if source.consent_key not in keys]


def _confirm_native_memory_sources(
    opts: InstallOptions,
    sources,
) -> tuple[list, list]:
    """The sources chosen and those a person said no to: an unattended run says neither."""
    if opts.confirm_detected:
        return list(sources), []
    if opts.yes:
        term.step(
            'warn',
            'External memory',
            detail=(
                '--yes does not select among detected sources; pass '
                '--confirm-detected to import every newly detected source'
            ),
            stream=sys.stdout,
        )
        return [], []
    if not sys.stdin.isatty():
        term.step(
            'warn',
            'External memory',
            detail=(
                'non-interactive terminal; pass --confirm-detected to import '
                'newly detected native memories'
            ),
            stream=sys.stdout,
        )
        return [], []
    return _prompt_native_memory_sources(sources)


def _prompt_native_memory_sources(sources) -> tuple[list, list]:
    groups = source_groups(sources)
    try:
        import questionary

        from daecore.term._questionary import (
            CHECKLIST_INSTRUCTION,
            checklist_style,
            checklist_title,
        )

        labels = [
            (provider_for_kind(group[0].kind).display_name,
             term.count(sum(len(source.files) for source in group), 'file'),
             '; '.join(str(source.path) for source in group),
             group)
            for group in groups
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
        chosen = [source for group in answer for source in group]
        return chosen, _left_out(sources, chosen)
    except Exception:  # noqa: BLE001 - a checklist that cannot render falls back to one prompt per source
        selected, refused = [], []
        for group in groups:
            label = (f'{group[0].kind}: {term.count(sum(len(source.files) for source in group), "file")} at '
                     + '; '.join(str(source.path) for source in group))
            try:
                approved = term.confirm(
                    f'Import {label}?',
                    stream=sys.stderr,
                )
            except (EOFError, RuntimeError):
                return selected, refused
            except KeyboardInterrupt:
                raise
            (selected if approved else refused).extend(group)
        return selected, refused


def source_groups(sources):
    """One selectable consent unit, including every physical route it authorizes."""
    grouped = {}
    for source in sources:
        grouped.setdefault(source.consent_key, []).append(source)
    return tuple(tuple(group) for group in grouped.values())
