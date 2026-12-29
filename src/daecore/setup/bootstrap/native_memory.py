"""Native-memory selection: store detection, bundle adoption, source intake."""
from __future__ import annotations

import sys
from typing import Any

from daecore import term
from daecore.memory.native_providers import provider_for_kind
from daecore.setup.bootstrap.types import (
    InstallOptions,
    InstallReadiness,
    NativeMemoryPlan,
    PlanApplyOutcome,
)

CHOICES_LOST = 'The file that holds your earlier choices is damaged, so Setup asks again.'


def _detect_and_report_memory_store(*, quiet: bool = False) -> str:
    """Probe the canonical encrypted store and print the install banner.

    Probe failures propagate to the bootstrap safety gate and refuse
    before mutation. ``quiet`` suppresses the banner after an encrypted-bundle
    adoption has already announced the restore.
    """
    from daecore.paths import store_presence

    presence, detail = store_presence()
    if presence == 'error':
        raise OSError(detail or 'its folder could not be read')
    notice = (
        'Found your saved memories. Setup keeps them and checks them.'
        if presence == 'present'
        else 'No saved memories found. New ones will be stored encrypted on this device.'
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

    An unreadable marker must stop planning before any provisioning.
    """
    from daecore.setup.uninstall_manifest import read_orphaned_manifest
    from daecore.time_utils import calendar, parse_time

    manifest = read_orphaned_manifest()
    if manifest is None:
        return None
    count = manifest['record_count']
    saved = parse_time(manifest['created_at'])
    if saved is None:
        raise ValueError('invalid date in the retained memory manifest')
    saved_txt = term.format_when(calendar().wall(saved).date())
    count_txt = term.count(count, 'record') if isinstance(count, int) else 'prior memory'
    term.step(
        'info',
        'Retained memory store found',
        detail=f'{count_txt}, saved {saved_txt}; recovery will be verified during installation',
        persistent=True,
        stream=sys.stdout,
    )
    return manifest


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
        from daecore.setup.uninstall_manifest import (
            delete_orphaned_manifest,
            read_orphaned_manifest,
        )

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
    from daecore.memory.native_import import (
        discover_native_memory_sources,
        select_consented_native_memory_sources,
    )

    try:
        state, groups, damage = _saved_connections()
        sources = discover_native_memory_sources(include_empty=True, registry=registry, connections=groups)
        selected = select_consented_native_memory_sources(sources, state=state, include_all_consent=True)
    except Exception as exc:  # noqa: BLE001 - discovery failure is reported in the plan
        return NativeMemoryPlan(error=f'discovery failed ({exc})')
    if not (sources or selected or damage):
        # Nothing to connect is no problem; the review's Agent memory row says so.
        return NativeMemoryPlan()

    # The review names what is connected, what cannot be read now, and what an unattended run left undecided.
    new_sources = [source for source in sources if source.consent_key not in state]
    chosen, refused = _choose_new_sources(opts, new_sources, select_sources, again=damage is not None)
    decided = {source.consent_key for source in (*chosen, *refused)}
    # A folder without an answer might be one the person refused before, so a damaged file waits for every answer.
    answered = decided == {source.consent_key for source in new_sources} and _can_answer(opts)
    return NativeMemoryPlan(
        discovered=tuple(sources),
        selected=(*selected, *chosen),
        newly_selected=tuple(chosen),
        # A folder outside every workspace connects only when a person asks, so its no needs no record. Beside a damaged
        # file it does: the lost entry may have been a refusal that a workspace added later must not undo.
        declined=tuple(source for source in refused if source.workspace_id or damage),
        undecided=() if chosen or refused else tuple(new_sources),
        damage=damage,
        replaces_damaged=bool(damage and answered),
    )


def _saved_connections() -> tuple[dict, dict, str | None]:
    """The connections, what keeps each folder with its source, and what is wrong with a damaged file."""
    from daecore.memory.consent import DamagedConsentError, consent_state
    from daecore.sync.discovery import recorded_connections

    try:
        state = consent_state()
    except DamagedConsentError as exc:
        # The last scan still tells the sources apart, so a folder that is chosen again keeps its memories.
        return {}, recorded_connections(), exc.problem
    return state, state, None


def _asks(opts: InstallOptions) -> bool:
    return not (opts.yes or opts.confirm_detected)


def _can_answer(opts: InstallOptions) -> bool:
    """Whether this run has someone's answer: a person at a terminal, or the option that connects every folder."""
    return opts.confirm_detected or _asks(opts) and sys.stdin.isatty()


def _choose_new_sources(
    opts: InstallOptions, sources: list[Any], select_sources, *, again: bool,
) -> tuple[list[Any], list[Any]]:
    """The sources chosen and those refused, asked in the wizard's own checklist when it offers one. ``again`` says
    that earlier choices were lost."""
    if not sources:
        return [], []
    if select_sources is not None and _asks(opts):
        chosen = select_sources(sources, again=again)
        return chosen, _left_out(sources, chosen)
    if again and _can_answer(opts):
        term.step('warn', 'Agent memory', detail=CHOICES_LOST, stream=sys.stdout)
    return _confirm_native_memory_sources(opts, sources)


def _apply_native_memory_plan(
    plan: NativeMemoryPlan,
    *,
    config,
) -> PlanApplyOutcome:
    """Save the connection choices and sync the selected agent memory sources. A problem is the outcome's
    detail, which setup shows on the step's own row."""
    if plan.error:
        return PlanApplyOutcome(False, plan.error)
    if plan.damage is not None and not plan.replaces_damaged:
        return PlanApplyOutcome(False, f'{plan.damage}; run `daecore setup` in a terminal to choose them again')

    selected = list(plan.selected)
    consent_error = None
    try:
        _save_choices(plan)
        if not selected:
            return PlanApplyOutcome(
                True,
                'No agent memory sources selected',
            )
    except Exception as exc:  # noqa: BLE001 - a consent failure is reported and its sources dropped
        consent_error = str(exc) or 'Could not save agent memory connection choices'
        unsaved = {source.consent_key for source in plan.newly_selected}
        selected = [source for source in selected if source.consent_key not in unsaved]
        if not selected:
            return PlanApplyOutcome(False, consent_error)
    return _sync_selected(config, selected, consent_error)


def _save_choices(plan: NativeMemoryPlan) -> None:
    from daecore.sync.consent import (
        decline_install_sources,
        follow_workspaces,
        grant_install_sources,
        replace_damaged_connections,
    )
    from daecore.sync.discovery import persist_native_discovery
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    names = {
        entry.workspace_id: entry.display_name
        for entry in (registry.workspaces if registry is not None else ())
    }
    if plan.replaces_damaged:
        replace_damaged_connections(list(plan.newly_selected), list(plan.declined), names=names)
    follow_workspaces(plan.discovered)
    persist_native_discovery(
        plan.discovered,
        complete_scan=True,
        touch_unchanged=False,
        workspace_display=names,
    )
    if not plan.replaces_damaged:
        decline_install_sources(list(plan.declined), names=names)
        grant_install_sources(list(plan.newly_selected), names=names)


def _sync_selected(config, selected: list[Any], consent_error: str | None) -> PlanApplyOutcome:
    from daecore.sync.reattach import import_native_sources

    try:
        report = import_native_sources(
            config,
            selected,
            touch_unchanged=False,
            # The reviewed plan contains the full account-wide source census.
            complete_source_set=True,
        )
    except Exception as exc:  # noqa: BLE001 - an import failure is the step's outcome
        return PlanApplyOutcome(False, f'agent memory sync did not finish: {exc}')
    term.step(
        'ok',
        'Agent memory sync',
        detail=(
            f'{report.records_imported} new, {report.records_updated} updated, '
            f'{report.records_withdrawn} withdrawn, '
            f'{report.records_pending_removal} awaiting confirmation, '
            f'{report.skipped_unchanged} unchanged'
        ),
        stream=sys.stdout,
    )
    for item in report.skipped:
        term.step('warn', 'Agent memory sync', detail=f'skipped {item}', stream=sys.stderr)
    problems = [] if consent_error is None else [consent_error]
    problems += report.errors
    return PlanApplyOutcome(
        not problems,
        '; '.join(problems) if problems else 'Synced the selected agent memory sources',
    )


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
    if not _can_answer(opts):
        return [], []
    return _prompt_native_memory_sources(sources)


def _prompt_native_memory_sources(sources) -> tuple[list, list]:
    groups = source_groups(sources)
    try:
        answer = _ask_checklist(groups)
    except Exception:  # noqa: BLE001 - a checklist that cannot render falls back to one prompt per source
        return _ask_each(groups)
    if answer is None:
        raise KeyboardInterrupt
    chosen = [source for group in answer for source in group]
    return chosen, _left_out(sources, chosen)


def _file_count(group) -> str:
    return term.count(sum(len(source.files) for source in group), 'file')


def _folders(group) -> str:
    return '; '.join(str(source.path) for source in group)


def _ask_checklist(groups):
    """The groups ticked, or None when the person cancelled."""
    import questionary

    from daecore.term._questionary import (
        CHECKLIST_INSTRUCTION,
        checklist_style,
        checklist_title,
    )

    labels = [(provider_for_kind(group[0].kind).display_name, _file_count(group), group) for group in groups]
    widths = {'name_width': max(len(name) for name, _files, _group in labels),
              'note_width': max(len(files) for _name, files, _group in labels)}
    choices = [questionary.Choice(title=checklist_title(name, _folders(group), note=files, **widths), value=group,
                                  checked=True) for name, files, group in labels]
    with term.suspend_live_output(stream=sys.stderr):
        return questionary.checkbox(
            'Which agent memory should Daecore read?',
            choices=choices,
            instruction=CHECKLIST_INSTRUCTION,
            style=checklist_style(),
        ).ask()


def _ask_each(groups) -> tuple[list, list]:
    """One yes-or-no question per group. Input that ends keeps the answers given so far."""
    selected, refused = [], []
    for group in groups:
        try:
            approved = term.confirm(
                f'Connect {group[0].kind}: {_file_count(group)} at {_folders(group)}?',
                stream=sys.stderr,
            )
        except (EOFError, RuntimeError):
            break
        (selected if approved else refused).extend(group)
    return selected, refused


def source_groups(sources):
    """One selectable consent unit, including every physical route it authorizes."""
    grouped = {}
    for source in sources:
        grouped.setdefault(source.consent_key, []).append(source)
    return tuple(tuple(group) for group in grouped.values())
