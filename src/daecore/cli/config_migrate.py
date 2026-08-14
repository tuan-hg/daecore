"""Hidden `_config-migrate` — migration onto the schema-v2 authority file.

`daecore update` owns this bridge: its currency probe runs ``--check`` and
its post-install sequence runs ``--apply`` through the freshly installed
runtime, the only code guaranteed to understand the target schema. The
default mode plans: it reports what ``--apply`` would write and touches
nothing.

The migration composes ONE complete document write: a stanza for every
registered workspace (imported from the legacy repository ``daecore.toml``
and ``.daecoreignore`` where present) on top of either the preserved bytes
of an existing schema-v2 file or a fresh render that carries the packaged
template plus the previous global file's operator values. The document is
parsed and validated against the registry in memory before the atomic
write. There is no torn intermediate to journal here: the authority write
is atomic and the follow-up registry re-save (which drops the retired
``sources_origin`` field) is idempotent, so a crash between the two leaves
a loadable pair that a re-run converges.
"""
from __future__ import annotations

import glob
import json
import sys
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path

from daecore import term
from daecore.cli import exit_codes
from daecore.config.authority import GLOBAL_TABLE_NAMES

_CHECK_JSON_SCHEMA = 1

# Installation-wide tables a legacy repository daecore.toml could pin. Keep
# this derived from the authority's closed schema so migration cannot silently
# drop a newly supported table. Differing values across repositories are an
# operator decision, never a silent merge.

INSTALLATION_TABLES = tuple(sorted(GLOBAL_TABLE_NAMES))

# Top-level keys of a legacy global file that are NOT carried verbatim:
# schema_version is rewritten, workspace stanzas are composed fresh, and
# top-level sources/ignore are handled by their own explicit stops.
_PRESERVE_SKIP = frozenset({'schema_version', 'workspace', 'sources', 'ignore'})


class _MigrationStop(Exception):
    """A configuration state the migration refuses to guess about."""


def _pid_alive(pid: int) -> bool:
    from daecore.storage.janitor import _pid_alive as impl

    return impl(pid)


def _daemon_running() -> bool:
    """True when the daemon pidfile names a live process."""
    from daecore.cli.daemon_commands import _default_pidfile_path

    try:
        raw = _default_pidfile_path().read_text(encoding='utf-8')
        pid = int(json.loads(raw)['pid'])
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return _pid_alive(pid)


@dataclass
class _WorkspacePlan:
    """Everything needed to author one workspace's stanza."""

    entry: object
    sources: tuple
    cascade: bool
    cascade_explicit: bool
    ignore_patterns: tuple[str, ...]
    installation_tables: dict
    old_declared: tuple[str, ...]
    overlaps: tuple[tuple[str, tuple[str, ...]], ...]
    toml_preimage: bytes | None
    ignore_preimage: bytes | None
    indexed_overlaps: tuple[str, ...] = ()


@dataclass
class _Assessment:
    base: str  # 'v2' | 'rebuild' | 'template'
    base_bytes: bytes | None
    base_raw: dict
    reasons: list
    plans: list
    conflicts: list
    registry: object


def _assess() -> _Assessment:
    from daecore.config.authority import (
        AuthorityConfigError,
        authority_config_path,
        parse_authority_document,
    )
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    registered = {entry.workspace_id: entry for entry in registry.workspaces}
    path = authority_config_path()
    reasons: list[str] = []
    base, base_bytes, base_raw = 'template', None, {}
    existing_ids: set[str] = set()
    if path.exists():
        payload = path.read_bytes()
        try:
            raw = tomllib.loads(payload.decode('utf-8'))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise _MigrationStop(
                f'{path}: the existing global configuration is unreadable '
                f'({exc}); fix or remove the file, then re-run'
            ) from exc
        base_bytes = payload
        if raw.get('schema_version') == 2:
            try:
                doc = parse_authority_document(payload, source=path)
            except AuthorityConfigError as exc:
                raise _MigrationStop(str(exc)) from exc
            base, base_bytes, base_raw = 'v2', payload, raw
            existing_ids = set(doc.stanzas)
            unknown = sorted(existing_ids - set(registered))
            if unknown:
                raise _MigrationStop(
                    f'{path}: stanza(s) for unregistered workspace(s): '
                    f'{", ".join(unknown)}; remove them or register the '
                    'workspaces, then re-run'
                )
        else:
            base, base_raw = 'rebuild', raw
            reasons.append('authority-schema-v1')
            if 'sources' in raw:
                raise _MigrationStop(
                    f'{path}: top-level [[sources]] cannot migrate '
                    'automatically — corpus sources live in workspace '
                    'stanzas; move them into the owning workspace, then '
                    're-run'
                )
            if 'ignore' in raw:
                raise _MigrationStop(
                    f'{path}: a pre-migration [ignore] table needs a hand '
                    'merge with the packaged ignore defaults; re-author it '
                    'on the schema-v2 file, then re-run'
                )
            stray = sorted(
                key for key, value in raw.items()
                if key != 'schema_version' and not isinstance(value, dict | list)
            )
            if stray:
                raise _MigrationStop(
                    f'{path}: unrecognized top-level value(s) '
                    f'{", ".join(stray)} need a hand merge, then re-run'
                )
    else:
        reasons.append('authority-missing')

    if base == 'v2':
        missing = sorted(set(registered) - existing_ids)
        reasons.extend(f'missing-stanza:{ws}' for ws in missing)
    else:
        missing = sorted(registered)
    plans = [_workspace_plan(registered[wsid]) for wsid in missing]
    conflicts = _installation_conflicts(base, base_raw, plans)
    return _Assessment(base, base_bytes, base_raw, reasons, plans, conflicts, registry)


def _read_legacy_input(path: Path) -> bytes | None:
    if not path.exists():
        return None
    if not path.is_file():
        raise _MigrationStop(f'{path}: legacy migration input is not a file')
    try:
        return path.read_bytes()
    except OSError as exc:
        raise _MigrationStop(
            f'{path}: legacy migration input is unreadable ({exc})'
        ) from exc


def _workspace_plan(entry) -> _WorkspacePlan:
    root = Path(entry.root_path)
    ignore_path = root / '.daecoreignore'
    from daecore.config.legacy_intake import load_legacy_ignore

    try:
        legacy_ignore = load_legacy_ignore(ignore_path)
    except Exception as exc:
        raise _MigrationStop(str(exc)) from exc
    ignore_preimage = legacy_ignore.payload
    ignore_patterns = legacy_ignore.patterns
    sources: tuple = ()
    cascade, cascade_explicit = True, False
    installation_tables: dict = {}
    toml_path = root / 'daecore.toml'
    toml_preimage = _read_legacy_input(toml_path)
    if toml_preimage is not None:
        try:
            raw = tomllib.loads(toml_preimage.decode('utf-8'))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError, OSError) as exc:
            raise _MigrationStop(
                f'{toml_path}: legacy workspace configuration is unreadable '
                f'({exc}); fix or remove it, then re-run'
            ) from exc
        installation_tables = {
            key: raw[key] for key in INSTALLATION_TABLES if key in raw
        }
        if raw.get('sources'):
            from daecore.config import ConfigError
            from daecore.config.loader import _build_config

            try:
                cfg = _build_config(raw, toml_path, root)
            except ConfigError as exc:
                raise _MigrationStop(f'{toml_path}: {exc}') from exc
            sources = tuple(
                s for s in cfg.sources
                if getattr(s, 'origin', 'declared') != 'discovered'
            )
            cascade = bool(getattr(cfg.discovery, 'cascade', True))
            cascade_explicit = bool(
                getattr(cfg.discovery, 'cascade_explicit', False)
            )
        elif isinstance(raw.get('discovery'), dict) and 'cascade' in raw['discovery']:
            cascade = bool(raw['discovery']['cascade'])
            cascade_explicit = True
    from daecore.config.legacy_intake import declared_ignore_overlaps

    try:
        old_declared, overlaps = declared_ignore_overlaps(
            root, sources, ignore_patterns,
        )
    except Exception as exc:
        raise _MigrationStop(str(exc)) from exc
    return _WorkspacePlan(
        entry=entry,
        sources=sources,
        cascade=cascade,
        cascade_explicit=cascade_explicit,
        ignore_patterns=ignore_patterns,
        installation_tables=installation_tables,
        old_declared=old_declared,
        overlaps=overlaps,
        toml_preimage=toml_preimage,
        ignore_preimage=ignore_preimage,
    )


def _installation_conflicts(base: str, base_raw: dict, plans) -> list:
    """Installation-wide tables that do not migrate to one obvious value.

    Returns ``(table, options, adoptable)`` triples where ``options`` maps a
    normalized value rendering to the labels declaring it. ``adoptable`` is
    the raw value to carry into the composed document when exactly one
    distinct value exists and the base does not already carry the table;
    otherwise ``None`` (a conflict requiring an explicit choice, or — on a
    hand-authored v2 base — a hand merge).
    """
    findings = []
    for table in INSTALLATION_TABLES:
        options: dict[str, list[str]] = {}
        values: dict[str, object] = {}
        if table in base_raw:
            key = json.dumps(base_raw[table], sort_keys=True, default=str)
            options.setdefault(key, []).append('global configuration')
            values[key] = base_raw[table]
        for plan in plans:
            if table in plan.installation_tables:
                key = json.dumps(
                    plan.installation_tables[table], sort_keys=True, default=str,
                )
                options.setdefault(key, []).append(plan.entry.display_name)
                values[key] = plan.installation_tables[table]
        if not options:
            continue
        repo_only = any(
            table in plan.installation_tables for plan in plans
        )
        if len(options) == 1:
            if table in base_raw or not repo_only:
                continue  # already carried by the base, nothing to adopt
            if base == 'v2':
                # A hand-authored v2 file does not silently absorb legacy
                # geometry; the operator merges it deliberately.
                findings.append((table, options, None))
                continue
            (key,) = options
            findings.append((table, options, values[key]))
            continue
        findings.append((table, options, None))
    return findings


def _render_tables(preserved: dict) -> str:
    """Deterministic TOML rendering of preserved top-level tables."""
    from daecore.cli.absorb_commands import _toml_value

    lines: list[str] = []

    def emit(prefix: str, mapping: dict) -> None:
        scalars = {
            key: value for key, value in mapping.items()
            if not isinstance(value, dict)
        }
        subs = {
            key: value for key, value in mapping.items()
            if isinstance(value, dict)
        }
        if scalars or not subs:
            lines.append(f'[{prefix}]')
            for key, value in scalars.items():
                lines.append(f'{key} = {_toml_value(value)}')
            lines.append('')
        for key, value in subs.items():
            emit(f'{prefix}.{key}', value)

    for key, value in preserved.items():
        if isinstance(value, dict):
            emit(key, value)
    return '\n'.join(lines)


def _compose(assessment: _Assessment, resolutions: dict) -> bytes:
    from daecore.cli.absorb_commands import _render_workspace_stanza

    if assessment.base == 'v2':
        text = assessment.base_bytes.decode('utf-8')
        if not text.endswith('\n'):
            text += '\n'
    else:
        from daecore.config.authority import packaged_authority_template_bytes

        text = packaged_authority_template_bytes().decode('utf-8')
        if not text.endswith('\n'):
            text += '\n'
        preserved = {
            key: value for key, value in assessment.base_raw.items()
            if key not in _PRESERVE_SKIP and isinstance(value, dict)
        }
        preserved.update(resolutions)
        rendered = _render_tables(preserved)
        if rendered:
            text += '\n# Migrated from the previous configuration\n' + rendered
            if not text.endswith('\n'):
                text += '\n'
    for plan in assessment.plans:
        sources = plan.sources
        text += _render_workspace_stanza(
            plan.entry,
            sources,
            cascade=plan.cascade,
            cascade_explicit=plan.cascade_explicit,
            ignore_patterns=plan.ignore_patterns,
        )
    return text.encode('utf-8')


def _resolve_conflicts(assessment: _Assessment, *, interactive: bool) -> dict:
    """Adopt unambiguous installation tables; decide or stop on conflicts."""
    resolutions: dict = {}
    for table, options, adoptable in assessment.conflicts:
        if adoptable is not None:
            resolutions[table] = adoptable
            (labels,) = options.values()
            term.step(
                'info',
                f'adopting installation-wide [{table}]',
                detail=f'from {", ".join(labels)}',
                stream=sys.stderr,
            )
            continue
        rendered = '; '.join(
            f'{value} (from {", ".join(labels)})'
            for value, labels in options.items()
        )
        if assessment.base == 'v2' or not interactive:
            raise _MigrationStop(
                f'installation-wide [{table}] differs across legacy '
                f'configurations: {rendered}; the authority carries exactly '
                'one value — choose it interactively or hand-merge, then '
                're-run'
            )
        try:
            # `--interactive` is the operator's explicit assertion of a
            # terminal, so the reader is bound directly instead of letting
            # the prompt helper re-sniff a stream a wrapper may have
            # replaced (update forwards its own stdin to this bridge).
            picked = term.choose(
                f'Choose the installation-wide [{table}] value',
                [
                    (value, f'declared by {", ".join(labels)}')
                    for value, labels in options.items()
                ],
                stream=sys.stderr,
                input_fn=input,
            )
        except RuntimeError as exc:
            raise _MigrationStop(
                f'no valid choice for installation-wide [{table}] ({exc}); '
                're-run and pick one of the listed values'
            ) from None
        # Recover the raw value behind the normalized rendering.
        for plan in assessment.plans:
            if table in plan.installation_tables:
                key = json.dumps(
                    plan.installation_tables[table], sort_keys=True, default=str,
                )
                if key == picked:
                    resolutions[table] = plan.installation_tables[table]
        if table in assessment.base_raw:
            key = json.dumps(assessment.base_raw[table], sort_keys=True, default=str)
            if key == picked:
                resolutions[table] = assessment.base_raw[table]
    return resolutions


def _resolve_overlaps(assessment: _Assessment, *, interactive: bool) -> None:
    """Decide every ignore-vs-declared overlap, or stop.

    Under the authority, declared sources win over ignore patterns — every
    overlapping file silently flips from suppressed to indexed. That flip is
    never automatic: the operator either keeps the file indexed or carves it
    out of the source with an exclude glob. A generic ``--yes`` cannot
    answer for it.
    """
    pending: list[str] = []
    for index, plan in enumerate(assessment.plans):
        if not plan.overlaps:
            continue
        display = plan.entry.display_name
        if not interactive:
            for source_name, rels in plan.overlaps:
                shown = ', '.join(rels[:5]) + (' …' if len(rels) > 5 else '')
                pending.append(
                    f'{display}: source {source_name!r} declares {len(rels)} '
                    f'file(s) the legacy ignore suppressed ({shown})'
                )
            continue
        sources = list(plan.sources)
        indexed: list[str] = []
        for source_name, rels in plan.overlaps:
            shown = ', '.join(rels[:5]) + (' …' if len(rels) > 5 else '')
            term.step(
                'warn',
                f'{display}: declared source {source_name!r} overlaps the '
                'legacy ignore patterns',
                detail=(
                    f'{len(rels)} file(s) were suppressed under the old '
                    f'semantics and would now index: {shown}'
                ),
                stream=sys.stderr,
            )
            try:
                # `--interactive` asserts an operator terminal; bind the
                # reader directly rather than re-sniffing the stream.
                index_them = term.confirm(
                    f'Index {len(rels)} previously ignored file(s) in '
                    f'source {source_name!r}?',
                    default=False,
                    assume_yes=False,
                    stream=sys.stderr,
                    input_fn=input,
                )
            except RuntimeError as exc:
                raise _MigrationStop(
                    f'{display}: the overlap choice needs an interactive '
                    f'operator ({exc})'
                ) from None
            if index_them:
                indexed.extend(rels)
                continue
            escaped_rels = tuple(glob.escape(rel) for rel in rels)
            for position, source in enumerate(sources):
                if source.name == source_name:
                    sources[position] = replace(
                        source,
                        exclude_globs=(
                            *tuple(source.exclude_globs or ()),
                            *escaped_rels,
                        ),
                    )
        assessment.plans[index] = replace(
            plan, sources=tuple(sources), indexed_overlaps=tuple(indexed),
        )
    if pending:
        raise _MigrationStop(
            'legacy ignore patterns suppress declared source file(s); this '
            'choice needs the operator (a generic --yes cannot answer): '
            + ' | '.join(pending)
        )


def _report_file_sets(assessment: _Assessment) -> None:
    for plan in assessment.plans:
        if not plan.sources:
            continue
        old = set(plan.old_declared)
        new = old | set(plan.indexed_overlaps)
        delta = (
            f'+{len(new - old)} re-included' if new != old else 'unchanged'
        )
        term.step(
            'info',
            f'declared file-set: {plan.entry.display_name}',
            detail=f'{len(old)} → {len(new)} file(s); {delta}',
            stream=sys.stderr,
        )


def _perform(
    assessment: _Assessment,
    *,
    apply_mode: bool,
    interactive: bool,
) -> int:
    from daecore.config.authority import (
        AuthorityConfigError,
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        validate_authority_document,
    )

    if apply_mode and _daemon_running():
        term.step(
            'fail',
            'the daemon is running',
            detail='stop it first; `daecore update` sequences this automatically',
            stream=sys.stderr,
        )
        return exit_codes.FAILED

    interactive = apply_mode and interactive
    resolutions = _resolve_conflicts(assessment, interactive=interactive)
    _resolve_overlaps(assessment, interactive=interactive)
    _report_file_sets(assessment)

    payload = _compose(assessment, resolutions)
    try:
        doc = parse_authority_document(payload, source=authority_config_path())
        validate_authority_document(doc, assessment.registry)
    except AuthorityConfigError as exc:
        raise _MigrationStop(str(exc)) from exc

    if not apply_mode:
        term.step(
            'info',
            'migration plan',
            detail=(
                f'{len(assessment.plans)} stanza(s) to author from base '
                f'{assessment.base!r}; run with --apply to write'
            ),
            stream=sys.stderr,
        )
        return exit_codes.DRIFT

    from daecore._atomic_file import atomic_write_bytes
    from daecore.config.authority_store import update_recovery_copy
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope
    from daecore.workspace.config_transaction import (
        _recover_config_transaction_unlocked,
        config_transaction_path,
        configuration_writer_locks,
    )
    from daecore.workspace.registry import (
        _save_registry_unlocked,
        load_registry,
    )

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['configuration-mutation'],
        authority=Authority.CONFIGURATION,
        effect=Effect.MUTATE,
    ):
        with configuration_writer_locks():
            recovery = _recover_config_transaction_unlocked()
            if recovery.status == 'corrupt':
                raise _MigrationStop(
                    f'{config_transaction_path()}: an intake transaction '
                    'could not be recovered; resolve it before migrating'
                )
            active_path = authority_config_path()
            if load_registry() != assessment.registry:
                raise _MigrationStop(
                    'workspace registry changed after migration planning; '
                    're-run the migration against the current state'
                )
            try:
                current_authority = active_path.read_bytes()
            except FileNotFoundError:
                current_authority = None
            if current_authority != assessment.base_bytes:
                raise _MigrationStop(
                    f'{active_path} changed after migration planning; '
                    'the concurrent edit was preserved — re-run'
                )
            for plan in assessment.plans:
                root = Path(plan.entry.root_path)
                if _read_legacy_input(root / 'daecore.toml') != plan.toml_preimage:
                    raise _MigrationStop(
                        f'{root / "daecore.toml"} changed after migration '
                        'planning; re-run'
                    )
                if (
                    _read_legacy_input(root / '.daecoreignore')
                    != plan.ignore_preimage
                ):
                    raise _MigrationStop(
                        f'{root / ".daecoreignore"} changed after migration '
                        'planning; re-run'
                    )
            if not atomic_write_bytes(active_path, payload):
                raise OSError(f'could not write {active_path}')
            # Re-save drops the retired sources_origin field; idempotent.
            _save_registry_unlocked(assessment.registry)
            update_recovery_copy(payload, recovery_copy_path())

    from daecore.observability.event_log import append_daemon_event

    append_daemon_event(
        'update.config_migrated',
        'info',
        workspaces=len(assessment.registry.workspaces),
        content_sha256=doc.content_sha256,
        stanzas_added=len(assessment.plans),
    )
    term.step(
        'ok',
        'configuration authority migrated',
        detail=(
            f'{len(assessment.plans)} stanza(s) authored; recovery copy '
            'updated'
        ),
        stream=sys.stderr,
    )
    return exit_codes.OK


def cmd_config_migrate(args) -> int:
    """Plan, probe, or perform the schema-v2 authority migration."""
    apply_mode = bool(getattr(args, 'apply', False))
    check_mode = bool(getattr(args, 'check', False))
    try:
        assessment = _assess()
    except _MigrationStop as exc:
        if check_mode:
            from daecore.cli import machine

            machine.emit_error(str(exc), schema_version=_CHECK_JSON_SCHEMA)
        else:
            term.step(
                'fail',
                'configuration migration cannot proceed',
                detail=str(exc),
                stream=sys.stderr,
            )
        return exit_codes.FAILED

    needed = bool(assessment.reasons)
    if check_mode:
        from daecore.cli import machine

        machine.emit_success(
            {'needed': needed, 'reasons': list(assessment.reasons)},
            schema_version=_CHECK_JSON_SCHEMA,
        )
        return exit_codes.DRIFT if needed else exit_codes.OK
    if not needed:
        term.step(
            'ok', 'configuration authority is current', stream=sys.stderr,
        )
        return exit_codes.OK
    try:
        return _perform(
            assessment,
            apply_mode=apply_mode,
            interactive=bool(getattr(args, 'interactive', False)),
        )
    except _MigrationStop as exc:
        term.step(
            'fail',
            'configuration migration cannot proceed',
            detail=str(exc),
            stream=sys.stderr,
        )
        return exit_codes.FAILED


__all__ = ['cmd_config_migrate']
