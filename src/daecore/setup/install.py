"""One-shot bootstrap: `daecore install` runs the full new-workspace flow.

Orchestrates the six individual verbs (init → warm → setup → absorb →
refresh → doctor) so a fresh adopter goes from `pip install daecore` to a working,
agent-wired, indexed workspace with a single command. Each step is
delegated to the corresponding `cmd_*` handler so power users running
the verbs individually see the same behaviour.

Idempotent: re-running on an already-configured workspace re-checks
each step, only acting when something has drifted. Failures in earlier
steps don't auto-abort later ones — the orchestrator reports a
summary and exits 1 if any required step failed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from daecore import envconf
from daecore.cli.help_screens import DesignedVerbParser
from daecore.observability.rotate import append_with_rotation as _rotate_append
from daecore.paths import home
from daecore.setup.fs_probe import (
    detect_virtualized_path,
    write_virtualization_ack,
)

# Steps and their default skip flags. Ordering matters — earlier steps
# create state that later steps consume (init → workspace config ack; warm →
# embedder cache; setup → host hooks; absorb → register cwd as workspace #1;
# refresh → build the registered workspace's index; doctor reads everything
# above to verify). `absorb` must precede `refresh`: registration is what makes
# the --rebuild-global refresh have a workspace to build.
STEP_NAMES = ('init', 'warm', 'setup', 'absorb', 'refresh', 'doctor')
_ACCELERATOR_PREFLIGHT_ENV = 'DAECORE_INSTALL_ACCELERATOR_PREFLIGHT_DONE'

_CMD_WARM_REQUIRED_ATTRS = ('config',)
_CMD_REFRESH_REQUIRED_ATTRS = (
    'full',
    'dry_run',
    'verbose',
    'config',
    'delta',
    'sources',
)
_CMD_DOCTOR_REQUIRED_ATTRS = ('json', 'config')


def probe_path_safety(path: Path):
    """Lazy test seam for the active-store filesystem probe."""
    from daecore.storage.fs_safety import probe_path_safety as _probe

    return _probe(path)


@dataclass(frozen=True)
class InstallOptions:
    """Resolved flags for one `daecore install` run."""

    skip: frozenset[str]
    yes: bool
    refresh_templates: bool
    project_root: Path
    config_path: Path | None
    host: tuple[str, ...]
    scope: str | None
    allow_editable_runtime: bool = False
    force_virtualized_fs: bool = False
    confirm_detected: bool = False


@dataclass
class StepResult:
    """One step's outcome — `status` is `ok` / `skipped` / `failed`."""

    name: str
    status: str
    rc: int = 0
    note: str = ''


def build_parser() -> argparse.ArgumentParser:
    """Argparse surface for `daecore install`. Reused by tests + delegate."""
    p = DesignedVerbParser(
        prog='daecore install',
        description=(
            'Bootstrap a working Daecore install in one shot -- '
            'init, warm, setup, absorb, refresh, doctor.'
        ),
    )
    p.add_argument(
        '--skip',
        action='append',
        choices=list(STEP_NAMES),
        default=[],
        help='Skip one or more steps. Repeatable.',
    )
    p.add_argument('--yes', action='store_true',
                   help='Skip confirmation prompts (CI-friendly).')
    p.add_argument(
        '--confirm-detected',
        action='store_true',
        help=(
            'Accept newly detected external Claude/Codex memory sources during '
            'non-interactive install. Required with --yes in CI to import them.'
        ),
    )
    p.add_argument(
        '--refresh-templates',
        action='store_true',
        help='Run setup with --refresh-templates.',
    )
    p.add_argument(
        '--host',
        action='append',
        default=[],
        help='Restrict setup step to one or more named hosts. Repeatable.',
    )
    p.add_argument(
        '--scope',
        choices=['project', 'user'],
        help='Pass-through to the setup step.',
    )
    p.add_argument(
        '--allow-editable-runtime',
        action='store_true',
        help=(
            'Pass through to setup. Use only when deliberately wiring MCP '
            'hosts to an editable Daecore development checkout.'
        ),
    )
    p.add_argument(
        '--force-virtualized-fs',
        action='store_true',
        help=(
            'Override only the name-based OneDrive/Dropbox/Google Drive '
            'advisory. Writes a permanent doctor warning; does not override network, '
            'cloud-tagged, unknown, or indeterminate filesystems.'
        ),
    )
    p.add_argument(
        '--project-root',
        type=Path,
        default=Path.cwd(),
        help='Project root (defaults to CWD).',
    )
    p.add_argument('--config', type=Path, help='Path to daecore.toml.')
    p.add_argument(
        '--check-records',
        action='store_true',
        help=(
            'Scan ~/.daecore/memory/records.jsonl for flagged records '
            '(_daecore_scanner_flagged=true) and unscanned records '
            '(_daecore_scanner_unavailable=true). Exits 0 when none found, 1 if any.'
        ),
    )
    return p


def _count_flagged_records() -> int:
    """Count records in records.jsonl carrying a scanner-flagged verdict.

    Checks both the top-level `_daecore_scanner_flagged` and the persisted
    `metadata.scanner_flagged` field. The latter is the canonical durable
    location after the write-queue drain path persists scanner verdicts;
    the top-level check preserves compatibility with any records written
    before the field moved into metadata.
    """
    _mem_home = envconf.get('DAECORE_MEMORY_HOME')
    records_path = (
        Path(_mem_home).expanduser() / 'records.jsonl'
        if _mem_home
        else home() / 'memory' / 'records.jsonl'
    )
    if not records_path.exists():
        return 0
    count = 0
    try:
        for line in records_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get('_daecore_scanner_flagged') is True:
                    count += 1
                    continue
                meta = obj.get('metadata') if isinstance(obj.get('metadata'), dict) else None
                if meta and meta.get('scanner_flagged') is True:
                    count += 1
            except json.JSONDecodeError:
                pass
    except OSError:
        pass
    return count


def _count_unavailable_records() -> int:
    """Count records in records.jsonl written while the scanner was unavailable.

    Checks both the top-level `_daecore_scanner_unavailable` and the persisted
    `metadata.scanner_unavailable` field. The top-level marker is set by
    server.py:remember() on ImportError; the metadata field is the canonical
    durable form written by the write-queue drain path. Both are checked for
    compatibility with records written before the field moved into metadata.
    """
    _mem_home = envconf.get('DAECORE_MEMORY_HOME')
    records_path = (
        Path(_mem_home).expanduser() / 'records.jsonl'
        if _mem_home
        else home() / 'memory' / 'records.jsonl'
    )
    if not records_path.exists():
        return 0
    count = 0
    try:
        for line in records_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get('_daecore_scanner_unavailable') is True:
                    count += 1
                    continue
                meta = obj.get('metadata') if isinstance(obj.get('metadata'), dict) else None
                if meta and meta.get('scanner_unavailable') is True:
                    count += 1
            except json.JSONDecodeError:
                pass
    except OSError:
        pass
    return count


def cmd_check_records(argv: list[str] | None = None) -> int:
    """Scan records.jsonl for scanner-flagged and scanner-unavailable entries.

    Exits 0 when neither flagged nor unscanned records are found, 1 if any
    are found. Unscanned records were admitted while the security extras were
    not installed; they carry `_daecore_scanner_unavailable` / `metadata.scanner_unavailable`.
    """
    flagged = _count_flagged_records()
    unavailable = _count_unavailable_records()
    if flagged == 0 and unavailable == 0:
        print('  check-records: 0 flagged records, 0 unscanned records — OK')
        return 0
    parts = []
    if flagged:
        parts.append(f'{flagged} flagged record(s) found — review ~/.daecore/quarantine/')
    if unavailable:
        parts.append(
            f'{unavailable} unscanned record(s) found — install security extras '
            'and re-index or re-remember affected content'
        )
    print(f'  check-records: {"; ".join(parts)}.')
    return 1


def main(argv: list[str] | None = None) -> int:
    """CLI entry — parses argv and runs the orchestrator."""
    args = build_parser().parse_args(argv)
    if args.check_records:
        return cmd_check_records()
    opts = InstallOptions(
        skip=frozenset(args.skip),
        yes=bool(args.yes),
        refresh_templates=bool(args.refresh_templates),
        project_root=args.project_root.resolve(),
        config_path=args.config,
        host=tuple(args.host) or ('all',),
        scope=args.scope,
        allow_editable_runtime=bool(args.allow_editable_runtime),
        force_virtualized_fs=bool(args.force_virtualized_fs),
        confirm_detected=bool(args.confirm_detected),
    )
    return run_install(opts)


def run_install(opts: InstallOptions) -> int:
    """Walk the six steps in order; return non-zero if any required step failed.

    Before walking the steps, adopt an orphaned memory bundle (from a prior
    `daecore uninstall`) and run the memory-store schema auto-detect so a
    `daecore uninstall && daecore install` round-trip is lossless. The detect
    step refuses a newer-schema *plaintext* store up-front (before any partial
    state mutation); an encrypted bundle is adopted in place and its store's own
    load path fail-closes on a schema it cannot read, so a newer-schema
    encrypted store degrades loudly at first use rather than at install.
    """
    _print_banner(opts)
    fs_rc = _run_fs_virtualization_preflight(opts)
    if fs_rc is not None:
        return fs_rc
    # Adopt an orphaned memory bundle (from a prior `daecore uninstall`) BEFORE
    # provisioning. The legacy plaintext detector below is blind to the
    # encrypted store, so suppress its "no store" banner once we've adopted —
    # the two lines would otherwise contradict each other.
    adopted = _adopt_orphaned_bundle()
    detected = _detect_and_report_memory_store(quiet=adopted)
    # Scope default auto-detect — disclose chosen default + opt-out.
    try:
        from pathlib import Path as _Path

        from daecore.config import auto_detect_scope_mode, count_distinct_scopes

        _mem_home = envconf.get('DAECORE_MEMORY_HOME')
        _records = (
            _Path(_mem_home).expanduser() / 'records.jsonl'
            if _mem_home
            else home() / 'memory' / 'records.jsonl'
        )
        _scope_count = count_distinct_scopes(_records)
        _scope_mode = auto_detect_scope_mode(_records)
        print(
            f'  scope default: auto-detected → {_scope_mode!r} '
            f'({_scope_count} distinct scope(s) in store). '
            f'Override: add [scope] mode = "strict|relaxed|all" in daecore.toml.'
        )
    except Exception:
        pass
    if detected is not None and detected.install_should_refuse:
        return 1
    _run_native_memory_import(opts)
    _drift_audit(opts.project_root)
    results: list[StepResult] = []
    # The accelerator preflight must run BEFORE the first step that imports
    # onnxruntime (warm loads fastembed): once those DLLs are loaded, Windows
    # refuses to replace them and the GPU runtime switch can never succeed
    # from this process.
    accel_step = next(
        (n for n in STEP_NAMES if n in ('warm', 'refresh') and n not in opts.skip),
        None,
    )
    for name in STEP_NAMES:
        if name in opts.skip:
            results.append(StepResult(name=name, status='skipped',
                                       note='--skip flag'))
            _print_step_skipped(name)
            continue
        if name == accel_step:
            accelerator_rc = _run_accelerator_preflight(opts)
            if accelerator_rc is not None:
                return accelerator_rc
        _print_step_header(name)
        runner = _STEP_RUNNERS[name]
        try:
            rc = runner(opts)
        except SystemExit as exc:
            # Some delegates `sys.exit(...)` inside; treat as a regular rc.
            rc = int(exc.code) if isinstance(exc.code, int) else 1
        except Exception as exc:  # noqa: BLE001 — surface anything as a step failure
            results.append(StepResult(name=name, status='failed', rc=1, note=str(exc)))
            print(f'  step {name!r} raised: {exc}', file=sys.stderr)
            continue
        status = 'ok' if rc == 0 else 'failed'
        results.append(StepResult(name=name, status=status, rc=rc))
    _print_summary(results)
    return 0 if all(r.status != 'failed' for r in results) else 1


def _detect_and_report_memory_store(*, quiet: bool = False):
    """Run the memory-store schema detect step; print the install banner line.

    Returns the DetectedStore on success (so `run_install` can branch
    on `install_should_refuse`), or None when the detector itself
    raised — in that case log and continue rather than block install
    on an internal probe failure. ``quiet`` suppresses the banner (used
    after an encrypted-bundle adoption already announced the restore;
    this detector only sees the legacy plaintext layout and would
    otherwise print a contradictory "no store" line).
    """
    try:
        from daecore.storage.detect import (
            detect_existing_store,
            render_install_notice,
        )
        detected = detect_existing_store()
        if not quiet:
            print(f'  {render_install_notice(detected)}')
        return detected
    except Exception as exc:  # noqa: BLE001
        print(
            f'  [daecore install] memory-store detect failed ({exc}); '
            f'continuing without auto-detect.',
            file=sys.stderr,
        )
        return None


def _adopt_orphaned_bundle() -> bool:
    """Adopt an orphaned memory bundle left by `daecore uninstall`, if present.

    Uninstall reduces the home to the encrypted store + sealed key + an
    `orphaned.json` manifest; install probes that manifest BEFORE
    provisioning, announces the restore loudly, and deletes the manifest.
    Returns True when a bundle was adopted.

    The store is adopted STRUCTURALLY — the provisioning steps build a fresh
    index/config/runtime around the surviving store and never delete it — so a
    missing or malformed manifest degrades only the announcement, never the
    data. Best-effort: any failure is logged and install proceeds.
    """
    try:
        from daecore.setup.uninstall import (
            delete_orphaned_manifest,
            read_orphaned_manifest,
        )
        manifest = read_orphaned_manifest()
        if manifest is None:
            return False
        count = manifest.get('record_count')
        saved = manifest.get('created_at')
        saved_txt = f', saved {saved[:10]}' if isinstance(saved, str) and saved else ''
        count_txt = f'{count} records' if isinstance(count, int) else 'prior memory'
        print(f'  restored memory store — {count_txt}{saved_txt}')
        delete_orphaned_manifest()
        return True
    except Exception as exc:  # noqa: BLE001 — adoption is best-effort, never blocks install
        print(
            f'  [daecore install] orphaned-bundle adoption skipped ({exc})',
            file=sys.stderr,
        )
        return False


def _run_native_memory_import(opts: InstallOptions) -> None:
    """Discover and optionally import native Claude/Codex memory.

    This is a fail-open install path: discovery, consent, scanner,
    or write failures are surfaced to the operator, but they never abort the
    install orchestrator.
    """
    try:
        from daecore.memory.native_import import (
            consent_state,
            discover_native_memory_sources,
            has_consent,
            import_native_memory_sources,
            record_consent,
        )
    except Exception as exc:  # noqa: BLE001
        print(
            f'  [external-memory] native import unavailable ({exc}); continuing.',
            file=sys.stderr,
        )
        return

    try:
        sources = discover_native_memory_sources(project_root=opts.project_root)
    except Exception as exc:  # noqa: BLE001
        print(
            f'  [external-memory] discovery failed ({exc}); continuing.',
            file=sys.stderr,
        )
        return
    if not sources:
        print('  external memory: no importable Claude/Codex native memory detected.')
        return

    _print_native_memory_sources(sources)
    state = consent_state()
    selected = [source for source in sources if has_consent(source, state)]
    new_sources = [source for source in sources if not has_consent(source, state)]
    if new_sources:
        newly_selected = _confirm_native_memory_sources(opts, new_sources)
        for source in newly_selected:
            try:
                record_consent(source, enabled=True)
            except Exception as exc:  # noqa: BLE001
                print(
                    f'  [external-memory] could not persist consent for {source.path}: {exc}',
                    file=sys.stderr,
                )
        selected.extend(newly_selected)

    if not selected:
        print('  external memory: detected sources were not imported.')
        return

    try:
        report = import_native_memory_sources(opts.project_root, selected)
    except Exception as exc:  # noqa: BLE001
        print(
            f'  [external-memory] import failed ({exc}); continuing.',
            file=sys.stderr,
        )
        return
    print(
        '  external memory import: '
        f'{report.records_imported} new, {report.records_updated} updated, '
        f'{report.records_archived} archived, '
        f'{report.records_pruned} pruned, '
        f'{report.skipped_unchanged} unchanged, '
        f'{report.skipped_tombstoned} tombstoned skip(s).'
    )
    if report.scanner_flagged or report.scanner_unavailable:
        print(
            '  external memory scanner: '
            f'{report.scanner_flagged} flagged, '
            f'{report.scanner_unavailable} admitted unscanned.'
        )
    if report.errors:
        print(
            f'  external memory import: {len(report.errors)} file error(s); '
            'continuing.',
            file=sys.stderr,
        )


def _print_native_memory_sources(sources) -> None:
    print('  external memory detected:')
    for source in sources:
        label = 'Claude Code' if source.kind == 'claude-code' else 'Codex'
        counts = ', '.join(
            f'{name}={count}' for name, count in sorted(source.prefix_counts.items())
        )
        print(f'    {label}: {len(source.files)} file(s) at {source.path}')
        if counts:
            print(f'      {counts}')


def _confirm_native_memory_sources(
    opts: InstallOptions,
    sources,
) -> list:
    if opts.confirm_detected:
        return list(sources)
    if opts.yes:
        if _running_in_ci():
            print(
                '  external memory: CI + --yes detected; not importing newly '
                'detected sources without --confirm-detected.'
            )
            return []
        print(
            '  external memory: --yes accepted newly detected native memories.'
        )
        return list(sources)
    if not sys.stdin.isatty():
        print(
            '  external memory: non-interactive terminal; pass --confirm-detected '
            'to import newly detected native memories.'
        )
        return []
    return _prompt_native_memory_sources(sources)


def _prompt_native_memory_sources(sources) -> list:
    try:
        import questionary
        choices = [
            questionary.Choice(
                title=f'{source.kind}: {len(source.files)} file(s) at {source.path}',
                value=source,
                checked=True,
            )
            for source in sources
        ]
        answer = questionary.checkbox(
            'Import external Claude/Codex memories into Daecore?',
            choices=choices,
        ).ask()
        return list(answer or [])
    except Exception:  # noqa: BLE001
        selected = []
        for source in sources:
            label = f'{source.kind}: {len(source.files)} file(s) at {source.path}'
            try:
                answer = input(f'  Import {label}? [y/N] ').strip().lower()
            except (EOFError, KeyboardInterrupt):
                return selected
            if answer in {'y', 'yes'}:
                selected.append(source)
        return selected


def _running_in_ci() -> bool:
    return any(os.environ.get(name) for name in ('CI', 'GITHUB_ACTIONS', 'GITLAB_CI'))


def _drift_audit(project_root: Path) -> None:
    """Pre-install auto-repair: scrub orphan `_daecore_owned` blocks in
    workspace settings.json + dispatcher entries whose target hook file
    no longer exists. Findings logged to `~/.daecore/install_audit.jsonl`.
    """
    audit_entry: dict = {
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'project_root': str(project_root),
        'scrubbed_settings_blocks': [],
        'scrubbed_dispatcher_lines': [],
        'errors': [],
    }
    try:
        deleted_targets = _orphan_target_filenames(project_root)
        if deleted_targets:
            blocks, lines = _autofix_orphans(project_root, deleted_targets)
            audit_entry['scrubbed_settings_blocks'] = blocks
            audit_entry['scrubbed_dispatcher_lines'] = lines
            if blocks or lines:
                print(f'  [drift-audit] auto-fixed {len(blocks)} settings.json '
                      f'block(s) + {sum(c for _, c in lines)} dispatcher line(s)')
    except Exception as exc:  # noqa: BLE001 — drift-audit is best-effort
        audit_entry['errors'].append(f'{type(exc).__name__}: {exc}')
        print(f'  [drift-audit] aborted: {exc}', file=sys.stderr)

    if (audit_entry['scrubbed_settings_blocks']
            or audit_entry['scrubbed_dispatcher_lines']
            or audit_entry['errors']):
        _append_audit_log(audit_entry)


def _orphan_target_filenames(project_root: Path) -> list[str]:
    """Discover hook-file basenames referenced by sentinel-owned blocks /
    dispatcher entries whose target no longer exists on disk."""
    # Names referenced by a sentinel-bearing settings block are owned by that
    # `_daecore_owned` sentinel — the durable ownership anchor that SURVIVES a
    # hook being retired from the canonical filename list. Names seen only in a
    # chain dispatcher carry no sentinel, so they fall back to the
    # filename-convention heuristic. Anchoring settings-sourced names on the
    # sentinel (rather than the live filename list) is what lets the audit clean
    # up a *retired* hook's orphan block instead of skipping it.
    sentinel_owned: set[str] = set()
    convention_named: set[str] = set()
    settings_path = project_root / '.claude' / 'settings.json'
    if settings_path.is_file():
        try:
            data = json.loads(settings_path.read_text(encoding='utf-8'))
            hooks_section = data.get('hooks')
            if isinstance(hooks_section, dict):
                for entries in hooks_section.values():
                    if not isinstance(entries, list):
                        continue
                    for entry in entries:
                        if not isinstance(entry, dict) or '_daecore_owned' not in entry:
                            continue
                        for cmd in entry.get('hooks', []) or []:
                            if not isinstance(cmd, dict):
                                continue
                            command = str(cmd.get('command', ''))
                            for token in command.split('"'):
                                stem = token.strip().rsplit('/', 1)[-1].rsplit('\\', 1)[-1]
                                if stem.endswith('.js'):
                                    sentinel_owned.add(stem)
        except (OSError, json.JSONDecodeError):
            pass
    chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if chains_dir.is_dir():
        try:
            for dispatcher in chains_dir.glob('*.js'):
                text = dispatcher.read_text(encoding='utf-8', errors='replace')
                for token in text.split("'"):
                    if token.startswith('../') and '/' in token:
                        stem = token.rsplit('/', 1)[-1]
                        if stem:
                            convention_named.add(stem if stem.endswith('.js') else stem + '.js')
        except OSError:
            pass

    # Orphan = referenced but no longer present at project scope.
    # The references audited here are all project-anchored:
    # settings.json uses `${CLAUDE_PROJECT_DIR}/.claude/hooks/...` and
    # chains/*.js uses `../<sub>/<stem>`. A same-named user-scope file
    # at `~/.claude/hooks/<sub>/<name>` does not satisfy these paths.
    from daecore.setup.uninstall import is_daecore_owned_hook

    orphans: list[str] = []
    for name in sentinel_owned | convention_named:
        # Sentinel-owned names need no filename check (the block sentinel proves
        # ownership even for a retired hook); sentinel-less chain refs fall back
        # to the naming-convention heuristic.
        if name not in sentinel_owned and not is_daecore_owned_hook(name):
            continue
        candidates = [
            project_root / '.claude' / 'hooks' / sub / name
            for sub in ('session', 'prompt', 'stop', 'pre')
        ]
        if not any(c.is_file() for c in candidates):
            orphans.append(name)
    return orphans


def _autofix_orphans(
    project_root: Path, orphan_names: list[str],
) -> tuple[list[str], list[tuple[str, int]]]:
    """Delegate scrubbing to the migrate auto-repair helpers.

    Builds synthetic `Path` objects for every known hook subdirectory; the
    paths don't need to exist (they were just deleted, which is the whole
    point of this audit), but exact-path matching still needs the correct
    project-anchored candidates.
    """
    from daecore.setup.auto_repair import (
        scrub_dispatcher_orphan_entries,
        scrub_settings_json_orphan_blocks,
    )
    synth_paths = [
        project_root / '.claude' / 'hooks' / subdir / name
        for name in orphan_names
        for subdir in ('session', 'prompt', 'stop', 'pre')
    ]
    block_count = scrub_settings_json_orphan_blocks(project_root, synth_paths)
    line_count = scrub_dispatcher_orphan_entries(project_root, synth_paths)
    blocks = orphan_names if block_count else []
    lines = [('<aggregate>', line_count)] if line_count else []
    return blocks, lines


def _append_audit_log(entry: dict) -> None:
    """Append `entry` to `~/.daecore/install_audit.jsonl`. Best-effort —
    silent on write failures so audit never blocks install."""
    log_dir = home()
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / 'install_audit.jsonl'
        _rotate_append(log_path, json.dumps(entry) + '\n')
    except OSError:
        pass


def _print_banner(opts: InstallOptions) -> None:
    from daecore import term

    term.header('daecore install', 'bootstrap workspace', stream=sys.stdout)
    rows = [
        ('project root', str(opts.project_root)),
        ('steps', ', '.join(s for s in STEP_NAMES if s not in opts.skip)),
    ]
    if opts.skip:
        rows.append(('skipping', ', '.join(sorted(opts.skip))))
    term.panel('context', rows, stream=sys.stdout)
    # `language:` substring is load-bearing for the default-language disclosure.
    term.step(
        'info',
        'language: English-focused retrieval by default',
        detail='Alibaba-NLP/gte-modernbert-base + daecore/gte-reranker-modernbert · '
               'set a multilingual model config for non-English corpora',
        stream=sys.stdout,
    )
    # Layer 4 injection scanner disclosure.
    # Static disclosure (scanner always ships); the flagged-records warning
    # is elevated to a fail line once the workspace has flagged records.
    flagged = _count_flagged_records()
    if flagged > 0:
        term.step(
            'fail',
            'Layer 4 injection scanner: flagged records',
            detail=f'review canonical memory paths · '
                   f'`daecore install --check-records` ({flagged} flagged)',
            stream=sys.stdout,
        )
    else:
        term.step(
            'ok',
            'Layer 4 injection scanner active',
            detail='no flagged records detected',
            stream=sys.stdout,
        )


def _run_accelerator_preflight(opts: InstallOptions) -> int | None:
    """Ensure a GPU-capable machine does not start a CPU-only cold refresh.

    ONNX Runtime provider wheels share the same import namespace. Once the
    CPU package has been imported in this process, a pip-time provider swap
    cannot be trusted by the later refresh step. When auto-remediation runs,
    the installer restarts itself in a fresh interpreter before indexing.

    Return None to continue the current install, or an exit code when this
    process should stop because it either spawned the restarted install or
    refused an unsafe CPU-only refresh.
    """
    config_path = opts.config_path or (opts.project_root / 'daecore.toml')
    if not config_path.exists():
        return None

    from daecore.doctor.remediation import (
        RemediationContext,
        _remediate_gpu_runtime,
    )
    from daecore.inference.accelerator import (
        accelerator_notice,
        choose_runtime_install,
        detect_accelerator_status,
        format_runtime_install_hint,
    )

    status = detect_accelerator_status()
    notice = accelerator_notice(status)
    if notice:
        print(f'  Accelerator: {notice}')

    plan = choose_runtime_install(status)
    if plan is None:
        return None
    if os.environ.get(_ACCELERATOR_PREFLIGHT_ENV) == '1':
        print(
            '  Accelerator remediation already ran in this install session, '
            'but ONNX Runtime is still CPU-only. Refusing CPU-only refresh. '
            f'{format_runtime_install_hint(plan, python_executable=sys.executable)}',
            file=sys.stderr,
        )
        return 1
    if not _confirm_accelerator_remediation(opts):
        print(
            '  Refusing CPU-only refresh on a GPU-capable machine. Re-run '
            '`daecore install --yes` to install the recommended runtime '
            'automatically, or pass `--skip refresh` if you deliberately want '
            'to wire hosts without indexing yet.',
            file=sys.stderr,
        )
        return 1

    outcome = _remediate_gpu_runtime(
        RemediationContext(project_root=opts.project_root, yes=True),
    )
    if outcome.status != 'fixed':
        print(
            f'  Accelerator remediation did not complete: {outcome.status} — '
            f'{outcome.detail}',
            file=sys.stderr,
        )
        return 1
    print(f'  Accelerator: {outcome.detail}')
    print('  Accelerator runtime changed; restarting install before refresh.')
    return _rerun_install_after_accelerator_fix(opts)


def _confirm_accelerator_remediation(opts: InstallOptions) -> bool:
    if opts.yes:
        return True
    if not sys.stdin.isatty():
        return False
    try:
        answer = input('  Install the recommended GPU runtime now? [y/N] ').strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {'y', 'yes'}


def _rerun_install_after_accelerator_fix(opts: InstallOptions) -> int:
    argv = [sys.executable, '-m', 'daecore', 'install']
    for step in sorted(opts.skip):
        argv.extend(['--skip', step])
    if opts.yes:
        argv.append('--yes')
    if opts.refresh_templates:
        argv.append('--refresh-templates')
    for host in opts.host:
        argv.extend(['--host', host])
    if opts.scope:
        argv.extend(['--scope', opts.scope])
    if opts.allow_editable_runtime:
        argv.append('--allow-editable-runtime')
    if opts.force_virtualized_fs:
        argv.append('--force-virtualized-fs')
    if opts.confirm_detected:
        argv.append('--confirm-detected')
    argv.extend(['--project-root', str(opts.project_root)])
    if opts.config_path:
        argv.extend(['--config', str(opts.config_path)])

    env = os.environ.copy()
    env[_ACCELERATOR_PREFLIGHT_ENV] = '1'
    try:
        completed = subprocess.run(argv, env=env, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f'  Failed to restart install after accelerator remediation: {exc}', file=sys.stderr)
        return 1
    return int(completed.returncode)


def _print_step_header(name: str) -> None:
    from daecore import term

    # A lightweight section marker, not a second banner: the install banner
    # owns the one `◆` header for the whole command (matching the house
    # one-header-per-verb style); each step is a `[name]` section line above
    # its delegated output.
    term.step('info', f'[{name}]', stream=sys.stdout)


def _print_step_skipped(name: str) -> None:
    from daecore import term

    term.step('skip', name, detail='--skip flag', stream=sys.stdout)


def _print_summary(results: list[StepResult]) -> None:
    from daecore import term

    # No second `◆` banner — the install banner owns the only header. A light
    # section marker introduces the consolidated step roll-up; the `✔`/`✗`
    # summary footer below closes the command.
    term.step('info', 'install summary', stream=sys.stdout)
    _status_map = {'ok': 'ok', 'skipped': 'skip', 'failed': 'fail'}
    for r in results:
        term.step(
            _status_map.get(r.status, 'info'),
            r.name,
            detail=(r.note or None),
            stream=sys.stdout,
        )
    failed = [r for r in results if r.status == 'failed']
    if failed:
        term.summary(
            f'{len(failed)} step(s) failed — re-run individual verbs to diagnose',
            ok=False,
            stream=sys.stdout,
        )
    else:
        term.summary(
            'Daecore is wired and ready — try: daecore search "<question>"',
            stream=sys.stdout,
        )


def _run_fs_virtualization_preflight(opts: InstallOptions) -> int | None:
    """Refuse install when Daecore home cannot safely host an active store."""
    verdict = probe_path_safety(home())
    if verdict.status == 'safe':
        return None

    if verdict.status == 'indeterminate':
        print(
            '  Refusing install: could not verify the Daecore home filesystem. '
            f'rule={verdict.rule}; {verdict.detail}; final path: {verdict.final_path}. '
            '--force-virtualized-fs does not override an indeterminate probe. '
            'Move it with `daecore store relocate --to <local path>`.',
            file=sys.stderr,
        )
        return 1

    if not verdict.overridable:
        print(
            '  Refusing install: Daecore home is on a network/cloud-backed or '
            'otherwise hard-refused filesystem. '
            f'rule={verdict.rule}; {verdict.detail}; final path: {verdict.final_path}. '
            'The --force-virtualized-fs override does not apply to '
            'network/cloud-backed locations. Move it with '
            '`daecore store relocate --to <local path>`.',
            file=sys.stderr,
        )
        return 1

    finding = detect_virtualized_path(verdict.final_path)
    if finding is None:
        print(
            '  Refusing install: filesystem probe returned an overridable '
            f'{verdict.rule} verdict without a matching advisory finding. '
            f'{verdict.detail}',
            file=sys.stderr,
        )
        return 1
    if opts.force_virtualized_fs:
        ack_path = write_virtualization_ack(finding)
        print(
            '  virtualized filesystem risk acknowledged: '
            f'{finding.kind}; doctor signal: {ack_path}'
        )
        return None
    print(
        '  Refusing install: Daecore home is under a known virtualized filesystem. '
        f'{finding.detail} Pass --force-virtualized-fs to acknowledge data-integrity '
        f'risk and continue. {finding.action_hint}',
        file=sys.stderr,
    )
    return 1


def _run_init(opts: InstallOptions) -> int:
    """Acknowledge the workspace config; NEVER write a daecore.toml.

    Daecore no longer emits a daecore.toml at install. Indexing is driven by
    pure convention discovery -- the corpus-admission cascade walks the repo,
    admits its knowledge docs, and the registry records the workspace. A
    daecore.toml is now an OPTIONAL power-user override: when present and valid
    it still wins (the indexer loads it first), so this step only has to leave a
    valid one in place and clear a malformed one out of the way.

    Outcomes:
      - valid daecore.toml present -> kept as the power-user override; note it.
      - malformed daecore.toml present -> backed up (renamed) so it stops
        shadowing convention discovery; the operator can recover the original.
        If the rename fails, the malformed file is left in place and the
        indexer's own bad-toml->autodetect fallback handles it on refresh.
      - no daecore.toml -> nothing to do; convention discovery governs.
    """
    import tomllib

    config_path = opts.config_path or (opts.project_root / 'daecore.toml')
    if not config_path.exists():
        print(
            f'  no daecore.toml at {config_path} -- using convention discovery '
            f'(admission cascade); no file written.'
        )
        return 0
    try:
        config_path.read_bytes()  # ensure readable before parse
        tomllib.loads(config_path.read_text(encoding='utf-8'))
        print(
            f'  daecore.toml present at {config_path} -- kept as the power-user '
            f'override; convention discovery is bypassed for this workspace.'
        )
        return 0
    except Exception as exc:
        # Back up the malformed file so it stops shadowing convention discovery
        # (the indexer reads daecore.toml first; a corrupt one would otherwise
        # fall back per-build with a misleading warning). The operator can
        # recover the original from the backup.
        backup = config_path.with_suffix(f'.toml.malformed.{int(time.time())}')
        try:
            config_path.rename(backup)
            print(
                f'  WARN: daecore.toml at {config_path} exists but is malformed'
                f' ({type(exc).__name__}: {exc}); renamed to {backup.name}.'
                f' Convention discovery (admission cascade) now governs this'
                f' workspace; no daecore.toml was written.'
            )
        except OSError as rename_err:
            print(
                f'  WARN: daecore.toml at {config_path} exists but is malformed'
                f' ({type(exc).__name__}: {exc}); could not rename'
                f' ({rename_err}). Left in place; the indexer will fall back to'
                f' convention discovery on refresh.'
            )
        return 0


def _run_warm(opts: InstallOptions) -> int:
    """Pre-fetch embedder + reranker bundles into the local cache."""
    from daecore import cli as topcli
    warm_args = argparse.Namespace(config=str(opts.config_path) if opts.config_path else None)
    return _safe_call(
        topcli.cmd_warm,
        warm_args,
        required_attrs=_CMD_WARM_REQUIRED_ATTRS,
    )


def _run_setup(opts: InstallOptions) -> int:
    """Wire host adapters by delegating to `daecore.setup.cli.main`."""
    from daecore.setup.cli import main as setup_main
    argv: list[str] = ['--yes' if opts.yes else None]
    argv = [a for a in argv if a is not None]
    if opts.refresh_templates:
        argv.append('--refresh-templates')
    if opts.scope:
        argv.extend(['--scope', opts.scope])
    if opts.allow_editable_runtime:
        argv.append('--allow-editable-runtime')
    for host in opts.host:
        argv.extend(['--host', host])
    argv.extend(['--project-root', str(opts.project_root)])
    if opts.config_path:
        argv.extend(['--config', str(opts.config_path)])
    return setup_main(argv)


def _confirm_absorb_workspace(opts: InstallOptions, root: Path) -> bool:
    """Trust gate for the install-time workspace intake.

    `install` is the one place absorb is auto-driven, so it asks first. Mirrors
    `_confirm_native_memory_sources`' resolution order: `--yes` auto-confirms
    (CI-friendly), a non-interactive terminal without `--yes` skips with a
    printed hint (never hangs on dead stdin), and a TTY prompts.
    """
    prompt = f'  Trust and index this workspace ({root})? [y/N] '
    if opts.yes:
        print(f'  install: --yes accepted; absorbing this workspace ({root}).')
        return True
    if not sys.stdin.isatty():
        print(
            '  install: non-interactive terminal; pass --yes to absorb and '
            'index this workspace, or run `daecore absorb` later.'
        )
        return False
    try:
        answer = input(prompt).strip().lower()
    except (EOFError, KeyboardInterrupt):
        return False
    return answer in {'y', 'yes'}


def _run_absorb(opts: InstallOptions) -> int:
    """Confirm-gated intake of the current workspace as registered workspace #1.

    Registers the project root in the global registry so the subsequent refresh
    step rebuilds its index. Registration alone is performed here (the
    lightweight, idempotent registry write) — the actual index build is the
    refresh step's job, so we never build twice. A declined or skipped confirm
    leaves the registry untouched; `_run_refresh` then skips gracefully.

    When no daecore.toml is present the same autodetect path that `cmd_absorb`
    uses runs: the admission cascade classifies the workspace via convention
    discovery, and the workspace is registered with sources_origin='autodetect'
    when at least one file is admitted. Convention-only workspaces (no toml) are
    the canonical default and must not be silently skipped.
    """
    config_path = opts.config_path or (opts.project_root / 'daecore.toml')
    root = opts.project_root

    if config_path.exists():
        # Parity with `cmd_absorb`: a daecore.toml whose [[sources]] resolve to
        # zero files must not register a dead workspace — it would build a 0-chunk
        # global index the EmptyRebuildError guard cannot catch on a fresh N=1
        # install. Gate on resolved files (the same expand_paths the build uses)
        # before prompting.
        from daecore.config import load_config
        from daecore.retrieval.indexer import _collect_source_files
        try:
            _cfg = load_config(config_path, repo_root=root)
            _n_resolved = len(_collect_source_files(_cfg)) if _cfg.sources else 0
        except Exception as e:  # noqa: BLE001
            print(f'  daecore.toml is present but invalid ({e}) -- skipping workspace intake.')
            return 0
        if _n_resolved == 0:
            print('  daecore.toml resolves to no indexable files -- skipping workspace intake.')
            return 0
    else:
        # No daecore.toml: mirror `cmd_absorb`'s convention-discovery gate.
        # Stage-1 of the admission cascade (embed_fn=None) is a cheap admit/reject
        # count — the full build re-runs the cascade with the embedder. When
        # nothing is admitted the workspace has no indexable content; skip without
        # error rather than registering an empty entry.
        from daecore.admission import classify_workspace
        try:
            report = classify_workspace(root, embed_fn=None)
            indexable = len(report.admitted) > 0
        except Exception as e:  # noqa: BLE001
            print(f'  convention discovery failed ({e}) -- skipping workspace intake.')
            return 0
        if not indexable:
            print('  no indexable docs found via convention discovery -- skipping workspace intake.')
            return 0

    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import (
        WorkspaceEntry,
        load_registry,
        register_workspace,
    )

    root = opts.project_root
    ident = identify_workspace(root)

    # Idempotent: an already-registered workspace needs no re-prompt and no
    # re-write (re-running install must not nag).
    existing = load_registry()
    if existing is not None and existing.get(ident.workspace_id) is not None:
        print(f'  workspace already registered ({ident.display_name}) -- skipping intake.')
        return 0

    if not _confirm_absorb_workspace(opts, root):
        print('  workspace not absorbed -- refresh will be skipped.')
        return 0

    register_workspace(
        WorkspaceEntry(
            workspace_id=ident.workspace_id,
            display_name=ident.display_name,
            root_path=ident.root_path,
            git_remote=ident.git_remote,
            sources_origin=('toml' if config_path.exists() else 'autodetect'),
            added_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        )
    )
    print(f'  registered workspace: {ident.workspace_id} ({ident.display_name})')
    return 0


def _run_refresh(opts: InstallOptions) -> int:
    """Index the corpus via a global rebuild of all registered workspaces.

    Works for both toml-configured and convention-only (no daecore.toml)
    workspaces: when no toml is present, config=None lets load_config resolve
    to global/registry mode rather than raising on a missing explicit path.
    """
    config_path = opts.config_path or (opts.project_root / 'daecore.toml')
    # The refresh step rebuilds the registered workspaces' shared index
    # (--rebuild-global). When the absorb step did not register a workspace —
    # the operator declined the trust prompt, or a non-interactive install
    # without --yes skipped it — the registry is empty and the rebuild gate would
    # reject. That is not an install FAILURE: the workspace was simply not
    # intaken. Skip gracefully and point the operator at `daecore absorb`.
    from daecore.workspace.registry import load_registry
    registry = load_registry()
    if registry is None or not registry.workspaces:
        print(
            '  no workspace registered (absorb declined or skipped) -- '
            'skipping refresh. Run `daecore absorb` to index this workspace.'
        )
        return 0
    from daecore import cli as topcli
    # cmd_refresh signature: needs full / dry_run / verbose / config attrs.
    # Pass config=None when no daecore.toml exists: load_config treats an
    # explicit-but-missing path as a hard error, but None safely resolves to
    # global/registry mode — the correct behaviour for convention-only workspaces.
    refresh_args = argparse.Namespace(
        full=False,
        dry_run=False,
        verbose=False,
        config=str(config_path) if config_path.exists() else None,
        delta=False,
        sources=None,
        # Bypasses the per-workspace cwd gate; rebuild targets all registered
        # workspaces via the shared global index, not only the cwd workspace.
        rebuild_global=True,
    )
    return _safe_call(
        topcli.cmd_refresh,
        refresh_args,
        required_attrs=_CMD_REFRESH_REQUIRED_ATTRS,
    )


def _run_doctor(opts: InstallOptions) -> int:
    """Final health check — non-zero exit propagates."""
    from daecore import cli as topcli
    doctor_args = argparse.Namespace(
        json=False,
        config=str(opts.config_path) if opts.config_path else None,
    )
    return _safe_call(
        topcli.cmd_doctor,
        doctor_args,
        required_attrs=_CMD_DOCTOR_REQUIRED_ATTRS,
    )


def _safe_call(fn, ns, *, required_attrs: tuple[str, ...] = ()) -> int:
    """Coerce non-int return values to 0/1 so the orchestrator stays uniform.

    Strict policy:
    - missing required Namespace attrs -> 1 + warn on stderr
    - None  -> 0  (idiomatic "no explicit return == success")
    - int   -> int as-is
    - other -> 1 + warn on stderr (treat unexpected return as failure)
    """
    missing = [name for name in required_attrs if not hasattr(ns, name)]
    if missing:
        print(
            f"  WARN: step {getattr(fn, '__name__', fn)!r} received incomplete "
            f"argparse namespace; missing {missing!r}; treating as failure",
            file=sys.stderr,
        )
        return 1
    try:
        rc = fn(ns)
    except AttributeError as exc:
        print(
            f"  WARN: step {getattr(fn, '__name__', fn)!r} raised AttributeError "
            f"from argparse namespace shape: {exc}; treating as failure",
            file=sys.stderr,
        )
        return 1
    if rc is None:
        return 0
    if isinstance(rc, int) and not isinstance(rc, bool):
        return rc
    print(
        f"  WARN: step {getattr(fn, '__name__', fn)!r} returned unexpected "
        f"type {type(rc).__name__!r}: {rc!r}; treating as failure",
        file=sys.stderr,
    )
    return 1


_STEP_RUNNERS = {
    'init': _run_init,
    'warm': _run_warm,
    'setup': _run_setup,
    'absorb': _run_absorb,
    'refresh': _run_refresh,
    'doctor': _run_doctor,
}
