"""Setup-layer template and schema drift doctor checks."""

from __future__ import annotations

from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding, _store_presence
from daecore.doctor.setup_drift import HOOK_TARGETS, collect_setup_sentinel_issues
from daecore.doctor.signals import EncStoreFailure
from daecore.paths import home

# === Setup-layer drift checks (read-only) ===
#
# These four checks surface drift between the canonical Daecore setup
# templates and what is actually installed on the consumer's machine.
# Each returns a :class:`DoctorFinding` consumed by the orchestrator.
# Remediations are wired through :mod:`daecore.doctor.remediation`.
#
# Status semantics:
#   OK   — no drift
#   WARN — drift detected, manual intervention suggested
#   FAIL — drift detected AND state is operationally broken (e.g.,
#          memory store from a newer Daecore version than this runtime
#          can read)
#   SKIP — check is not applicable (e.g., memory store absent)


def _check_setup_split_scope(project_root: Path) -> DoctorFinding:
    """WARN when a chain dispatcher references daecore hooks that live user-scope.

    A project's ``.claude/hooks/chains/*`` dispatcher references hook
    files by name. If the user installed daecore user-scope (default)
    AND a dispatcher entry still names a project-scope daecore hook,
    the dispatcher won't find it — "everything says installed, nothing
    fires." Detect that exact mismatch (not merely the directory layout)
    so the WARN clears once the operator scrubs stale dispatcher refs.
    """
    user_hooks_dir = Path.home() / '.claude' / 'hooks'
    user_hooks_present = any(
        (user_hooks_dir / target.subdir / target.filename).exists()
        for target in HOOK_TARGETS
    )
    project_chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if not (user_hooks_present and project_chains_dir.is_dir()):
        return DoctorFinding('setup-split-scope', 'OK', 'no scope mismatch detected')

    # Hook stems without `.js` so the search matches both `'../sub/name'`
    # and `'../sub/name.js'` dispatcher import patterns.  Map stem → sub so
    # the predicate can verify the dispatcher reference would actually fail
    # to resolve (project-scope hook file absent) before flagging — a
    # dispatcher reference with a working project-scope file in place is a
    # dual-install, not a split-scope mismatch.
    hook_stem_to_sub = {
        target.filename.removesuffix('.js'): target.subdir for target in HOOK_TARGETS
    }
    stale_targets: list[str] = []
    try:
        dispatcher_files = sorted(project_chains_dir.glob('*.js'))
    except OSError:
        dispatcher_files = []
    for dispatcher in dispatcher_files:
        try:
            text = dispatcher.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        for stem, sub in hook_stem_to_sub.items():
            if stem not in text:
                continue
            project_hook = project_root / '.claude' / 'hooks' / sub / f'{stem}.js'
            if project_hook.exists():
                continue  # dispatcher reference resolves at project-scope
            stale_targets.append(f'{dispatcher.name} -> {stem}')
            break  # one stale reference per dispatcher is enough to flag

    if stale_targets:
        sample = ', '.join(stale_targets[:3])
        return DoctorFinding(
            'setup-split-scope', 'WARN',
            f'user-scope daecore hooks at {user_hooks_dir} but project chain '
            f'dispatcher still references project-scope paths ({sample}). '
            f'Remove stale dispatcher refs before relying on user-scope hooks, '
            f'or `daecore setup --scope project` to keep hooks project-scope '
            f'so the dispatcher reaches them.',
        )
    return DoctorFinding('setup-split-scope', 'OK', 'no scope mismatch detected')


def _check_setup_sentinel_orphans(project_root: Path) -> DoctorFinding:
    """WARN per Daecore-owned target file that lacks the ``_daecore_owned`` sentinel.

    A sentinel-missing file at an install target path is a silent-fail
    surface: the install engine has no way to detect such a file needs
    upgrading because it cannot recognise it as Daecore-owned. Scan
    both user-scope and project-scope install targets across pre- and
    post-rename naming.
    """
    issues = collect_setup_sentinel_issues(project_root)
    if not issues:
        return DoctorFinding('setup-sentinel-orphans', 'OK', 'no orphan hook files')
    rel = ', '.join(f'{issue.path}: {issue.detail}' for issue in issues[:3])
    suffix = f' (+{len(issues) - 3} more)' if len(issues) > 3 else ''
    return DoctorFinding(
        'setup-sentinel-orphans', 'WARN',
        f'{len(issues)} hook file(s) have invalid Daecore sentinel state: '
        f'{rel}{suffix}. Back up + delete or repair, then re-run `daecore setup` '
        f'(``--fix`` will automate this).',
    )


def _check_setup_context_binding(project_root: Path) -> DoctorFinding:
    """Verify the installed V3 SessionStart hook reaches validated receipts."""

    from daecore.agent_use.binding import read_receipts

    hook_candidates = {
        'claude-code': (
            Path.home() / '.claude' / 'hooks' / 'session'
            / 'session-daecore-first-banner.js',
            project_root / '.claude' / 'hooks' / 'session'
            / 'session-daecore-first-banner.js',
        ),
        'codex-cli': (
            Path.home() / '.codex' / 'hooks' / 'daecore-context-bind.js',
        ),
        'cursor-agent': (
            Path.home() / '.cursor' / 'hooks' / 'daecore-context-bind.js',
            project_root / '.cursor' / 'hooks' / 'daecore-context-bind.js',
        ),
    }
    installed: dict[str, Path] = {}
    for adapter, candidates in hook_candidates.items():
        target = next((path for path in candidates if path.is_file()), None)
        if target is not None:
            installed[adapter] = target
    if not installed:
        return DoctorFinding(
            'setup-context-binding',
            'SKIP',
            'no AgentUse V3 context-binding hook is installed',
        )

    stale: list[str] = []
    for adapter, path in installed.items():
        try:
            text = path.read_text(encoding='utf-8')
        except OSError as exc:
            return DoctorFinding(
                'setup-context-binding',
                'WARN',
                f'could not inspect {adapter} context-binding hook: {exc}',
            )
        if "['_context-bind']" not in text:
            stale.append(adapter)
    if stale:
        return DoctorFinding(
            'setup-context-binding',
            'WARN',
            'installed SessionStart hook does not invoke the AgentUse V3 '
            f'context-binding bridge for: {", ".join(sorted(stale))}. '
            'Run `daecore setup --refresh-templates`.',
        )

    receipts_path = home() / 'conversation-receipts.jsonl'
    try:
        receipts = read_receipts(receipts_path)
    except Exception as exc:  # noqa: BLE001 - malformed state must become a finding
        return DoctorFinding(
            'setup-context-binding',
            'WARN',
            f'conversation receipt state is not valid: {type(exc).__name__}: {exc}',
        )
    if not receipts:
        return DoctorFinding(
            'setup-context-binding',
            'WARN',
            f'V3 hooks are installed but {receipts_path} has no validated receipts. '
            'Start a fresh host session after running `daecore setup`.',
        )

    by_host: dict[str, list] = {}
    for receipt in receipts:
        by_host.setdefault(receipt.host_adapter_id, []).append(receipt)
    missing = sorted(set(installed) - set(by_host))
    if missing:
        return DoctorFinding(
            'setup-context-binding',
            'WARN',
            'no validated conversation receipt exists for installed host(s): '
            f'{", ".join(missing)}. Start each host in a fresh session.',
        )

    latest = [by_host[adapter][-1] for adapter in sorted(installed)]
    unhanded = [
        receipt.host_adapter_id
        for receipt in latest
        if receipt.last_handoff_status != 'handed_off'
    ]
    degraded = [
        receipt.host_adapter_id
        for receipt in latest
        if receipt.status == 'degraded' or receipt.degradation_codes
    ]
    if unhanded or degraded:
        details: list[str] = []
        if unhanded:
            details.append(f'no successful latest handoff: {", ".join(unhanded)}')
        if degraded:
            details.append(f'latest receipt degraded: {", ".join(degraded)}')
        return DoctorFinding(
            'setup-context-binding',
            'WARN',
            '; '.join(details) + '. Re-run setup and start a fresh session.',
        )

    return DoctorFinding(
        'setup-context-binding',
        'OK',
        f'{len(receipts)} validated conversation receipt(s); latest handoff '
        f'succeeded for {len(installed)} installed host(s)',
    )


def _ecs_schema_version_probe(home_root: Path) -> DoctorFinding | None:
    """Probe ``encrypted_schema_version`` on every ``<home>/projects/*/store.enc``.

    Returns:
      - ``None`` when ECS is active but no encrypted stores exist yet
        (the caller falls through to the JSONL probe).
      - A ``SKIP`` finding when the keystore returns a weaker tier than
        needed to derive per-project keys (conservative: never let an
        unreachable keystore manifest as a drift WARN).
      - A ``WARN`` finding when one or more stores carry a version that
        differs from the runtime constant.
      - An ``OK`` finding when every encrypted store matches.
    """
    projects_dir = home_root / 'projects'
    if not projects_dir.exists():
        return None
    enc_stores = sorted(
        p / 'store.enc'
        for p in projects_dir.iterdir()
        if p.is_dir() and (p / 'store.enc').exists()
    )
    if not enc_stores:
        return None
    try:
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.keys import derive_project_key
        from daecore.storage.encrypted import (
            EncryptedDbUnavailable,
            open_encrypted_db,
        )
        from daecore.storage.encrypted_schema import ENCRYPTED_SCHEMA_VERSION
        from daecore.storage.fs_safety import StoreFsUnsafeError
    except ImportError as exc:
        return DoctorFinding(
            'setup-schema-version', 'SKIP',
            f'encrypted-store dependency unavailable: {exc}',
        )
    try:
        verdict = _keystore.resolve_key(
            config=None,
            encryption_required=False,
            create=False,
            existing_store=True,
        )
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'setup-schema-version', 'SKIP',
            f'cannot resolve master key for ECS schema probe: {exc}',
        )
    # Conservative: same rule as page-checksum-mismatch — weaker tier or
    # missing key means the right per-project key cannot be derived, so
    # the probe is skipped rather than spuriously WARN'd.
    if (
        verdict.key is None
        or verdict.backend is _keystore.KeystoreBackend.MACHINE_DERIVED
        or verdict.backend is _keystore.KeystoreBackend.UNAVAILABLE
    ):
        return DoctorFinding(
            'setup-schema-version', 'SKIP',
            'ECS schema-version probe skipped: keystore returned weaker '
            'tier than required to derive per-project key',
        )
    master_key = verdict.key
    drift: list[tuple[str, str]] = []  # (project_id, found_version)
    probe_errors: list[str] = []
    for store_path in enc_stores:
        project_id = store_path.parent.name
        try:
            project_key = derive_project_key(master_key, project_id)
            conn = open_encrypted_db(
                store_path,
                project_key,
                mode='recovery-ro',
            )
        except (
            EncryptedDbUnavailable,
            StoreFsUnsafeError,
            ValueError,
            TypeError,
        ) as exc:
            probe_errors.append(f'{project_id} ({type(exc).__name__})')
            continue
        try:
            row = conn.execute(
                "SELECT value FROM daecore_meta WHERE key='encrypted_schema_version'",
            ).fetchone()
        except Exception as exc:  # noqa: BLE001 — table might be missing
            probe_errors.append(f'{project_id} (meta read raised {type(exc).__name__})')
            row = None
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001
                pass
        if row is None:
            # Pre-meta-table store; treat as drift only when there is no
            # row, since the runtime always stamps the row on open.
            drift.append((project_id, 'missing'))
            continue
        # sqlcipher3 rows index either by name or by position; normalize.
        found_raw = row[0] if not hasattr(row, 'keys') else row['value']
        if str(found_raw) != str(ENCRYPTED_SCHEMA_VERSION):
            drift.append((project_id, str(found_raw)))
    if drift:
        affected_ids = tuple(pid for pid, _v in drift)
        first = '; '.join(f'{p}={v}' for p, v in drift[:3])
        return DoctorFinding(
            'setup-schema-version', 'WARN',
            f'{len(drift)} encrypted store(s) report encrypted_schema_version '
            f'!= {ENCRYPTED_SCHEMA_VERSION}: {first}'
            f'{" (+more)" if len(drift) > 3 else ""}. Setup will not convert '
            'a non-current store; restore a current-schema backup or run the '
            'runtime that owns the stored schema.',
            payload=EncStoreFailure(
                failure_mode='ecs_schema_version_drift',
                project_id=affected_ids[0] if len(affected_ids) == 1 else None,
                affected_projects=affected_ids,
                detail=(
                    f'runtime ENCRYPTED_SCHEMA_VERSION={ENCRYPTED_SCHEMA_VERSION}; '
                    f'drifting: {first}'
                ),
            ),
        )
    if probe_errors:
        return DoctorFinding(
            'setup-schema-version', 'WARN',
            f'{len(probe_errors)} encrypted store(s) could not be probed for '
            f'encrypted_schema_version: {", ".join(probe_errors[:5])}',
        )
    return DoctorFinding(
        'setup-schema-version', 'OK',
        f'{len(enc_stores)} encrypted store(s) at '
        f'encrypted_schema_version={ENCRYPTED_SCHEMA_VERSION}',
    )


def _check_setup_schema_version(config) -> DoctorFinding:
    """Report encrypted-store schema drift from the current runtime.

    This is the read-only counterpart to install's encrypted-store probe.
    Ordinary runtime and install paths never convert a non-current store.

    The canonical store is ``<home>/projects/default/store.enc``. Enumerate it and
    compare its ``daecore_meta.encrypted_schema_version`` row against the
    runtime's ``ENCRYPTED_SCHEMA_VERSION`` constant. Drift is surfaced as
    WARN (either direction — newer-than-runtime or stale-on-disk) with
    the affected store identity in the payload so remediation can scope its action.
    """
    home_root = home()
    finding = _ecs_schema_version_probe(home_root)
    if finding is not None:
        return finding
    return DoctorFinding('setup-schema-version', 'SKIP', 'no memory store on disk')


def _check_bi_temporal_skew(config) -> DoctorFinding:
    """Surface ``bi_temporal_skew_detected`` when a restored record predates observation.

    Engine.remember() flags the CREATED-event metadata with
    ``bi_temporal_skew_detected = True`` whenever a caller-supplied
    ``valid_at`` is earlier than the locally resolved ``observed_at``
    (the multi-axis schema clock-skew rule). Cross-machine snapshot restores are the common
    cause: the source's wall clock differs from the local clock, so the
    durable source-truth ``valid_at`` predates this machine's
    ``observed_at`` ledger. The condition is operator-review-only — the
    paired ``REMEDIATION_REGISTRY`` entry classifies it as UNFIXABLE
    because only a human can decide whether the imported timestamps are
    correct.

    The check key uses snake_case (``bi_temporal_skew_detected``) to
    mirror the schema signal identifier rather than the doctor-side
    kebab-case naming convention; the matching ``REMEDIATION_REGISTRY``
    key already follows the same convention.
    """
    # Pure path probe BEFORE construction — MemoryStore lazily provisions a
    # missing store, and doctor must diagnose, not provision. A probe error
    # skips naming the failure (memory-store owns the FAIL for it).
    presence, presence_err = _store_presence(config)
    if presence == 'error':
        return DoctorFinding(
            'bi_temporal_skew_detected', 'SKIP',
            f'store presence could not be determined ({presence_err}); '
            'see the memory-store finding',
        )
    if presence == 'absent':
        return DoctorFinding(
            'bi_temporal_skew_detected', 'SKIP',
            'no memory store on disk -- nothing to check',
        )
    try:
        from daecore.memory.store import MemoryStore
        store = MemoryStore(config)
    except Exception as exc:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding(
            'bi_temporal_skew_detected', 'SKIP',
            f'memory store unavailable: {type(exc).__name__}: {exc}',
        )

    from daecore.doctor.remediation import has_bi_temporal_skew_detected

    if has_bi_temporal_skew_detected(store):
        return DoctorFinding(
            'bi_temporal_skew_detected', 'WARN',
            'Source-provided valid_at predates local observed_at on one or '
            'more records; cross-machine restore likely. Operator review '
            'recommended — verify the imported timestamps are correct.',
        )
    return DoctorFinding(
        'bi_temporal_skew_detected', 'OK',
        'no bi-temporal skew detected on restored records',
    )


def _check_setup_template_drift(project_root: Path) -> DoctorFinding:
    """WARN when installed host files differ from the current templates.

    Uses the same plan engine and host-resolution logic as
    ``daecore setup --check`` so the two surfaces agree: every adapter is
    planned read-only, then only hosts with Daecore-owned artifacts remain in
    scope. Mere host detection does not imply selection or ownership. The same
    stale-action set (CREATE, STALE_REFRESH, MERGE_SECTION, MERGE_KEYS,
    CUSTOMIZED) then determines drift within an owned host.

    Advisory-only (no --fix) because ``--refresh-templates`` may prompt
    for CUSTOMIZED files and is safer driven interactively.
    """
    # Lazy imports avoid a circular dependency at module load time
    # (doctor -> setup is a layering inversion that is safe when deferred).
    try:
        from daecore import _version
        from daecore.setup.cli import HOST_NAMES, _owned_hosts_from_plans
        from daecore.setup.config import load_setup_config
        from daecore.setup.detection import detect_all
        from daecore.setup.merge import MergeAction
        from daecore.setup.plan import build_plan
        from daecore.setup.render import build_render_params
    except Exception as exc:  # noqa: BLE001 -- import failure -> SKIP, not crash
        return DoctorFinding(
            'setup-template-drift', 'SKIP',
            f'setup layer not importable ({type(exc).__name__}: {exc}); skipping drift check',
        )

    _STALE_ACTIONS = frozenset({
        MergeAction.CREATE,
        MergeAction.STALE_REFRESH,
        MergeAction.MERGE_SECTION,
        MergeAction.MERGE_KEYS,
        MergeAction.CUSTOMIZED,
    })

    try:
        setup_config = load_setup_config(None)
        signals = detect_all(project_root)
        # Mirror ``setup --check`` exactly: inspect every adapter without
        # mutating, then derive host scope from frozen merge actions. Detection
        # proves only that a host is available; it is not consent or ownership.
        enabled: dict[str, bool] = dict.fromkeys(HOST_NAMES, True)
        # Mirror the bake rule: only a real, existing daecore.toml is baked
        # into the rendered config; a convention-only workspace has none, and an
        # empty value is tolerated by templates + loader. This keeps the drift
        # render consistent with what `setup` actually writes.
        _toml = (project_root / 'daecore.toml').resolve()
        render_params = build_render_params(
            daecore_version=_version.__version__,
            daemon_port=setup_config.daemon_port,
            daemon_bind_host=setup_config.daemon_bind_host,
            config_path=str(_toml) if _toml.exists() else '',
            codex_approval_mode=setup_config.codex_approval_mode,
        )
        plans = build_plan(
            signals=signals,
            enabled_hosts=enabled,
            setup_config=setup_config,
            render_params=render_params,
            project_root=project_root,
            agents_md_strategy='prefer-plural',
        )
        owned_hosts = _owned_hosts_from_plans(plans)
        for host_plan in plans:
            if host_plan.host not in owned_hosts:
                host_plan.enabled = False
                host_plan.skip_reason = 'no Daecore-owned host artifact found'
    except Exception as exc:  # noqa: BLE001 -- plan error -> WARN, not crash
        return DoctorFinding(
            'setup-template-drift', 'WARN',
            f'could not compute setup plan ({type(exc).__name__}: {exc}); '
            'run `daecore setup --check` manually to verify template state',
        )

    stale: list[str] = []
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action not in _STALE_ACTIONS:
                continue
            # Claude Code owns and continuously rewrites ~/.claude.json (it holds the
            # user-scope MCP entry). Its re-serialization re-drifts the daecore region's
            # content hash even when the entry is present and correct, so a CUSTOMIZED
            # (hash-only) drift there is cosmetic and never clears — skip it. A missing
            # or template-version-stale entry (CREATE / MERGE_KEYS / STALE_REFRESH) is
            # still real and surfaces normally.
            if (
                host_plan.host == 'claude'
                and item.target_path.name == '.claude.json'
                and action == MergeAction.CUSTOMIZED
            ):
                continue
            # Record the host + a short path so the operator knows
            # which file needs attention without a wall of text.
            try:
                rel = item.target_path.relative_to(Path.home())
                label = f'~/{rel}'
            except ValueError:
                try:
                    label = str(item.target_path.relative_to(Path.cwd()))
                except ValueError:
                    label = str(item.target_path)
            stale.append(f'[{host_plan.host}] {label}')

    if not stale:
        return DoctorFinding(
            'setup-template-drift', 'OK',
            'all installed host templates are current',
        )

    sample = ', '.join(stale[:5])
    suffix = f' (+{len(stale) - 5} more)' if len(stale) > 5 else ''
    return DoctorFinding(
        'setup-template-drift', 'WARN',
        f'{len(stale)} host file(s) differ from the current templates: '
        f'{sample}{suffix}. '
        'Run `daecore setup --refresh-templates` to update.',
    )


def _windows_path_remediation(bin_dir: str) -> str:
    """Registry-direct PATH persistence — deliberately NOT `pipx ensurepath`,
    which no-ops whenever the directory is already on the SESSION path."""
    return (
        f"Run in any current PowerShell, then open a NEW terminal: "
        f"$add = '{bin_dir}'; "
        f"$entries = ([Environment]::GetEnvironmentVariable('Path','User') "
        f"-split ';') | Where-Object {{ $_ }}; "
        f"if ($add -notin $entries) {{ "
        f"[Environment]::SetEnvironmentVariable('Path', "
        f"(($entries + $add) -join ';'), 'User') }}"
    )


def _persisted_windows_path_entries() -> set[str] | None:
    """User+machine PATH as PERSISTED in the registry (lowercased,
    %var%-expanded). None off-Windows or when the registry is unreadable.

    `shutil.which` consults only the SESSION PATH, which lies in exactly
    the failing case: an install script that prepends the bin dir
    in-session makes `pipx ensurepath` no-op ("already in PATH") without
    persisting anything — the running session works, and every FRESH
    shell reports "daecore is not recognized".
    """
    import os
    import sys

    if sys.platform != 'win32':
        return None
    try:
        import winreg
    except ImportError:
        return None
    entries: set[str] = set()
    for root, subkey in (
        (winreg.HKEY_CURRENT_USER, 'Environment'),
        (
            winreg.HKEY_LOCAL_MACHINE,
            r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment',
        ),
    ):
        try:
            with winreg.OpenKey(root, subkey) as key:
                value, _kind = winreg.QueryValueEx(key, 'Path')
        except OSError:
            continue
        for part in str(value).split(';'):
            part = os.path.expandvars(part).strip().rstrip('\\').lower()
            if part:
                entries.add(part)
    return entries or None


def _shim_predates_redirect_entry(shim: Path) -> bool | None:
    """Best-effort: does the on-PATH ``daecore`` still embed the pre-redirect entry?

    Console-script launchers carry their entry import as readable text — POSIX
    scripts are plain text and the pip Windows launcher appends its generated
    shim uncompressed — so a byte scan distinguishes the redirect stub
    (``_daecore_entry``) from the legacy direct entry (``daecore.cli``). On
    Windows the pipx bin dir holds COPIES refreshed only by pipx-level
    operations: a raw ``pip install`` into the venv regenerates
    ``Scripts/daecore.exe`` but leaves the PATH copy embedding the old entry,
    which then bypasses ``runtime/current`` forever. POSIX pipx typically
    symlinks the bin entry, so the scan reads the current script there and
    simply never fires. Returns True for a confirmed legacy shim,
    False for the stub, None when unreadable or neither marker is visible
    (an opaque launcher — stay silent rather than guess).
    """
    try:
        data = shim.read_bytes()[:4_000_000]
    except OSError:
        return None
    if b'_daecore_entry' in data:
        return False
    if b'daecore.cli' in data:
        return True
    return None


def _check_daecore_on_path() -> DoctorFinding:
    """Verify the `daecore` shim is invokable from a FRESH shell — and, when it
    is, that it still carries the runtime-redirect entry point (a stale pipx
    bin copy resolves and runs fine but silently pins the CLI to its install
    venv; see ``_shim_predates_redirect_entry``).

    Two distinct PATH failure shapes both end in "term 'daecore' is not
    recognized" for the operator:

    - Shim on disk but absent from the session PATH: the classic pipx
      ensurepath degradation (e.g. a space in the Windows profile path
      makes pipx warn and skip the PATH step).
    - Shim resolvable in THIS session but its directory never persisted
      to the user/machine PATH: an installer that prepends the dir
      in-session makes ``pipx ensurepath`` no-op as "already in PATH",
      so the current session works and only fresh shells break.

    Custom ``PIPX_BIN_DIR`` locations are honored when probing the disk.
    """
    import os
    import shutil
    import sys

    # The registry and shim probes resolve through the checks package at call
    # time; tests patch `checks._persisted_windows_path_entries` and
    # `checks._shim_predates_redirect_entry` to script PATH states.
    from daecore.doctor import checks as _pkg

    found = shutil.which('daecore')
    if found:
        bin_dir = str(Path(found).parent)
        persisted = _pkg._persisted_windows_path_entries()
        if persisted is not None and bin_dir.rstrip('\\').lower() not in persisted:
            return DoctorFinding(
                'daecore-on-path',
                'WARN',
                f'daecore resolves at {found} in THIS session, but {bin_dir} '
                f'is not on the persisted user/machine PATH — a fresh shell '
                f'will report "daecore is not recognized". '
                f'{_windows_path_remediation(bin_dir)}',
            )
        if _pkg._shim_predates_redirect_entry(Path(found)):
            return DoctorFinding(
                'daecore-on-path',
                'WARN',
                f'daecore at {found} predates the runtime-redirect entry — it always '
                f'runs its original install venv and never follows runtime/current, '
                f'so updates flip the pointer while this command keeps executing the '
                f'old code. Run `pipx install --force daecore` (or your original '
                f'install spec) once to refresh it.',
            )
        return DoctorFinding('daecore-on-path', 'OK', f'daecore shim on PATH at {found}')

    # Shim absent from session PATH. Where should it be?
    home = Path.home()
    exe_name = 'daecore.exe' if sys.platform == 'win32' else 'daecore'
    candidates = []
    pipx_bin = os.environ.get('PIPX_BIN_DIR')
    if pipx_bin:
        candidates.append(Path(pipx_bin) / exe_name)
    if sys.platform == 'win32':
        candidates += [
            home / '.local' / 'bin' / 'daecore.exe',
            home / 'AppData' / 'Roaming' / 'Python' / 'Scripts' / 'daecore.exe',
        ]
    else:
        candidates.append(home / '.local' / 'bin' / 'daecore')

    on_disk = next((p for p in candidates if p.exists()), None)
    if on_disk is None:
        return DoctorFinding(
            'daecore-on-path',
            'SKIP',
            'daecore shim not found in any expected pipx bin location; '
            'CLI may not have been installed via pipx.',
        )

    bin_dir = str(on_disk.parent)
    persisted = _pkg._persisted_windows_path_entries()
    if persisted is not None and bin_dir.rstrip('\\').lower() in persisted:
        return DoctorFinding(
            'daecore-on-path',
            'OK',
            f'daecore shim at {on_disk} is on the persisted PATH; this '
            f'session predates the PATH change — fresh shells resolve it.',
        )
    if sys.platform == 'win32':
        remediation = _windows_path_remediation(bin_dir)
    else:
        remediation = (
            f'Add {bin_dir} to your shell PATH (or run `pipx ensurepath` '
            f'and reopen the shell).'
        )

    return DoctorFinding(
        'daecore-on-path',
        'WARN',
        f'daecore shim exists at {on_disk} but is not on PATH for the '
        f'current process. A fresh shell would not find `daecore <verb>` — '
        f'invoke via `python -m daecore <verb>` until the PATH fix below '
        f'lands. {remediation}',
    )
