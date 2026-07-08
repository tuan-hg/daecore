"""`daecore reconcile` -- run the reconciliations a fingerprint diff requires.

Both `daecore update` paths (in-process POSIX, the detached
Windows updater) invoke this verb post-install: there is exactly ONE
planner (`cli.update_reconcile.plan_reconciliations`) and one executor (this
module), so a future fingerprint is added to the registry, never duplicated
into `update`'s control flow.

Anchor ownership: this module does NOT write any meta anchor itself. Each
underlying command owns its own anchor-on-success write, atomically with the
work it did (`migrate_corpus_schema` / `build_global_index` write
`schema_version` + `embedder_model` inside their own commit; `cmd_reclassify`
writes `classifier_version` on an `--all` run -- see
`daecore.cli.memory_commands._anchor_classifier_version`). That anchor-on-
success-only discipline (so a FAILED reconcile leaves the OLD anchor and
the next run re-attempts) falls out of each command's existing transactional
contract instead of needing a second, potentially-divergent write here.
"""
from __future__ import annotations

import argparse
import sys

from daecore import term
from daecore.cli.common import _load_config
from daecore.cli.update_reconcile import RECONCILE_RULES, ReconcileRule, plan_reconciliations


def _stored_fingerprints(args) -> dict[str, str | None]:
    """Read every rule's anchor from the index + memory-store meta.

    The classifier anchor always lives on the store, and on the index only
    when a corpus index exists. Two cases:

    - Index present: `reclassify --all` writes the anchor on BOTH sides, so a
      split-brain between them (one reconciled, the other not -- e.g. a
      reclassify crashed between the two writes) must never read as "current":
      feed the planner a guaranteed-mismatching ``None`` so the rule re-fires
      and both sides converge.
    - No index (memory-only workspace): `_anchor_classifier_version` writes
      ONLY the store anchor -- there is no corpus to stamp -- and `refresh`
      never writes a classifier anchor, so the index side is structurally
      absent. Requiring index==store here would be permanently unsatisfiable,
      re-firing `reclassify --all` (and growing its backup set) on EVERY
      update. Trust the store anchor alone; a crash before it is written
      leaves the OLD value, so the fail-safe re-fire still holds.
    """
    from daecore import storage
    from daecore.config.schema import _effective_embedder_max_seq
    from daecore.memory import MemoryStore
    from daecore.memory.migrations.content_migration import read_store_meta
    from daecore.storage.index_generations import index_exists as _index_exists

    config = _load_config(args)
    fingerprints: dict[str, str | None] = {
        'schema_version': None,
        'embedder_model': None,
    }
    has_index = _index_exists(config.index_path)
    index_classifier_version: str | None = None
    if has_index:
        conn = storage.open_db(config.index_path)
        try:
            fingerprints['schema_version'] = storage.get_meta(conn, 'schema_version')
            # Composite (model|maxseq) to MIRROR `_embedder_package_fp`: fold the
            # stored embedder's dense clamp in so the reconcile fingerprint is
            # geometry-aware. The index persists only the bare model id, so the
            # clamp is re-derived from the CURRENT registry spec of that model --
            # which means the reconcile registry catches a model SWAP (id
            # differs), while a model-id-stable clamp change is caught by
            # `Config.index_signature()` (config_hash / `_index_is_stale`), not
            # here. Deriving both sides through the same helper keeps a
            # steady-state index matching, so no spurious reconcile is planned.
            stored_embedder = storage.get_meta(conn, 'embedder_model')
            fingerprints['embedder_model'] = (
                f'{stored_embedder}|maxseq={_effective_embedder_max_seq(stored_embedder)}'
                if stored_embedder is not None else None
            )
            index_classifier_version = storage.get_meta(conn, 'classifier_version')
        finally:
            conn.close()

    store_classifier_version = read_store_meta(MemoryStore(config)).get('classifier_version')
    if has_index:
        fingerprints['classifier_version'] = (
            index_classifier_version
            if index_classifier_version == store_classifier_version
            else None
        )
    else:
        fingerprints['classifier_version'] = store_classifier_version
    return fingerprints


def _package_fingerprints(rules: tuple[ReconcileRule, ...]) -> dict[str, str | None]:
    return {rule.meta_key: rule.package_fp() for rule in rules}


def _args_for(args, **overrides) -> argparse.Namespace:
    """A minimal argparse.Namespace to drive `cmd_refresh` / `cmd_reclassify`
    / `cmd_migrate_schema` in-process: the operator's ``--config`` (if any),
    plus whatever each reconcile action needs set. All three read every
    attribute via ``getattr(args, name, default)``, so a namespace carrying
    only what is set here is safe -- it mirrors exactly how those verbs are
    invoked from argparse (a bare namespace with just the parsed flags)."""
    ns = argparse.Namespace(config=getattr(args, 'config', None))
    for key, value in overrides.items():
        setattr(ns, key, value)
    return ns


def _run_rule(rule: ReconcileRule, args) -> int:
    """Run one planned rule's reconcile action in-process. Each of
    `cmd_refresh` / `cmd_reclassify` / `cmd_migrate_schema` renders its own
    full styled output (headers/steps/summary) directly to stdout -- this
    function does not capture or re-narrate it, only brackets it with the
    plan-step announcement `cmd_reconcile` prints around the call.
    """
    from daecore.cli.memory_commands import cmd_reclassify
    from daecore.cli.retrieval_commands import cmd_refresh
    from daecore.cli.schema_commands import NEEDS_REBUILD, cmd_migrate_schema

    if rule.name == 'schema':
        # The schema rule's first action is always the cheap in-place
        # migrate; `refresh --all` only runs when migrate reports
        # NEEDS_REBUILD (no in-place path exists). This generalizes the
        # pre-existing `_reconcile_schema` / detached-updater
        # `reconcile_schema` behavior: those used to just HINT `daecore
        # refresh`; the reconcile registry now RUNS it.
        rc = cmd_migrate_schema(_args_for(args))
        if rc == NEEDS_REBUILD:
            term.step(
                'info', 'schema',
                detail='no in-place path -- rebuilding via `refresh --all`',
                stream=sys.stdout,
            )
            return cmd_refresh(_args_for(args, rebuild_global=True, reembed_only=False))
        return rc
    if rule.name == 'embedder':
        return cmd_refresh(_args_for(args, rebuild_global=True, reembed_only=False))
    if rule.name == 'classifier':
        return cmd_reclassify(_args_for(args, all_workspaces=True, dry_run=False))
    raise ValueError(f'unknown reconcile rule: {rule.name}')  # pragma: no cover - registry is closed


def cmd_reconcile(args) -> int:
    """Derive, from the stored-vs-package fingerprint diff, which
    reconciliations are required and run them -- fingerprint-derived, with no
    per-release branch. Every planned rule renders a visible TUI step with
    its cost tag; ``--check`` prints the plan and exits without running
    anything. A no-diff run plans and runs nothing.
    """
    rules = RECONCILE_RULES
    stored = _stored_fingerprints(args)
    package = _package_fingerprints(rules)
    plan = plan_reconciliations(stored, package, rules=rules)

    term.header('daecore reconcile', f'{len(plan)} planned', stream=sys.stdout)
    if not plan:
        term.summary('nothing to reconcile', ok=True, stream=sys.stdout)
        return 0

    for rule in plan:
        term.step(
            'info', rule.name,
            detail=f"cost={rule.cost}  ->  daecore {' '.join(rule.command)}",
            stream=sys.stdout,
        )

    if getattr(args, 'check', False):
        term.summary(
            f'{len(plan)} reconcile(s) planned -- --check, nothing run',
            ok=True, stream=sys.stdout,
        )
        return 0

    overall_rc = 0
    for rule in plan:
        term.step('info', f'running: {rule.name}', stream=sys.stdout)
        try:
            rc = _run_rule(rule, args)
        except Exception as exc:  # noqa: BLE001 - one rule's crash must never
            # abort the run or corrupt state. Surface loudly, continue to the
            # next rule, and leave this rule's anchor untouched (owned by the
            # underlying command -- see module docstring) so the next update
            # / reconcile re-attempts it.
            term.step('fail', rule.name, detail=str(exc), stream=sys.stdout)
            overall_rc = 1
            continue
        if rc != 0:
            term.step('fail', rule.name, detail=f'exit {rc}', stream=sys.stdout)
            overall_rc = 1
        else:
            term.step('ok', rule.name, stream=sys.stdout)

    term.summary(
        'reconcile complete' if overall_rc == 0 else 'reconcile finished with errors',
        ok=overall_rc == 0, stream=sys.stdout,
    )
    return overall_rc


__all__ = ['cmd_reconcile']
