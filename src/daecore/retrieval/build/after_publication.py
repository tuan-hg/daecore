"""Finish what a switch to a new index generation leaves to do, also after an interruption."""
from __future__ import annotations

from daecore import file_probe


def _clear_corpus_watcher_pause(*, scope: str | None = None) -> None:
    """Clear only pause state repaired by a completed publication."""
    import sys

    from daecore import term

    try:
        from daecore.corpus_pause import clear_corpus_pause

        clear_corpus_pause(scope=scope)
    except OSError as exc:
        term.step('warn', 'Watcher remains paused',
                  detail=f'index published, but the durable pause could not be cleared: {exc}', stream=sys.stderr)


def finish_publication(basis: dict, outcomes: dict, unavailable: dict) -> None:
    """After a switch, let the watcher go on and record each workspace the build brought up to date as caught up."""
    from daecore.retrieval.build import precommit
    from daecore.workspace.availability import finish_catchup
    from daecore.workspace.registry import load_registry

    _clear_corpus_watcher_pause(scope=basis['scope'])
    if basis['restore'] is not None:
        return
    registry = load_registry()
    revision = precommit.ConfigRevision(**basis['config_revision'])
    for key, outcome in outcomes.items():
        if outcome not in ('settled', 'approved'):
            continue
        entry = registry.get(key)
        if revision.includes_entry(entry):
            finish_catchup(entry, {'unavailable_workspaces': unavailable})
        else:
            unavailable[key] = 'availability changed after publication; catch-up remains pending'


def complete_served(config, *, encryption_key=None):
    """Finish a served handoff before starting another build. The caller holds the generation lease."""
    from contextlib import closing

    from daecore.retrieval.build import global_build, ledger_publication
    from daecore.retrieval.build.results import PublicationCompletion
    from daecore.schema_versions import INDEX_SCHEMA_VERSION
    from daecore.storage.index import connections, metadata

    path, broken = global_build.resolve_rebuild_source(config.index_path)
    if broken or not file_probe.path_exists(path):
        return None
    try:
        with closing(connections.open_db_readonly(path, encryption_key=encryption_key, allow_wal=True,
                                                  metadata_only=True)) as conn:
            if metadata.get_meta(conn, 'schema_version') != str(INDEX_SCHEMA_VERSION):
                return None
        if ledger_publication.complete_ledger_publication(
                config, target_encryption_key=encryption_key,
                after_switch=lambda basis, outcomes: finish_publication(basis, outcomes, {})):
            return PublicationCompletion()
    except Exception as exc:  # noqa: BLE001 - report the served handoff that cannot finish; never replace it
        return PublicationCompletion(reason=f'could not complete the served publication: {exc}')
    return None


__all__ = ['complete_served', 'finish_publication']
