"""`daecore report info` — capability + feature inventory.

A read-only snapshot of what THIS install is and how retrieval is configured to
behave: version, resolved models, index state, and the active retrieval feature
flags. Distinct from `doctor` (health — pass/fail/`--fix`) and `stats` (index
detail); `info` answers "what is running, and with which modes on". Feature
flags are resolved through the same accessors the searcher uses, so the report
reflects effective behavior rather than raw environment strings.
"""
from __future__ import annotations

import sys

from daecore import term
from daecore.cli import exit_codes
from daecore.cli.common import _load_config


def _daecore_version() -> str:
    # ``daecore.__version__`` already owns the installed-package/source-tree
    # fallback. Calling importlib.metadata directly made source invocations
    # print an unhelpful ``unknown`` subtitle even though the package version
    # is available from ``daecore._version``.
    from daecore import __version__

    return __version__


def _resolve_modes() -> dict:
    """Active retrieval feature flags, normalised exactly as the searcher
    normalises them (see retrieval.searcher) so the report matches runtime."""
    from daecore import envconf
    from daecore.retrieval import oci_ranker

    oci = (envconf.get('DAECORE_OCI_RANK_MODE') or 'on').lower()
    if oci not in oci_ranker.MODES:
        oci = 'on'
    rerank_raw = (envconf.get('DAECORE_RERANK_MODE') or '').lower()
    rerank = 'replace' if rerank_raw == 'replace' else 'off'
    return {
        'oci_rank': oci,
        'facet_weight': oci_ranker.Coefficients().facet_match,
        'rerank': rerank,
        'paraphrase_route': bool(envconf.get('DAECORE_PARAPHRASE_ROUTE')),
    }


def _index_facts(config) -> dict | None:
    """Index schema/size/freshness, or None when no index exists yet."""
    from daecore import storage
    db_path = config.index_path
    if not db_path.exists():
        return None
    conn = storage.open_db(str(db_path))
    try:
        return {
            'schema': storage.get_meta(conn, 'schema_version'),
            'chunks': storage.get_chunk_count(conn),
            'embedder_dim': storage.get_meta(conn, 'embedder_dim'),
            'indexed_at': storage.get_meta(conn, 'indexed_at'),
        }
    finally:
        conn.close()


def _gather(args) -> dict:
    from daecore.inference import comprehension_classifier
    from daecore.paths import home

    info: dict = {
        'version': _daecore_version(),
        'home': str(home()),
        'classifier_available': comprehension_classifier.available(),
        'modes': _resolve_modes(),
        'embedder': None,
        'reranker': None,
        'index': None,
    }
    # Models + index need a loadable config; absence (run outside a workspace,
    # malformed toml) degrades the report rather than failing it.
    try:
        config = _load_config(args)
    except Exception as exc:  # noqa: BLE001 — info must work without a workspace
        info['config_error'] = str(exc)
        return info
    info['embedder'] = config.embedder_model
    info['reranker'] = config.reranker_model
    try:
        info['index'] = _index_facts(config)
    except Exception as exc:  # noqa: BLE001 — an unreadable index is a valid state
        info['index_error'] = str(exc)
    return info


def _ago(indexed_at) -> str | None:
    if not indexed_at:
        return None
    import time
    delta = time.time() - float(indexed_at)
    if delta < 60:
        return f'{int(delta)}s ago'
    if delta < 3600:
        return f'{int(delta / 60)}m ago'
    if delta < 86400:
        return f'{int(delta / 3600)}h ago'
    return f'{int(delta / 86400)}d ago'


_INFO_JSON_SCHEMA = 1


def cmd_info(args) -> int:
    if getattr(args, 'json', False):
        # `--json` must ALWAYS emit ONE parseable envelope (machine contract),
        # including on failure. `_gather` turns its two EXPECTED fallible legs
        # (config load, index read) into `config_error` / `index_error` fields,
        # so those degrade into a success envelope; but an UNEXPECTED fault
        # (e.g. a classifier-discovery PermissionError) would otherwise escape
        # to the styled top-level boundary and print prose to a machine
        # consumer. Wrap it so any such fault becomes a versioned error object.
        from daecore.cli import machine
        try:
            info = _gather(args)
        except Exception as e:  # noqa: BLE001 — envelope, never a raw traceback
            machine.emit_error(str(e), schema_version=_INFO_JSON_SCHEMA)
            return exit_codes.FAILED
        machine.emit_success(info, schema_version=_INFO_JSON_SCHEMA)
        return exit_codes.OK

    info = _gather(args)
    term.header('daecore report info', info['version'], stream=sys.stdout)

    dim = info['index'].get('embedder_dim') if info['index'] else None
    embedder = info['embedder'] or 'unknown (config error)'
    if dim:
        embedder = f'{embedder} (dim={dim})'
    classifier = 'available' if info['classifier_available'] else 'opt-in (unset)'
    term.panel('models', [
        ('embedder', embedder),
        ('reranker', info['reranker'] or 'unknown (config error)'),
        ('classifier', classifier),
    ], stream=sys.stdout)

    modes = info['modes']
    oci = modes['oci_rank']
    oci_detail = f"on (facet +{modes['facet_weight']:g})" if oci == 'on' else oci
    rerank = modes['rerank']
    rerank_detail = 'off (fused order)' if rerank == 'off' else rerank
    term.panel('retrieval', [
        ('oci rank', oci_detail),
        ('rerank', rerank_detail),
        ('paraphrase route', 'on' if modes['paraphrase_route'] else 'off'),
    ], stream=sys.stdout)

    if info['index']:
        idx = info['index']
        rows = [('schema', f"v{idx['schema']}"), ('chunks', str(idx['chunks']))]
        ago = _ago(idx['indexed_at'])
        if ago:
            rows.append(('indexed', ago))
        term.panel('index', rows, stream=sys.stdout)
    else:
        term.step('skip', 'index', detail='no index (run `daecore refresh`)',
                  stream=sys.stdout)

    if info.get('config_error'):
        term.step('info', 'config', detail=f"not loaded ({info['config_error']})",
                  stream=sys.stdout)
    term.summary('capability report ready', stream=sys.stdout)
    return exit_codes.OK


__all__ = ['cmd_info']
