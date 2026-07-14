"""`daecore discover [path]` -- preview the admission cascade's decisions.

Read-only sibling of `absorb`: runs the same corpus-admission cascade
(`admission.classify_workspace`) an `absorb`/`refresh` of a workspace would
run, and prints the resulting `AdmissionReport` -- admitted / rejected /
flagged files, each with the stage that decided it, the reason, and (for a
Stage-2 verdict) the prototype margin. Unlike `absorb`, this never
registers the workspace or writes `~/.daecore/index.db` -- it is a preview
an operator can run before trusting a repo's convention-discovery result.

Scope note: `classify_workspace` walks the whole tree regardless of whether
`daecore.toml` exists, so for a workspace that already declares `[[sources]]`
this report describes what the FULL cascade would decide on every file, not
only the remainder the two-lane discovery walk would add on top of the
declared sources -- it does not surface the two-lane `.daecoreignore`-
overrides-a-declared-source conflict warning. This is the same cascade
`absorb` already calls for its toml-less indexability gate, just with the
full per-file report printed instead of a bare admitted-count.

No persistent disk write: `embedder_fingerprint` is left `None`, so the
prototype-vector embed this triggers uses the SAME ephemeral-cache path
`admission.stage2_admit_unsure` falls back to when no caller-verified
fingerprint is available (a `TemporaryDirectory` torn down before this
function returns) instead of the persistent, fingerprint-keyed home cache a
real indexer pass would warm. Stage-2's scoring only depends on the actual
embed vectors, not on which cache-key string was used, so the reported
bands are identical either way -- only the one-time re-embed of the (small,
in-wheel) prototype set is repeated per run rather than reused.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

from daecore import storage, term
from daecore.admission import classify_workspace
from daecore.cli import data, exit_codes
from daecore.cli.common import _load_config


def _report_to_dict(report) -> dict:
    """JSON-safe shape for `--json`: every `FileVerdict` field, grouped by
    bucket, plus the walker-level exclusions and a summary count block."""
    return {
        'root': str(report.root),
        'admitted': [dataclasses.asdict(v) for v in report.admitted],
        'rejected': [dataclasses.asdict(v) for v in report.rejected],
        'flagged': [dataclasses.asdict(v) for v in report.unsure],
        'walker_excluded': [dataclasses.asdict(e) for e in report.walker_excluded],
        'summary': {
            'admitted': len(report.admitted),
            'rejected': len(report.rejected),
            'flagged': len(report.unsure),
            'walker_excluded': len(report.walker_excluded),
        },
    }


def _resolve_embedder_model(args) -> str:
    """The embedder model id to score Stage-2 samples with.

    Prefers the workspace's resolved config (`daecore.toml` / env override);
    falls back to the env-time default when no config loads. `discover` must
    still work in a bare directory that has never been absorbed or
    configured -- mirrors `info_commands._gather`'s degrade-without-config
    contract, which needs the same fallback for the same reason.
    """
    try:
        config = _load_config(args)
    except Exception:  # noqa: BLE001 — discover must work without a workspace config
        return storage.EMBED_MODEL
    return config.embedder_model


_DISCOVER_JSON_SCHEMA = 1


def cmd_discover(args) -> int:
    """Print the admission cascade's per-file decisions for a workspace root."""
    from daecore.cli import machine
    from daecore.retrieval.indexer import (
        EMBED_BATCH_SIZE,
        make_embedder,
        query_path_providers,
    )

    as_json = getattr(args, 'json', False)

    raw_path = getattr(args, 'path', None)
    root = Path(raw_path).resolve() if raw_path else Path.cwd().resolve()
    if not root.is_dir():
        message = (
            f"{root} is not a directory. Check the path, then re-run "
            f"`daecore discover <path>` against an existing workspace directory."
        )
        if as_json:
            machine.emit_error(message, schema_version=_DISCOVER_JSON_SCHEMA)
            return exit_codes.FAILED
        term.step(
            'fail', 'workspace path is not a directory', detail=str(root),
            stream=sys.stderr,
        )
        term.fix_hint('daecore discover <path>', stream=sys.stderr)
        term.summary('workspace discovery failed', ok=False, stream=sys.stderr)
        return exit_codes.FAILED

    embedder_model = _resolve_embedder_model(args)

    # Lazy, memoized load -- mirrors indexer._autodetect_workspace_config's
    # own `_embed_fn`: `classify_workspace` only calls this when Stage-1
    # leaves UNSURE files, so a workspace whose docs all sit under canonical
    # knowledge roots pays no model cost at all.
    _model_holder: list = []

    def _embed_fn(texts: list[str]):
        if not _model_holder:
            _model_holder.append(make_embedder(
                providers=query_path_providers(), model_id=embedder_model,
            ))
        model = _model_holder[0]
        return list(model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=None))

    with term.task('running admission cascade', stream=sys.stderr) as task:
        try:
            # embedder_fingerprint intentionally omitted (defaults to None):
            # see the module docstring -- this keeps the preview from writing
            # to the persistent prototype-vector cache while still running
            # real Stage-2 scoring through the same `_embed_fn` above.
            report = classify_workspace(root, embed_fn=_embed_fn)
        except Exception as exc:  # noqa: BLE001 — a walk/config failure must not traceback
            task.stop('fail', detail=f'{root}: {exc}')
            if as_json:
                machine.emit_error(str(exc), schema_version=_DISCOVER_JSON_SCHEMA)
                return exit_codes.FAILED
            term.fix_hint('daecore discover <path>', stream=sys.stderr)
            return exit_codes.FAILED

    if as_json:
        machine.emit_success(_report_to_dict(report), schema_version=_DISCOVER_JSON_SCHEMA)
        return exit_codes.OK

    data.emit(report.format_report())
    return exit_codes.OK


__all__ = ['cmd_discover']
