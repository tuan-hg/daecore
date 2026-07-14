"""Transparency-log CLI verbs.

  - ``daecore verify chain`` — walk the SHA chain across global +
    per-project streams; report breaks.
  - ``daecore verify inclusion --decision-id <id>`` — emit / verify a
    Merkle inclusion proof for one chain leaf.
  - ``daecore verify checkpoint`` — verify every persisted checkpoint's
    ed25519 signature (and optionally re-verify against an exported
    offline anchor).
  - ``daecore verify anchor --to file|usb|gpg --output <path>`` —
    write the most-recent checkpoint to an operator-controlled offline
    medium.

These verbs are operator-only (no MCP surface). Each invocation appends
an ``inspect_invoked`` row to the audit log so the chain records its
own walk; operators cannot inspect anonymously.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from daecore import term
from daecore.cli import data, exit_codes

logger = logging.getLogger(__name__)


def _resolve_home(args) -> Path:
    """Pick the Daecore home for the verify verbs.

    Precedence: ``--home`` arg → ``DAECORE_HOME`` env → ``~/.daecore``.
    """
    if getattr(args, 'home', None):
        return Path(args.home).expanduser()
    from daecore.paths import home as _home
    return _home()


def _resolve_master_key(home: Path):
    """Resolve the master key via the keystore.

    Returns the 32-byte master or raises with a clear operator message.
    """
    from daecore.security import sqlcipher_keystore as _keystore
    verdict = _keystore.resolve_key(
        encryption_required=True,
        create=False,
        existing_store=True,
    )
    if verdict.key is None:
        from daecore.security.sqlcipher_keystore import KeystoreUnavailableError
        raise KeystoreUnavailableError(
            f'verify command refused: keystore returned no key. '
            f'verdict.backend={verdict.backend.value}; '
            f'warning={verdict.warning!r}'
        )
    return verdict.key


# ----------------------------------------------------------------------
# verify-chain
# ----------------------------------------------------------------------


def cmd_verify_chain(args) -> int:
    """Walk the SHA chain across every Archon stream; report breaks.

    Validates the global stream in ``meta.enc.archon_global`` AND
    every per-project stream under ``<home>/projects/<id>/store.enc``.
    Operator gets a per-stream verdict + total streams_checked. Without
    the per-project walk, tampering inside ``store.enc.archon_per_project``
    would be invisible to this command.
    """
    home = _resolve_home(args)
    meta_path = home / 'meta.enc'
    projects_root = home / 'projects'
    project_store_dirs = [
        p for p in sorted(projects_root.iterdir())
        if p.is_dir() and (p / 'store.enc').is_file()
    ] if projects_root.is_dir() else []
    if not meta_path.exists() and not project_store_dirs:
        _emit(args, {
            'ok': True,
            'streams_checked': 0,
            'detail': 'no Archon chains found to verify',
        })
        return exit_codes.OK
    try:
        master = _resolve_master_key(home)
    except Exception as exc:
        _emit_error(args, str(exc))
        return exit_codes.USAGE
    from daecore.archon.breach import BreachWatcher
    from daecore.archon.chain import (
        read_global_chain,
        read_project_chain,
    )
    from daecore.memory.sqlcipher_backend import SqlcipherBackend
    from daecore.security.keys import derive_project_key
    from daecore.storage.meta_store import open_meta_store

    # Route every chain walk through the BreachWatcher so a break
    # detected here ALSO persists the recall-refuse sentinel. Without
    # that routing, ``verify-chain`` would report ok=false while recall
    # continues serving from a tampered store on the very next request.
    watcher = BreachWatcher(home)
    meta = open_meta_store(home, master) if meta_path.exists() else None
    streams: list[dict[str, Any]] = []
    overall_ok = True
    project_backends: list[SqlcipherBackend] = []
    try:
        # Global stream.
        if meta is not None:
            global_rows = read_global_chain(meta)
            global_breach_state = watcher.check_global_chain(meta)
            if global_breach_state.active and global_breach_state.stream == 'archon_global':
                overall_ok = False
                streams.append({
                    'ok': False,
                    'stream': global_breach_state.stream,
                    'row_index': global_breach_state.row_index,
                    'expected': global_breach_state.expected,
                    'actual': global_breach_state.actual,
                    'message': global_breach_state.detail,
                    'sentinel_written': True,
                })
            else:
                streams.append({
                    'ok': True,
                    'stream': 'archon_global',
                    'rows_checked': len(global_rows),
                })
        # Per-project streams under <home>/projects/<id>/store.enc.
        if project_store_dirs:
            for project_dir in project_store_dirs:
                project_id = project_dir.name
                stream_name = f'archon_per_project:{project_id}'
                try:
                    project_key = derive_project_key(master, project_id)
                    backend = SqlcipherBackend(project_dir, project_key)
                    project_backends.append(backend)
                    project_rows = read_project_chain(backend)
                    per_project_state = watcher.check_project_chain(
                        backend, project_id=project_id,
                    )
                    if per_project_state.active and per_project_state.stream == stream_name:
                        overall_ok = False
                        streams.append({
                            'ok': False,
                            'stream': per_project_state.stream,
                            'project_id': project_id,
                            'row_index': per_project_state.row_index,
                            'expected': per_project_state.expected,
                            'actual': per_project_state.actual,
                            'message': per_project_state.detail,
                            'sentinel_written': True,
                        })
                    else:
                        streams.append({
                            'ok': True,
                            'stream': stream_name,
                            'rows_checked': len(project_rows),
                            'project_id': project_id,
                        })
                except Exception as exc:
                    overall_ok = False
                    streams.append({
                        'ok': False,
                        'stream': stream_name,
                        'project_id': project_id,
                        'message': f'failed to open project store: {type(exc).__name__}: {exc}',
                    })
        _emit(args, {
            'ok': overall_ok,
            'streams_checked': len(streams),
            'streams': streams,
        })
        return exit_codes.OK if overall_ok else exit_codes.FAILED
    finally:
        for backend in project_backends:
            try:
                backend.close()
            except Exception:
                pass
        if meta is not None:
            meta.close()


# ----------------------------------------------------------------------
# verify-inclusion
# ----------------------------------------------------------------------


def cmd_verify_inclusion(args) -> int:
    """Build + verify a Merkle inclusion proof for a single decision_id.

    Resolves ``--decision-id`` against ``meta.enc.archon_global``,
    constructs the proof against the latest persisted Merkle root for
    the surrounding segment, and emits the proof + verification verdict.
    """
    decision_id = args.decision_id
    if not decision_id:
        _emit_error(args, '--decision-id is required for verify inclusion')
        return exit_codes.USAGE
    home = _resolve_home(args)
    if not (home / 'meta.enc').exists():
        _emit_error(
            args,
            f'meta.enc not found under {home}; nothing to prove; '
            'run `daecore install` first',
        )
        return exit_codes.USAGE
    try:
        master = _resolve_master_key(home)
    except Exception as exc:
        _emit_error(args, str(exc))
        return exit_codes.USAGE
    from daecore.archon.chain import chain_anchor_walk, read_global_chain
    from daecore.archon.transparency import build_inclusion_proof, verify_inclusion_proof
    from daecore.storage.meta_store import open_meta_store
    meta = open_meta_store(home, master)
    try:
        rows = read_global_chain(meta)
        if not rows:
            _emit_error(args, 'archon_global is empty; nothing to prove')
            return exit_codes.FAILED
        # Split the global stream into segments at each chain_anchor
        # reset. A proof must be built over only the rows in the
        # targeted segment — otherwise an anchored root captured for
        # segment N can never match a proof recomputed over segments
        # N + (N+1) + ... combined. Without this split, every post-
        # anchor-reset state (post-restore / post-forget-recover /
        # post-breach-acknowledge) would cry wolf on intact chains.
        try:
            anchors = list(meta.read_chain_anchors())
        except Exception:
            anchors = []
        segments = chain_anchor_walk(rows, anchors)
        # Pick the target segment: explicit ``--segment`` wins; otherwise
        # locate the segment containing the requested decision_id; fall
        # back to the most recent segment for stream-level invariants.
        explicit_segment = getattr(args, 'segment', None)
        target_segment_id: str | None = None
        target_segment_rows = None
        target_global_idx: int | None = None
        global_idx = next(
            (i for i, r in enumerate(rows) if r.decision_id == decision_id),
            None,
        )
        if global_idx is None:
            _emit_error(args, f'decision_id={decision_id!r} not found in archon_global')
            return exit_codes.FAILED
        target_global_idx = global_idx
        # chain_anchor_walk returns bare segment ids (``seg-001``) while
        # callers of ``write_checkpoint_over_streams`` (and the
        # merkle_roots table) typically key on the prefixed form
        # (``archon_global.seg-001``). Accept both forms so an operator
        # passing the prefixed name finds the bare-form segment from the
        # walk, and so merkle_root lookup uses the operator's preferred
        # name unchanged.
        def _segment_aliases(name: str) -> set[str]:
            return set(_segment_lookup_candidates(name))

        def _segment_lookup_candidates(name: str) -> list[str]:
            if name.startswith('archon_global.'):
                bare = name.split('.', 1)[1]
                return [name, bare]
            return [f'archon_global.{name}', name]

        if explicit_segment:
            wanted = _segment_aliases(explicit_segment)
            for seg_id, seg_rows in segments:
                if seg_id in wanted:
                    target_segment_id = explicit_segment
                    target_segment_rows = seg_rows
                    break
            if target_segment_id is None:
                _emit_error(
                    args,
                    f'segment {explicit_segment!r} not found among '
                    f'{[s for s, _ in segments]}',
                )
                return exit_codes.FAILED
        else:
            # Locate the segment whose row range contains the target
            # decision. chain_anchor_walk emits rows in chain order, so
            # segments can be walked in order and the first one selected
            # whose final row index >= target_global_idx. Default to
            # the prefixed form for merkle_roots lookup compatibility.
            cumulative = 0
            for seg_id, seg_rows in segments:
                if target_global_idx < cumulative + len(seg_rows):
                    target_segment_id = (
                        seg_id if seg_id.startswith('archon_global')
                        else f'archon_global.{seg_id}'
                    )
                    target_segment_rows = seg_rows
                    break
                cumulative += len(seg_rows)
            if target_segment_id is None:
                # Fall back to the last segment (every row index should
                # be covered by some segment; this path is defensive).
                last_seg_id, target_segment_rows = segments[-1]
                target_segment_id = (
                    last_seg_id if last_seg_id.startswith('archon_global')
                    else f'archon_global.{last_seg_id}'
                )
        # Build the proof over the SEGMENT's rows only. Compute the
        # target's idx relative to the segment.
        segment_row_hashes = [r.row_hash for r in target_segment_rows if r.row_hash]
        if not segment_row_hashes:
            _emit_error(
                args,
                f'segment {target_segment_id!r} has no hashed rows yet',
            )
            return exit_codes.FAILED
        try:
            segment_local_idx = next(
                i for i, r in enumerate(target_segment_rows)
                if r.decision_id == decision_id
            )
        except StopIteration:
            _emit_error(
                args,
                f'decision_id={decision_id!r} not in segment {target_segment_id!r}; '
                f'the decision lives in another segment — pass `--segment <id>` '
                f'to override.',
            )
            return exit_codes.FAILED
        proof = build_inclusion_proof(segment_row_hashes, segment_local_idx)
        proof_self_consistent = verify_inclusion_proof(proof)
        # Tautology-detection guard: the proof must verify against the
        # anchored Merkle root stored in meta.enc.merkle_roots — not
        # just against the root the proof itself generated. Without the
        # anchored comparison, tampering that affects ALL leaves
        # uniformly would still pass (the proof's expected_root tracks
        # the tampered leaves). Optionally compare against an exported
        # offline anchor passed via --against for sovereignty.
        anchored_root = None
        merkle_row = None
        segment_candidates = _segment_lookup_candidates(target_segment_id)
        segment_id = segment_candidates[0]
        for candidate_segment_id in segment_candidates:
            merkle_row = meta.read_merkle_root(candidate_segment_id)
            if merkle_row is not None:
                segment_id = candidate_segment_id
                anchored_root = merkle_row.get('merkle_root')
                break
        anchored_match: bool | None = None
        if anchored_root:
            anchored_match = (anchored_root == proof.expected_root)
        # Optional --against offline anchor verification.
        against_root: str | None = None
        against_match: bool | None = None
        if getattr(args, 'against', None):
            from daecore.archon.transparency import load_anchor_from_file
            anchor_bundle = load_anchor_from_file(args.against)
            anchor_ckpt = anchor_bundle.get('checkpoint') or {}
            anchor_segs = anchor_ckpt.get('segment_hashes') or {}
            for candidate_segment_id in segment_candidates:
                against_root = anchor_segs.get(candidate_segment_id)
                if against_root:
                    if anchored_root is None:
                        segment_id = candidate_segment_id
                    against_match = (against_root == proof.expected_root)
                    break
        # Trust rule: proof self-consistency alone is tautological
        # (the verifier built the tree from the same rows it checks
        # against). At least one INDEPENDENT anchor — a persisted root
        # in meta.enc.merkle_roots or an exported --against bundle —
        # must agree. Both-None → warning state (ok=False with a
        # structured ``no_anchor`` reason). Either-False → hard fail.
        any_anchor_present = (
            anchored_match is not None or against_match is not None
        )
        any_anchor_match = (anchored_match is True) or (against_match is True)
        any_anchor_mismatch = (anchored_match is False) or (against_match is False)
        if not proof_self_consistent:
            overall_ok = False
            ok_reason = 'proof_self_inconsistent'
        elif any_anchor_mismatch:
            overall_ok = False
            ok_reason = 'anchor_mismatch'
        elif not any_anchor_present:
            overall_ok = False
            ok_reason = 'no_anchor_available'
        elif any_anchor_match:
            overall_ok = True
            ok_reason = 'anchor_match'
        else:
            overall_ok = False
            ok_reason = 'unknown'
        _emit(args, {
            'ok': overall_ok,
            'ok_reason': ok_reason,
            'decision_id': decision_id,
            'leaf_index': proof.leaf_index,
            'audit_path_depth': len(proof.audit_path),
            'expected_root': proof.expected_root,
            'proof_self_consistent': proof_self_consistent,
            'anchored_root': anchored_root,
            'anchored_match': anchored_match,
            'anchored_segment_id': segment_id,
            'against_root': against_root,
            'against_match': against_match,
        })
        # Distinct exit codes:
        #   0 — anchor_match (verified against independent anchor)
        #   1 — anchor_mismatch / proof_self_inconsistent (hard fail)
        #   2 — no_anchor_available (warning: proof self-consistent but
        #       no independent anchor to compare against; common on fresh
        #       installs before the first checkpoint and on systems that
        #       haven't exported an offline --against bundle yet)
        if overall_ok:
            return exit_codes.OK
        if ok_reason == 'no_anchor_available':
            return exit_codes.USAGE
        return exit_codes.FAILED
    finally:
        meta.close()


# ----------------------------------------------------------------------
# verify-checkpoint
# ----------------------------------------------------------------------


def cmd_verify_checkpoint(args) -> int:
    """Verify every persisted checkpoint's ed25519 signature.

    Optionally re-verifies against an exported offline anchor passed via
    ``--against <anchor.json>`` (loaded from disk).
    """
    home = _resolve_home(args)
    if not (home / 'meta.enc').exists():
        _emit(args, {
            'ok': True,
            'checkpoints_checked': 0,
            'detail': 'meta.enc absent; no checkpoints to verify',
        })
        return exit_codes.OK
    try:
        master = _resolve_master_key(home)
    except Exception as exc:
        _emit_error(args, str(exc))
        return exit_codes.USAGE
    from daecore.archon.transparency import (
        canonical_checkpoint_digest,
        derive_signing_seed,
        load_anchor_from_file,
        verify_checkpoint_signature,
        verify_checkpoint_signature_with_public_key,
    )
    from daecore.storage.meta_store import open_meta_store

    seed = derive_signing_seed(master)
    meta = open_meta_store(home, master)
    try:
        checkpoints = meta.read_checkpoints()
        all_ok = True
        results: list[dict[str, Any]] = []
        for ckpt in checkpoints:
            ok = verify_checkpoint_signature(signing_seed=seed, checkpoint=ckpt)
            all_ok = all_ok and ok
            results.append({
                'checkpoint_id': ckpt['checkpoint_id'],
                'timestamp': ckpt['timestamp'],
                'signature_ok': ok,
            })
        against_result: dict[str, Any] | None = None
        if getattr(args, 'against', None):
            anchor_bundle = load_anchor_from_file(args.against)
            anchor_ckpt = anchor_bundle.get('checkpoint') or {}
            anchor_public_key = anchor_bundle.get('public_key_hex') or ''
            # Anchor must verify against ITS OWN exported public key —
            # not the live seed — so a tampered anchor signed under a
            # rotated key cannot pass by re-signing with the live key.
            anchor_signature_ok = (
                verify_checkpoint_signature_with_public_key(
                    public_key_hex=anchor_public_key, checkpoint=anchor_ckpt,
                ) if anchor_ckpt and anchor_public_key else False
            )
            # Locate the matching live checkpoint row.
            anchor_ckpt_id = anchor_ckpt.get('checkpoint_id')
            live_match = next(
                (c for c in checkpoints if c.get('checkpoint_id') == anchor_ckpt_id),
                None,
            )
            present_in_live_log = live_match is not None
            # Compare canonical body digests — same checkpoint_id under
            # divergent segment_hashes / timestamp / previous_hash must
            # fail. Without this check the operator can be fooled by an
            # attacker who replaced segment_hashes under the same id.
            canonical_digest_match = False
            anchor_digest = None
            live_digest = None
            if live_match is not None and anchor_ckpt:
                try:
                    anchor_digest = canonical_checkpoint_digest(anchor_ckpt)
                    live_digest = canonical_checkpoint_digest(live_match)
                    canonical_digest_match = anchor_digest == live_digest
                except KeyError:
                    canonical_digest_match = False
            # Segment-hash subset comparison — every segment present in
            # the anchor MUST exist with the same hash in the live row.
            # Catches the failure mode where a tampered live log loses
            # or rewrites segment_hashes the anchor recorded.
            segment_hashes_match = False
            anchor_segs = anchor_ckpt.get('segment_hashes') or {}
            if live_match is not None and anchor_segs:
                live_segs = live_match.get('segment_hashes') or {}
                segment_hashes_match = all(
                    live_segs.get(seg_id) == seg_hash
                    for seg_id, seg_hash in anchor_segs.items()
                )
            elif live_match is not None and not anchor_segs:
                segment_hashes_match = True
            against_result = {
                'anchor_path': str(args.against),
                'anchor_checkpoint_id': anchor_ckpt_id,
                'anchor_public_key_hex': anchor_public_key,
                'present_in_live_log': present_in_live_log,
                'anchor_signature_ok': anchor_signature_ok,
                'canonical_digest_match': canonical_digest_match,
                'segment_hashes_match': segment_hashes_match,
                'anchor_canonical_digest': anchor_digest,
                'live_canonical_digest': live_digest,
            }
            all_ok = (
                all_ok
                and present_in_live_log
                and anchor_signature_ok
                and canonical_digest_match
                and segment_hashes_match
            )
        _emit(args, {
            'ok': all_ok,
            'checkpoints_checked': len(checkpoints),
            'checkpoints': results,
            'against': against_result,
        })
        return exit_codes.OK if all_ok else exit_codes.FAILED
    finally:
        meta.close()


# ----------------------------------------------------------------------
# anchor export
# ----------------------------------------------------------------------


def cmd_anchor_export(args) -> int:
    """Export the latest checkpoint to an offline anchor file."""
    home = _resolve_home(args)
    if not (home / 'meta.enc').exists():
        _emit_error(
            args,
            f'meta.enc not found under {home}; nothing to export; '
            'run `daecore install` first',
        )
        return exit_codes.USAGE
    if not getattr(args, 'output', None):
        _emit_error(args, '--output is required for verify anchor')
        return exit_codes.USAGE
    media = getattr(args, 'to', None) or 'file'
    if media not in {'file', 'usb', 'gpg'}:
        _emit_error(args, f'--to must be one of file|usb|gpg; got {media!r}')
        return exit_codes.USAGE
    try:
        master = _resolve_master_key(home)
    except Exception as exc:
        _emit_error(args, str(exc))
        return exit_codes.USAGE
    from daecore.archon.transparency import (
        derive_signing_seed,
        export_anchor_to_file,
        public_key_hex_for_seed,
    )
    from daecore.storage.meta_store import open_meta_store

    seed = derive_signing_seed(master)
    public_hex = public_key_hex_for_seed(seed)
    meta = open_meta_store(home, master)
    try:
        ckpt = meta.latest_checkpoint()
        if ckpt is None:
            _emit_error(args, 'no checkpoints persisted yet; run a checkpoint write first')
            return exit_codes.FAILED
        anchor = export_anchor_to_file(
            checkpoint=ckpt,
            public_key_hex=public_hex,
            destination=args.output,
            media=media,
        )
        _emit(args, {
            'ok': True,
            'checkpoint_id': ckpt['checkpoint_id'],
            'media': anchor.media,
            'destination': anchor.destination,
            'exported_at': anchor.exported_at,
            'public_key_hex': public_hex,
        })
        return exit_codes.OK
    finally:
        meta.close()


# ----------------------------------------------------------------------
# Shared output helpers
# ----------------------------------------------------------------------


def _emit(args, payload: dict[str, Any]) -> None:
    """Render the verb's result honoring the requested format."""
    fmt = getattr(args, 'format', None) or 'markdown'
    if fmt == 'json':
        data.emit_json(payload)
    else:
        data.emit(_render_markdown(payload))


def _emit_error(args, message: str) -> None:
    fmt = getattr(args, 'format', None) or 'markdown'
    if fmt == 'json':
        data.emit_json({'ok': False, 'error': message})
    else:
        term.step(
            'fail', 'verification command refused',
            detail=message, stream=sys.stderr,
        )
        term.fix_hint('daecore verify --help', stream=sys.stderr)


def _human_title(payload: dict[str, Any]) -> str:
    if 'media' in payload or 'destination' in payload:
        return 'Anchor export'
    if 'decision_id' in payload or 'proof_self_consistent' in payload:
        return 'Inclusion verification'
    if 'checkpoints_checked' in payload:
        return 'Checkpoint verification'
    return 'Chain verification'


def _human_value(value: Any) -> str:
    if value is None:
        return 'not set'
    if value is True:
        return 'yes'
    if value is False:
        return 'no'
    if value == [] or value == {}:
        return 'none'
    if isinstance(value, list | dict):
        return json.dumps(value, sort_keys=True, default=str)
    return str(value)


def _render_markdown(payload: dict[str, Any]) -> str:
    """Render a compact, pipe-safe Markdown result with semantic labels."""
    status = 'passed' if payload.get('ok') else 'attention required'
    lines = [f'# {_human_title(payload)}', '', f'- status: {status}']
    for k, v in payload.items():
        if k == 'ok':
            continue
        label = k.replace('_', ' ')
        lines.append(f'- {label}: {_human_value(v)}')
    return '\n'.join(lines)


__all__ = [
    'cmd_anchor_export',
    'cmd_verify_chain',
    'cmd_verify_checkpoint',
    'cmd_verify_inclusion',
]
