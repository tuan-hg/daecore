"""`.mcp.json` content-hash stamp — the engine and its two consumers agree.

Split from `test_host_align.py`, which covers command/args alignment. The
stamp covers a template-anchored projection, so `setup`'s engine,
`operations.host_align`, and doctor's mcp-surface arm must all derive it the
same way. When they did not, a freshly installed file read as hand-edited:
doctor warned, align rewrote and restamped it, the next setup restamped it
back, forever.

Every fixture here is produced BY the engine. Hand-built documents seeded
with a deliberately-wrong hash pass under any hashing basis, which is why the
original split could not detect the disagreement.
"""
from __future__ import annotations

import json

_CANONICAL_COMMAND = "daecore-mcp"
_CANONICAL_ARGS: list[str] = []


def _plan_real_mcp_json(tmp_path):
    """Write a `.mcp.json` exactly as `daecore setup` would, and return it.

    The stamped content hash is only meaningful against a document the ENGINE
    produced. Hand-built fixtures that seed a deliberately-wrong hash pass
    under any hashing basis, so they cannot detect the producer and the
    consumers drifting apart — which is what this file exists to catch.
    """
    from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
    from daecore.setup import template_root
    from daecore.setup.merge.json_patch import JsonPatchEngine

    raw = (template_root() / "claude-code" / "mcp.json.patch").read_text(
        encoding="utf-8"
    )
    rendered = (
        raw.replace("{{daecore_version}}", "9.9.9")
        .replace("{{mcp_command}}", _CANONICAL_COMMAND)
        .replace("{{mcp_json_args}}", json.dumps(_CANONICAL_ARGS))
        .replace("{{config_path}}", "/tmp/demo/daecore.toml")
        .replace("{{daecore_command}}", "/tmp/bin/daecore")
        .replace("{{daemon_port}}", "7424")
    )
    plan = JsonPatchEngine().plan(
        None,
        rendered,
        "9.9.9",
        template_hash=compute_content_hash(normalise_newlines(raw)),
    )
    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(plan.payload, encoding="utf-8")
    return mcp_json


def _strip_ownership_markers(node):
    """What a host does when it re-serialises the file it owns."""
    if isinstance(node, dict):
        return {
            key: _strip_ownership_markers(value)
            for key, value in node.items()
            if key != "_daecore_owned"
        }
    if isinstance(node, list):
        return [_strip_ownership_markers(value) for value in node]
    return node


def _assert_owned_stamp_is_current(data):
    from daecore.setup.merge.json_patch import (
        SETUP_HASH_BASIS,
        SETUP_HASH_BASIS_KEY,
        mcp_json_patches,
        recorded_content_hash,
    )

    assert data[SETUP_HASH_BASIS_KEY] == SETUP_HASH_BASIS
    assert data['_daecore_setup_content_hash'] == recorded_content_hash(
        data, mcp_json_patches(),
    )


def test_alignment_restamps_the_post_rewrite_document_in_one_pass(tmp_path):
    """The stamp must describe the bytes alignment is about to publish."""
    from daecore.operations.host_align import align_hosts
    from daecore.setup.merge.json_patch import mcp_json_patches, recorded_content_hash

    mcp_json = _plan_real_mcp_json(tmp_path)
    data = json.loads(mcp_json.read_text(encoding='utf-8'))
    data['mcpServers']['daecore']['command'] = 'old-daecore-mcp'
    data['_daecore_setup_content_hash'] = recorded_content_hash(
        data, mcp_json_patches(),
    )
    mcp_json.write_text(json.dumps(data, indent=2), encoding='utf-8')

    report = align_hosts(
        [mcp_json], canonical_command=_CANONICAL_COMMAND, apply=True,
    )

    assert report.drifted == 1
    assert report.changed == 1
    written = json.loads(mcp_json.read_text(encoding='utf-8'))
    assert written['mcpServers']['daecore']['command'] == _CANONICAL_COMMAND
    _assert_owned_stamp_is_current(written)

    settled = align_hosts(
        [mcp_json], canonical_command=_CANONICAL_COMMAND, apply=True,
    )
    assert settled.drifted == 0
    assert settled.changed == 0


def test_content_hash_survives_a_host_stripping_ownership_markers(tmp_path):
    """Hosts re-serialise these files and drop the in-band markers.

    The projection is matched by template pointer, so the stamp is unchanged
    by that rewrite; a marker-only derivation would see an empty owned set.
    """
    from daecore.operations.host_align import align_hosts

    mcp_json = _plan_real_mcp_json(tmp_path)
    data = json.loads(mcp_json.read_text(encoding="utf-8"))
    mcp_json.write_text(
        json.dumps(_strip_ownership_markers(data), indent=2), encoding="utf-8",
    )

    report = align_hosts(
        [mcp_json], canonical_command=_CANONICAL_COMMAND, apply=True,
    )

    assert report.drifted == 0
    assert report.changed == 0
    _assert_owned_stamp_is_current(
        json.loads(mcp_json.read_text(encoding='utf-8')),
    )


def test_a_real_hand_edit_is_still_reported_as_drift(tmp_path):
    """The silence above must come from agreement, not from a dead check."""
    from daecore.operations.host_align import align_hosts

    mcp_json = _plan_real_mcp_json(tmp_path)
    data = json.loads(mcp_json.read_text(encoding="utf-8"))
    data["mcpServers"]["daecore"]["env"]["DAECORE_DAEMON_PORT"] = "9999"
    mcp_json.write_text(json.dumps(data, indent=2), encoding="utf-8")

    report = align_hosts(
        [mcp_json], canonical_command=_CANONICAL_COMMAND, apply=False,
    )

    assert report.drifted == 1
