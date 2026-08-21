"""Human reporting for managed-model cache safety blockers."""
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace
from unittest.mock import patch

from daecore.cli import exit_codes
from daecore.cli.models_commands import cmd_models_status
from daecore.inference.model.status import RoleStatus


def _verified(role: str, model: str) -> RoleStatus:
    return RoleStatus(
        role=role,
        model_id=model,
        posture="managed",
        ready=True,
        state="verified",
        hf_repo="org/release-models",
        revision="a" * 40,
        location=f"C:/models/{role}",
        expected_download_bytes=100,
        expected_installed_bytes=100,
    )


def test_status_renders_cache_blockers_even_when_nothing_is_eligible(capsys):
    config = SimpleNamespace(
        embedder_model="Alibaba-NLP/gte-modernbert-base",
        reranker_model="daecore/gte-reranker-modernbert",
    )
    records = (
        _verified("embedder", config.embedder_model),
        _verified("reranker", config.reranker_model),
        _verified("classifier", "daecore/classifier"),
    )
    blocked = SimpleNamespace(
        managed_bundles=3,
        unique_bundle_bytes=300,
        hardlink_savings_bytes=100,
        staging_bytes=0,
        eligible_bundle_bytes=0,
        blockers=("model lease is invalid: C:/models/leases/bad.json",),
    )
    with (
        patch("daecore.cli.retrieval_commands._load_config", return_value=config),
        patch(
            "daecore.inference.model.status.model_role_statuses",
            return_value=records,
        ),
        patch(
            "daecore.inference.model.cache.inspect_model_cache",
            return_value=blocked,
        ),
    ):
        rc = cmd_models_status(argparse.Namespace(json=False))

    out = capsys.readouterr().out
    assert rc == exit_codes.DRIFT
    assert "collection constrained" in out
    assert "bad.json" in out and "fix: daecore models prepare" not in out


def test_unreadable_cache_does_not_erase_the_human_role_report(capsys):
    config = SimpleNamespace(
        embedder_model="Alibaba-NLP/gte-modernbert-base",
        reranker_model="daecore/gte-reranker-modernbert",
    )
    records = (
        _verified("embedder", config.embedder_model),
        _verified("reranker", config.reranker_model),
        _verified("classifier", "daecore/classifier"),
    )
    with (
        patch("daecore.cli.retrieval_commands._load_config", return_value=config),
        patch(
            "daecore.inference.model.status.model_role_statuses",
            return_value=records,
        ),
        patch(
            "daecore.inference.model.cache.inspect_model_cache",
            side_effect=PermissionError("cache directory denied"),
        ),
    ):
        rc = cmd_models_status(argparse.Namespace(json=False))

    out = capsys.readouterr().out
    assert rc == exit_codes.FAILED
    assert "embedder" in out and "verified" in out
    assert "cache status unavailable" in out
    assert "cache directory denied" in out


def test_unreadable_cache_json_preserves_typed_roles(capsys):
    config = SimpleNamespace(
        embedder_model="Alibaba-NLP/gte-modernbert-base",
        reranker_model="daecore/gte-reranker-modernbert",
    )
    records = (
        _verified("embedder", config.embedder_model),
        _verified("reranker", config.reranker_model),
        _verified("classifier", "daecore/classifier"),
    )
    with (
        patch("daecore.cli.retrieval_commands._load_config", return_value=config),
        patch(
            "daecore.inference.model.status.model_role_statuses",
            return_value=records,
        ),
        patch(
            "daecore.inference.model.cache.inspect_model_cache",
            side_effect=PermissionError("cache directory denied"),
        ),
    ):
        rc = cmd_models_status(argparse.Namespace(json=True))

    payload = json.loads(capsys.readouterr().out)
    assert rc == exit_codes.FAILED
    assert payload["ok"] is False
    assert payload["cache"] is None
    assert [row["role"] for row in payload["roles"]] == [
        "embedder", "reranker", "classifier",
    ]
