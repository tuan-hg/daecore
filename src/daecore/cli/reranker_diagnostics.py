"""Local hardware inventory and optional reranker conformance diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from daecore import term
from daecore.cli import data, exit_codes


def _diagnostic_payload(args) -> dict[str, object]:
    import daecore.cli.retrieval_commands as retrieval_commands
    from daecore.inference.lora_reranker import (
        RERANK_BUNDLE_SPECS,
        make_reranker,
    )
    from daecore.inference.providers import rerank_providers
    from daecore.inference.rerank_portability import (
        build_rerank_portability_inventory,
    )
    from daecore.inference.rerank_qualification import (
        OnnxRerankerProbe,
        load_golden_panel,
        run_conformance_gate,
    )

    config = retrieval_commands._load_config(args)
    model_id = config.reranker_model
    inventory = build_rerank_portability_inventory()
    payload: dict[str, object] = {
        "schema": "daecore.reranker-diagnostics.v1",
        "model_id": model_id,
        "hardware_inventory": inventory,
        "qualification_requested": bool(args.qualify),
        "qualification": None,
    }
    spec = RERANK_BUNDLE_SPECS.get(model_id)
    if spec is None:
        payload["model_contract"] = None
        if args.qualify:
            payload["qualification"] = {
                "status": "unsupported-model",
                "detail": "the selected reranker has no registered qualification contract",
            }
        return payload

    contract = spec.ranking_contract_identity()
    serving = spec.serving_identity()
    payload["model_contract"] = {
        "ranking_contract_sha256": None if contract is None else contract["sha256"],
        "serving_realization_sha256": serving["sha256"],
        "required_provider": spec.required_provider,
    }
    if not args.qualify:
        return payload

    providers = rerank_providers()
    try:
        reranker = make_reranker(providers=providers, model_id=model_id)
        report = run_conformance_gate(
            load_golden_panel(),
            OnnxRerankerProbe(reranker),
            measure_latency=True,
        )
    except Exception as exc:  # noqa: BLE001 - diagnostics return typed evidence
        payload["qualification"] = {
            "status": "unavailable",
            "error_type": type(exc).__name__,
            "detail": str(exc),
        }
    else:
        payload["qualification"] = {
            "status": "qualified" if report["qualified"] else "failed",
            "report": report,
        }
    return payload


def _write_export(path: Path, payload: dict[str, object]) -> None:
    from daecore._atomic_file import atomic_write_bytes

    encoded = (
        json.dumps(payload, allow_nan=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    if path.exists():
        if path.read_bytes() != encoded:
            raise FileExistsError(
                f"refusing to replace a different diagnostics export: {path}"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, encoded)


def _render_text(payload: dict[str, object]) -> None:
    inventory = payload["hardware_inventory"]
    assert isinstance(inventory, dict)
    devices = inventory.get("devices")
    candidates = inventory.get("candidates")
    names = [str(item["backend"]) for item in candidates] if isinstance(candidates, list) else []
    qualification = payload.get("qualification")
    rows = [
        ("model", payload["model_id"]),
        (
            "hardware",
            "none detected" if not devices else json.dumps(devices, ensure_ascii=False),
        ),
        ("candidate backends", ", ".join(names) or "cpu"),
    ]
    if isinstance(qualification, dict):
        rows.append(("qualification", qualification.get("status")))
        if qualification.get("detail"):
            rows.append(("detail", qualification["detail"]))
    else:
        rows.append(("qualification", "not run"))
    term.panel("Reranker diagnostics", rows, stream=sys.stdout)


def cmd_reranker_diagnostics(args) -> int:
    """Inspect candidates and optionally run the frozen local conformance gate."""

    payload = _diagnostic_payload(args)
    if args.export:
        _write_export(Path(args.export).resolve(), payload)
    if args.format == "json":
        # Validate the diagnostic payload with the stricter JSON contract
        # before handing it to the CLI's classified, pipe-safe data emitter.
        json.dumps(payload, allow_nan=False)
        data.emit_json(payload)
    else:
        _render_text(payload)
    qualification = payload.get("qualification")
    if args.qualify and (
        not isinstance(qualification, dict)
        or qualification.get("status") != "qualified"
    ):
        return exit_codes.FAILED
    return exit_codes.OK


__all__ = ["cmd_reranker_diagnostics"]
