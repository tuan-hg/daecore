"""Coverage contract for every executable CLI parser leaf.

The matrix is intentionally checked against ``build_parser()`` instead of a
hand-maintained command list.  Adding, moving, or removing a command therefore
forces the behavior contract to change in the same patch.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from daecore.cli import machine
from daecore.cli.parser import _build_command_handlers, build_parser

MATRIX_PATH = Path(__file__).parent / "fixtures" / "cli_state_matrix.json"
DIMENSIONS = {
    "zero_state",
    "partial_state",
    "drift",
    "locked_busy",
    "concurrency",
    "dependency_chain",
    "external_failure",
    "interrupt",
}
OUTPUT_MODES = {"human_chrome", "human_data", "machine_data"}
OUTPUT_GRAMMARS = {"flat", "streaming", "lifecycle", "data", "machine"}
INTERNAL_MACHINE_ONLY = {
    "_context-bind",
}
BATCH_READ_LEAVES = {
    "discover",
    "report info",
    "report inspect",
    "report explain",
    "report oci",
    "report routing",
    "report stats",
    "search",
    "use",
}
CONDITIONAL_LIFECYCLE_LEAVES = {
    "doctor",
    "memory reclassify",
    "migrate-schema",
    "reconcile",
    "runtime hosts",
    "runtime rollback",
    "runtime warm",
    "setup",
    "store encrypt",
    "store forget",
    "store prune",
    "update",
}
LIFECYCLE_ONLY_LEAVES = {
    "absorb",
    "archon acknowledge",
    "install",
    "memory sync-native",
    "refresh",
    "restart",
    "store backup",
    "store export",
    "store import",
    "store recover",
    "store rekey",
    "store relocate",
    "store restore",
    "uninstall",
}
BATCH_MEMORY_LEAVES = {
    "brief",
    "remember",
    "memory activate",
    "memory apply-resolution",
    "memory baseline",
    "memory bootstrap-golden",
    "memory budget",
    "memory capture-context",
    "memory compact",
    "memory conflicts",
    "memory decay",
    "memory eval",
    "memory eval-context",
    "memory export-training",
    "memory graph",
    "memory maintain",
    "memory reclassify",
    "memory resolve-conflicts",
    "memory revert-correction",
    "memory search",
    "memory sync-native",
    "memory synthesize",
}
ENCRYPTED_STORE_LEAVES = BATCH_MEMORY_LEAVES - {"memory eval-context"}
LOCAL_STORE_MUTATORS = {
    "brief",
    "remember",
    "memory activate",
    "memory apply-resolution",
    "memory compact",
    "memory decay",
    "memory resolve-conflicts",
    "memory revert-correction",
    "memory synthesize",
}
PREVIEW_STORE_MUTATORS = {
    "memory compact",
    "memory decay",
    "memory resolve-conflicts",
    "memory synthesize",
}
KEYSTORE_EVIDENCE = (
    "tests/cli/test_dispatch_boundary.py::"
    "test_memory_handlers_render_encrypted_keystore_unavailable_as_designed_failure"
)
STORE_IO_EVIDENCE = (
    "tests/cli/test_cli_memory_output.py::"
    "test_mutating_memory_handler_disk_full_reports_partial_write_semantics"
)


def _subparser_actions(parser: argparse.ArgumentParser):
    return (
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )


def _live_leaves():
    top_level_handlers = _build_command_handlers()
    leaves: dict[str, str] = {}

    def walk(parser, path=(), inherited_defaults=None):
        defaults = dict(inherited_defaults or {})
        defaults.update(getattr(parser, "_defaults", {}))
        actions = list(_subparser_actions(parser))
        if not actions:
            handler = next(
                (value for key, value in defaults.items() if key.endswith("_func")),
                top_level_handlers.get(path[0]),
            )
            assert callable(handler), f"parser leaf has no callable handler: {' '.join(path)}"
            leaves[" ".join(path)] = f"{handler.__module__}.{handler.__name__}"
            return
        for action in actions:
            for name, child in action.choices.items():
                walk(child, (*path, name), defaults)

    walk(build_parser())
    return leaves


def _load_matrix():
    def _reject_duplicates(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key: {key}")
            result[key] = value
        return result

    return json.loads(
        MATRIX_PATH.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_duplicates,
    )


def _leaf_id(command: str) -> str:
    return command.replace(" ", "__")


def _test_nodeid_exists(repo_root: Path, nodeid: str) -> bool:
    parts = nodeid.split("::")
    if len(parts) < 2:
        return False
    path = repo_root / parts[0]
    if not path.is_file():
        return False
    try:
        body = ast.parse(path.read_text(encoding="utf-8"), filename=str(path)).body
    except (OSError, SyntaxError):
        return False
    target = None
    for raw_name in parts[1:]:
        name = raw_name.split("[", 1)[0]
        target = next(
            (
                node
                for node in body
                if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
                and node.name == name
            ),
            None,
        )
        if target is None:
            return False
        body = target.body if isinstance(target, ast.ClassDef) else []
    return isinstance(target, ast.FunctionDef | ast.AsyncFunctionDef) and target.name.startswith(
        "test"
    )


def test_matrix_matches_every_live_parser_leaf():
    matrix = _load_matrix()
    live = _live_leaves()
    declared = matrix["commands"]

    assert matrix["schema_version"] == 4
    assert set(declared) == set(live), (
        f"missing={sorted(set(live) - set(declared))}; "
        f"stale={sorted(set(declared) - set(live))}"
    )
    for command, handler in live.items():
        assert declared[command]["handler"] == handler


def test_every_leaf_accounts_for_all_state_dimensions():
    commands = _load_matrix()["commands"]
    for command, row in commands.items():
        variants = row["output_variants"]
        assert variants, command
        assert (
            command in INTERNAL_MACHINE_ONLY
            or any(item["mode"].startswith("human_") for item in variants.values())
        ), command
        for variant, binding in variants.items():
            assert binding["mode"] in OUTPUT_MODES, (command, variant)
            assert binding["grammar"] in OUTPUT_GRAMMARS, (command, variant)
            if binding["mode"] == "human_chrome":
                assert binding["grammar"] in {
                    "flat", "streaming", "lifecycle",
                }, (command, variant)
            elif binding["mode"] == "human_data":
                assert binding["grammar"] == "data", (command, variant)
            else:
                assert binding["grammar"] == "machine", (command, variant)
            assert binding["tty_tests"], (command, variant)
            assert binding["captured_tests"], (command, variant)
            assert binding["handler_tests"], (command, variant)
            predicate = binding["predicate"]
            assert isinstance(predicate.get("argv"), list) and predicate["argv"], (
                command,
                variant,
            )
            assert predicate.get("required_state", "").strip(), (command, variant)
            assert predicate.get("assertion", "").strip(), (command, variant)
        dimensions = row["dimensions"]
        assert set(dimensions) == DIMENSIONS, command
        for name, evidence in dimensions.items():
            assert isinstance(evidence.get("expectation"), str) and evidence["expectation"].strip(), (
                command,
                name,
            )
            tests = evidence.get("tests")
            not_applicable = evidence.get("not_applicable")
            assert bool(tests) ^ bool(not_applicable), (command, name)
            if tests:
                assert all(isinstance(nodeid, str) and "::" in nodeid for nodeid in tests), (
                    command,
                    name,
                )
            else:
                assert isinstance(not_applicable, str) and not_applicable.strip(), (command, name)


def test_read_surface_batch_accounts_for_all_state_dimensions():
    commands = _load_matrix()["commands"]
    assert BATCH_READ_LEAVES <= commands.keys()
    for command in BATCH_READ_LEAVES:
        row = commands[command]
        assert row["output_variants"], command
        assert set(row["dimensions"]) == DIMENSIONS, command
        for name, evidence in row["dimensions"].items():
            assert evidence.get("expectation", "").strip(), (command, name)
            tests = evidence.get("tests")
            not_applicable = evidence.get("not_applicable")
            assert bool(tests) ^ bool(not_applicable), (command, name)


def test_staged_or_mutating_surfaces_bind_separate_flat_and_lifecycle_branches():
    commands = _load_matrix()["commands"]
    for command in CONDITIONAL_LIFECYCLE_LEAVES:
        chrome = [
            binding
            for binding in commands[command]["output_variants"].values()
            if binding["mode"] == "human_chrome"
        ]
        assert chrome, command
        assert {binding["grammar"] for binding in chrome} == {"flat", "lifecycle"}, command


def test_unconditional_mutations_bind_only_lifecycle_chrome():
    commands = _load_matrix()["commands"]
    for command in LIFECYCLE_ONLY_LEAVES:
        chrome = [
            binding
            for binding in commands[command]["output_variants"].values()
            if binding["mode"] == "human_chrome"
        ]
        assert chrome, command
        assert {binding["grammar"] for binding in chrome} == {"lifecycle"}, command


def test_long_lived_services_bind_streaming_grammar_without_fake_closeout():
    commands = _load_matrix()["commands"]
    streaming = {
        command
        for command, row in commands.items()
        if any(
            binding["grammar"] == "streaming"
            for binding in row["output_variants"].values()
        )
    }
    assert streaming == {"console", "serve"}
    for command in ("console", "serve"):
        binding = commands[command]["output_variants"]["default"]
        assert binding["grammar"] == "streaming", command
        assert "no synthetic final verdict" in binding["predicate"]["assertion"]


def test_output_variant_argv_is_parseable_and_names_its_own_leaf():
    parser = build_parser()
    for command, row in _load_matrix()["commands"].items():
        for variant, binding in row["output_variants"].items():
            argv = binding["predicate"]["argv"]
            try:
                if command == "setup":
                    from daecore.setup.cli import build_parser as build_setup_parser

                    parser.parse_args(["setup"])
                    build_setup_parser().parse_args(argv[1:])
                elif command == "install":
                    from daecore.setup.install import build_parser as build_install_parser

                    parser.parse_args(["install"])
                    build_install_parser().parse_args(argv[1:])
                else:
                    parser.parse_args(argv)
            except SystemExit as exc:
                raise AssertionError((command, variant, argv, exc.code)) from exc
            command_parts = command.split()
            assert argv[: len(command_parts)] == command_parts, (
                command,
                variant,
                argv,
            )


def test_every_output_variant_binds_command_specific_handler_evidence():
    """Tier renderer tests compose only with an exact real-handler branch test."""
    repo_root = Path(__file__).resolve().parents[2]
    forbidden = {
        "tests/cli/test_cli_leaf_output_modes.py",
        "tests/cli/test_cli_state_matrix_contract.py",
        "tests/cli/test_dispatch_boundary.py",
    }
    for command, row in _load_matrix()["commands"].items():
        seen: set[tuple[str, ...]] = set()
        for variant, binding in row["output_variants"].items():
            tests = tuple(binding["handler_tests"])
            assert tests not in seen, (command, variant, tests)
            seen.add(tests)
            for nodeid in tests:
                assert nodeid.split("::", 1)[0] not in forbidden, (
                    command,
                    variant,
                    nodeid,
                )
                assert _test_nodeid_exists(repo_root, nodeid), (command, variant, nodeid)


def test_memory_surface_batch_accounts_for_all_state_dimensions():
    commands = _load_matrix()["commands"]
    assert BATCH_MEMORY_LEAVES <= commands.keys()
    for command in BATCH_MEMORY_LEAVES:
        row = commands[command]
        assert row["output_variants"], command
        assert set(row["dimensions"]) == DIMENSIONS, command
        for name, evidence in row["dimensions"].items():
            assert evidence.get("expectation", "").strip(), (command, name)
            tests = evidence.get("tests")
            not_applicable = evidence.get("not_applicable")
            assert bool(tests) ^ bool(not_applicable), (command, name)


def test_output_variants_bind_exact_live_machine_surface():
    commands = _load_matrix()["commands"]
    declared_machine = {
        command
        for command, row in commands.items()
        if any(
            binding["mode"] == "machine_data"
            for binding in row["output_variants"].values()
        )
    }
    assert INTERNAL_MACHINE_ONLY <= declared_machine
    assert declared_machine - INTERNAL_MACHINE_ONLY == set(
        machine.CONTRACTED | machine.UNSTABLE
    )


def test_every_output_variant_references_real_tty_and_captured_tests():
    repo_root = Path(__file__).resolve().parents[2]
    for command, row in _load_matrix()["commands"].items():
        for variant, binding in row["output_variants"].items():
            for tier in ("tty_tests", "captured_tests"):
                for nodeid in binding[tier]:
                    assert _test_nodeid_exists(repo_root, nodeid), (
                        command,
                        variant,
                        tier,
                        nodeid,
                    )


def test_every_leaf_interrupt_dimension_binds_its_own_dispatch_case():
    commands = _load_matrix()["commands"]
    for command, row in commands.items():
        expected = (
            "tests/cli/test_dispatch_boundary.py::"
            f"test_each_parser_leaf_keyboard_interrupt_exits_130[{_leaf_id(command)}]"
        )
        assert expected in row["dimensions"]["interrupt"].get("tests", []), command


def test_memory_matrix_keystore_and_disk_failure_claims_are_applicable():
    commands = _load_matrix()["commands"]
    for command in ENCRYPTED_STORE_LEAVES:
        locked_busy = commands[command]["dimensions"]["locked_busy"]
        assert KEYSTORE_EVIDENCE in locked_busy.get("tests", []), command
        assert "keystore" in locked_busy["expectation"].lower(), command
    eval_context = commands["memory eval-context"]["dimensions"]["locked_busy"]
    assert not eval_context.get("tests")
    assert "does not open" in eval_context["not_applicable"]

    for command in LOCAL_STORE_MUTATORS:
        external = commands[command]["dimensions"]["external_failure"]
        assert STORE_IO_EVIDENCE in external.get("tests", []), command
        assert "partial" in external["expectation"].lower(), command


def test_memory_matrix_cites_substantive_remediation_evidence():
    commands = _load_matrix()["commands"]
    assert {
        "tests/cli/test_cli_memory_output.py::"
        "test_capture_context_stale_index_warns_without_forcing_auto_refresh",
        "tests/cli/test_cli_memory_output.py::test_capture_context_schema_mismatch_is_degraded",
    } <= set(commands["memory capture-context"]["dimensions"]["drift"]["tests"])
    assert commands["memory export-training"]["dimensions"]["dependency_chain"][
        "tests"
    ] == [
        "tests/cli/test_cli_memory_output.py::"
        "test_memory_export_training_real_empty_store_emits_empty_jsonl"
    ]
    assert {
        "tests/memory/test_memory_cli.py::"
        "test_cmd_reclassify_all_supports_corpus_only_without_phantom_backup",
        "tests/memory/test_memory_cli.py::"
        "test_cmd_reclassify_all_supports_memory_only_with_real_backup",
    } <= set(commands["memory reclassify"]["dimensions"]["partial_state"]["tests"])
    assert (
        "tests/memory/test_memory_cli.py::"
        "test_cmd_reclassify_anchor_failure_reports_actual_split_state"
        in commands["memory reclassify"]["dimensions"]["interrupt"]["tests"]
    )
    preview_evidence = (
        "tests/cli/test_cli_memory_output.py::"
        "test_preview_memory_handler_disk_full_reports_read_only_exact_retry"
    )
    for command in PREVIEW_STORE_MUTATORS:
        external = commands[command]["dimensions"]["external_failure"]
        assert preview_evidence in external["tests"], command
        assert "preview" in external["expectation"].lower(), command
        assert "without --apply" in external["expectation"].lower(), command


def test_every_referenced_test_nodeid_exists():
    repo_root = Path(__file__).resolve().parents[2]
    for command, row in _load_matrix()["commands"].items():
        for name, evidence in row["dimensions"].items():
            for nodeid in evidence.get("tests", []):
                assert _test_nodeid_exists(repo_root, nodeid), (command, name, nodeid)


def test_nodeid_validation_requires_real_test_functions(tmp_path):
    test_file = tmp_path / "tests" / "test_example.py"
    test_file.parent.mkdir()
    test_file.write_text(
        "def test_top_level():\n    pass\n\n"
        "class TestGroup:\n"
        "    def test_method(self):\n        pass\n",
        encoding="utf-8",
    )

    assert _test_nodeid_exists(tmp_path, "tests/test_example.py::test_top_level")
    assert _test_nodeid_exists(
        tmp_path, "tests/test_example.py::TestGroup::test_method"
    )
    assert not _test_nodeid_exists(tmp_path, "tests/test_example.py::test_missing")
    assert not _test_nodeid_exists(
        tmp_path, "tests/test_example.py::TestGroup::test_missing"
    )


def test_cli_modules_have_no_unclassified_direct_output_calls():
    """Human chrome uses term; plain data uses the explicit data emitter."""
    cli_root = Path(__file__).resolve().parents[2] / "src" / "daecore" / "cli"
    allowed = {"data.py", "machine.py"}
    offenders: list[str] = []
    for path in sorted(cli_root.glob("*.py")):
        if path.name in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                offenders.append(f"{path.name}:{node.lineno}:print")
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != "write":
                continue
            owner = node.func.value
            if (
                isinstance(owner, ast.Attribute)
                and isinstance(owner.value, ast.Name)
                and owner.value.id == "sys"
                and owner.attr in {"stdout", "stderr"}
            ):
                offenders.append(f"{path.name}:{node.lineno}:sys.{owner.attr}.write")
    assert not offenders, "direct output calls require classification:\n" + "\n".join(offenders)
