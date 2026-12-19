"""Package-layering contract — the tree structure is an enforced invariant.

``ALLOWED`` records each package's permitted module-level non-leaf imports.
Relative imports (``from ..cli import data``) resolve to the same edges as
absolute ones. Root leaf modules (``ROOT_LEAVES``) are freely importable
and are asserted to import no daecore code themselves beyond the leaves in
``LEAF_IMPORTABLE_LEAVES``, which import nothing at all, so leaves never
appear as targets in the table. Those shared leaves are ``relay_support`` (the
stdlib-only modules the published relay copy is generated from, so home
resolution and the time/integrity validators have one definition),
``runtime_use`` (stdlib process admission shared with the standalone launchers),
``document_formats``, ``_exclusive_lock`` (the lock primitive the root lock
modules share), ``evidence_identity`` (the reference grammar
``chunk_identity`` builds on), ``exit_codes`` (the exit-code vocabulary the
shared verb parser in ``term`` exits with) and ``live_output`` (where ``term``
registers how a direct terminal writer suspends its live rows, so model
downloads never import ``term``) and ``stage_timings`` (the stdlib-only stage
clock, so the code that reads a file can mark its own stage without importing
``observability``). Lazy imports remain available for optional
dependencies, but a leaf's call-time imports may reach other leaves only: a
root module that needs a package at call time is not a leaf, and the
packages that import it are listed in the table.

A new module-level edge outside this table is an architecture change, not a
convenience: update this table deliberately and keep the reader-facing overview
at docs/architecture/README.md accurate. This table owns the detailed import
rules. It is also checked in the reverse
direction — an ``ALLOWED`` entry with no live edge must be removed, so the
contract can never drift into aspiration. Function-local imports stay outside
this table; where one closes a loop between packages,
``tests/architecture/test_import_loops.py`` holds the pair to an approved list and
``tests/architecture/test_import_edges.py`` holds it to the files that carry it.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.architecture import _census, _import_graph

SRC = Path(__file__).resolve().parents[2] / "src" / "daecore"

# Root modules that import no daecore code beyond LEAF_IMPORTABLE_LEAVES at
# module level and no package at call time; leaves stay out of the edge table.
# The census owns the set.
ROOT_LEAVES = _census.ROOT_LEAVES

# Leaves other leaves may import at module level. The only foundation edges
# among these leaves are named below; the import-loop guard also checks them.
LEAF_IMPORTABLE_LEAVES = {
    "_exclusive_lock", "digests", "disk_capacity", "document_formats", "evidence_identity", "exception_text", "exit_codes", "file_probe", "file_read", "input_budget",
    "live_output", "named_references", "private_files", "relay_support", "runtime_use", "sqlite_identity", "sqlite_space",
    "stage_timings",
}

# Strict observations are stdlib-only, below both custody and its standalone
# relay consumers. Runtime admission is also stdlib-only and cannot import
# its relay callers; its standalone control helpers are generated from them.
LEAF_FOUNDATIONS = {
    # Readers use the shared byte decoder and convert authored timestamps to UTC before taking the day.
    'documents': {'text_decoding', 'time_utils'},
    # The eligibility survey selects corpus files with the shared walker and the workspace's ignore rules.
    'filesystem_walk': {'_walk_scratch'},
    'eligibility': {'filesystem_walk', 'ignore_policy', 'source_capture', '_walk_scratch', '_windows_directory'},
    # Coverage proofs reuse the ignore matcher and name eligibility rules.
    'name_coverage': {'ignore_policy', 'name_presence'},
    # Name observations decode the same marked Unicode as imported text.
    'name_presence': {'text_decoding'},
    # The fields of exact reads name link kinds, directions and citation conditions.
    'read_vocabulary': {'link_contract'},
    'input_budget': {'disk_capacity'},
    # Extraction leaves Daecore's own record ids out of the code names it finds.
    'named_references': {'document_formats', 'evidence_identity'},
    'private_files': {'file_probe'},
    'relay_payload': {'file_probe'},
    'relay_support': {'file_probe', 'runtime_use'},
    'sqlite_space': {'sqlite_identity'},
}

# package -> non-leaf packages it may import at module level. Every entry is
# justified by a live edge (the reverse check enforces it); the comment names
# the load-bearing dependency, not every file.
ALLOWED: dict[str, set[str]] = {
    # Serving and installation both activate the selected runtime's measured document reader.
    "(root):decoder_activation": {"document_extraction"},
    # Runtime access enrollment journals its grants and operates the native decoder profile.
    "(root):decoder_installation": {"_atomic_file", "decoder_tree", "document_extraction", "operation_files"},
    "(root):decoder_tree": {"operation_files"},
    # Shared root helpers that reach managed work are not leaves. Every
    # module-level caller declares the dependency below.
    "(root):corpus_pause": {"_atomic_file"},
    # The installer runs uv without a console window and reports its output.
    "(root):package_install": {"subprocesses", "runtime_enrollment"},
    # A handover builds a runtime through the installer, from a release or a source build,
    # and draws on the install screen the handover file owns.
    "(root):release_install": {"__version__", "_handover", "package_build", "package_install", "runtime_enrollment",
                               "source_build"},
    # A local update's wheels are built before any runtime exists for that code.
    "(root):source_build": {"_atomic_file", "package_build", "package_install", "subprocesses"},
    # Source-wheel provenance is shared by update and the evaluation freezer.
    "(root):package_build": {"_atomic_file"},
    # Assurance binds admitted repairs to the shared operation authority.
    "assurance": {"operations"},
    # The built-in assembly composes the shipped features' declarations,
    # providers, census and repairs over the framework; its repair recipes
    # bind the operation registry.
    "assurance_runtime": {"assurance", "operations"},
    # Canonical checkpoints cover memory plus assurance state. Restore owns
    # the daemon fence and storage publication boundary; operations provides
    # journal-bound rollback-snapshot integrity primitives, while security
    # derives the keys needed to inspect encrypted checkpoint members.
    "backup": {
        "assurance",
        "daemon",
        "memory",
        "operations",
        "security",
        "storage",
        "operation_files",
    },
    # Operator plane: CLI may wire to any subsystem it fronts. Sentinel
    # probes are call-time imports now — no module-level edge remains.
    # package_install: the update verb resolves runtime executables through
    # the installer's helper at module level (cli/commands/update/).
    "cli": {
        "backup",
        "config",
        "daemon",
        "doctor",
        "evidence_dates",  # Shared captured-date meanings and calendar display.
        "memory",
        "package_build",
        "package_install",
        "retrieval",
        "setup",
        "status",
        "storage",
        "subprocesses",  # Update and relocation start child processes without a window.
        "sync",
        "transfer",
        "workspace",
    },
    # The capability sits below everything that reads it: one managed choice,
    # its vocabulary and what a label means. It reaches the model only at call time.
    "classifier": {"_atomic_file"},
    # Geometry and storage share their persisted hash recipes through chunk_identity.
    "chunking": set(),
    # Configuration declares its bounded health contract through assurance.
    "config": {"_atomic_file", "assurance"},
    # Maintenance fence, manifest, adjudication, and background schedulers
    # bind admitted operation contexts and policy descriptors. Daemon health
    # is projected through assurance using observability evidence.
    "daemon": {
        "package_install",  # Runtime custody resolves portable executable layouts through the installer owner.
        "runtime_enrollment",  # A managed runtime's process-use record has one owner the installer shares.
        "classifier",  # One managed choice owns install/remove and worker fencing.
        "(root)",  # The update proof names the package version and source it checks.
        "_atomic_file",
        "assurance",
        "home_pointer",  # Relocation records the moved home as the location.
        "memory",  # The classifier transition executes memory's owed-transition plan.
        "observability",
        "operations",
        "retrieval",
        "storage",  # Relocation verifies filesystem safety.
        "subprocesses",
        "operation_files",
        "workspace",  # Offline refresh recovery completes publication for the registry.
    },
    # The running daemon: startup resolves the installation authority, verifies
    # the master key and the home's filesystem, and publishes the version it runs.
    "daemon_process": {
        "(root)",  # Startup and shutdown record the package version.
        "config",
        "daemon",  # Startup and shutdown identify the runtime that serves.
        "retrieval",  # Name observation follows the name history's epoch.
        "security",
        "storage",
    },
    # Doctor owns the backup-backed proof session. Feature-specific probes
    # are function-scoped so importing Doctor stays neutral.
    "doctor": {"assurance", "assurance_runtime", "backup"},
    # Native decoders run in bounded child processes with managed projection files.
    "document_extraction": {"_atomic_file", "subprocesses", "operation_files"},
    "inference": {"_atomic_file", "assurance", "classifier", "observability", "storage", "subprocesses", "operation_files",
                  "request_deadline"},  # Caller expiry cannot become model degradation.
    # operations: guarded store writers require admitted operation authority.
    "memory": {
        "assurance", "chunking", "classifier", "evidence_dates",
        "observability",  # The store lease records how long each operation held it.
        "operations", "storage", "workspace", "request_deadline",  # Passive reads share the request's stop.
    },
    # Event continuity publishes its own bounded assurance provider.
    "observability": {"assurance"},
    # Read models compose persisted source state; observers never own syncing.
    "status": {"sync", "observability", "request_deadline"},  # One stop covers every memory-health section.
    # operations: resource posture rewrites a refresh that does not fit the
    # live lane to the offline operation type from the operation registry.
    "retrieval": {
        "assurance",
        "chunking",  # Builds pack each file a document reader read into passages.
        "classifier",  # What the classifier reads, and what a label means.
        "config",
        "document_extraction",  # Source resolution must propagate decoder faults, preserving membership.
        "file_watch",  # Build and daemon observers share native handle ownership.
        "evidence_dates",  # Source observation and authored dates share one vocabulary.
        "inference",
        "memory",
        "observability",
        "operations",
        "request_deadline",  # Shared loads spend the caller's original budget.
        "storage",
        "subprocesses",
    },
    "server": {
        "classifier",  # Select the advertised application, and read what a label means.
        "agent_use",  # Immutable capabilities select registration and request-local guidance.
        "enablement",  # Frozen reads revoke on the live operator kill switch.
        "evidence_dates",  # Every read retains and renders the captured date facts.
        "file_watch",  # The same observer constructor serves live and build watchers.
        "operations",  # The frozen facade consumes the negotiated read capability.
        "config",
        "daemon",
        "inference",  # The query-embedder warmup selects the query path's execution providers.
        "memory",
        "observability",
        "request_deadline",  # One deadline spans admission, execution and dependent reads.
        "retrieval",
        "storage",
        "workspace",
    },
    # operations: host/configuration mutation guards on setup writers.
    "setup": {
        "retrieval",  # Install refresh and recovery share the resolved source snapshot codec.
        "_atomic_file",
        "agent_use",
        "assurance",
        "config",  # Setup parses its plane through the configuration interface.
        "memory",
        "operation_files",  # Frozen approved sources hold reader leases until apply/cancel.
        "observability",  # Host-integration health reads write-audit model evidence.
        "operations",
        "security",
        "sentinel",
        "storage",  # The install preflight uses storage's filesystem virtualization probe.
        "subprocesses",  # The approved-refresh worker runs without a window.
    },
    "sync": {"_atomic_file", "daemon", "memory", "workspace"},
    # Export manifests use the workspace owner's portable project descriptors.
    # Import validates canonical records, publishes under the offline fence,
    # and runs its verifier in a fresh process.
    "transfer": {"memory", "operations", "subprocesses", "operation_files", "workspace"},
    # operations: canonical-store and recovery-artifact guards on writers.
    "storage": {"_atomic_file", "assurance", "evidence_dates", "operations", "operation_files",
                "request_deadline"},  # Reader waits do not import their server caller.
    # Workspace identity reads git without a console window.
    "workspace": {"subprocesses"},
}


def _daecore_imports(path: Path) -> set[str]:
    """Absolute ``daecore.*`` targets of every module-level import, relative
    spellings resolved against the importing module's package. The census
    owns the walk (compound module-level blocks included, function and class
    bodies excluded)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in _census.iter_module_level_statements(tree.body):
        if isinstance(node, ast.Import | ast.ImportFrom):
            found.update(_census.resolve_import_target(path, node))
    return found


def _target_package(target: str) -> str:
    parts = target.split(".")
    return parts[1] if len(parts) > 1 else "(root)"


def _leaf_paths(leaf: str) -> list[Path]:
    """A root leaf is a single module file or a package directory."""
    pkg = SRC / leaf
    if pkg.is_dir():
        return sorted(pkg.rglob("*.py"))
    module = SRC / f"{leaf}.py"
    return [module] if module.exists() else []


def _source_package(py: Path) -> str:
    rel = py.relative_to(SRC)
    return rel.parts[0] if len(rel.parts) > 1 else f"(root):{rel.stem}"


def _is_leaf_source(py: Path) -> bool:
    """Whether a source file belongs to a root leaf, in module or package form."""
    package = _source_package(py)
    return package in ROOT_LEAVES or (
        package.startswith("(root):") and package.split(":")[1] in ROOT_LEAVES
    )


def _collect_edges() -> dict[tuple[str, str], set[str]]:
    """(source package, target package) -> source files carrying the edge."""
    edges: dict[tuple[str, str], set[str]] = {}
    for py in sorted(SRC.rglob("*.py")):
        src_pkg = _source_package(py)
        if _is_leaf_source(py):
            continue  # leaves are asserted separately
        for target in _daecore_imports(py):
            dst_pkg = _target_package(target)
            if dst_pkg in ROOT_LEAVES:
                continue
            if dst_pkg == src_pkg:
                continue
            edges.setdefault((src_pkg, dst_pkg), set()).add(py.relative_to(SRC).as_posix())
    return edges


def test_root_leaves_import_no_daecore():
    for leaf in sorted(ROOT_LEAVES):
        paths = _leaf_paths(leaf)
        assert paths, f"ROOT_LEAVES names a missing module/package: {leaf}"
        for path in paths:
            # A leaf that grew into a package may import its OWN
            # submodules (facade assembly) — that stays inside the leaf
            # and is not a layering edge. A leaf may also import the
            # leaves in LEAF_IMPORTABLE_LEAVES, which import nothing
            # themselves. Every other daecore.* import remains forbidden.
            own = f"daecore.{leaf}"
            shared = {
                f"daecore.{name}"
                for name in LEAF_IMPORTABLE_LEAVES
                if leaf not in LEAF_IMPORTABLE_LEAVES
            }
            shared.update(f'daecore.{name}' for name in LEAF_FOUNDATIONS.get(leaf, set()))
            imports = {
                target for target in _daecore_imports(path)
                if target != own
                and not target.startswith(f"{own}.")
                and not any(target == name or target.startswith(f"{name}.") for name in shared)
            }
            assert imports == set(), (
                f"root leaf {path.relative_to(SRC).as_posix()} must not import "
                f"daecore code outside itself at module level; "
                f"found: {sorted(imports)}"
            )


def _is_module(name: str) -> bool:
    """Whether ``daecore.<name>`` is a module or package, not a name the root package exports."""
    return (SRC / name).is_dir() or (SRC / f"{name}.py").exists()


def test_root_leaves_reach_no_package_at_call_time():
    """A leaf's call-time imports may reach other leaves, never a package.

    The deferred-pair guards record only imports that close a loop, so a
    package import hidden in a leaf's function body, or a string route in a
    leaf, could go unchecked. Typing-only imports count, as they do at module
    level. A module that needs a package is not a leaf, and the packages that
    import it belong in ``ALLOWED``. Names the root package exports (only the
    version) count as the root, which imports leaves alone.
    """

    def reached_package(target: str) -> str | None:
        package = _target_package(target)
        if package in ROOT_LEAVES or package == "(root)" or not _is_module(package):
            return None
        return package

    reached: dict[str, set[str]] = {}
    for leaf in sorted(ROOT_LEAVES):
        for path in _leaf_paths(leaf):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            module_level = set(_census.iter_module_level_statements(tree.body))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Import | ast.ImportFrom) or node in module_level:
                    continue
                for target in _census.resolve_import_target(path, node):
                    package = reached_package(target)
                    if package:
                        reached.setdefault(path.relative_to(SRC).as_posix(), set()).add(package)
    for _route, path, target, _deferred in _import_graph.string_route_edges():
        package = reached_package(target) if _is_leaf_source(path) else None
        if package:
            reached.setdefault(path.relative_to(SRC).as_posix(), set()).add(package)
    assert reached == {}, (
        "root leaves reach packages at call time, so they are not leaves: "
        + "; ".join(f"{path} -> {sorted(packages)}" for path, packages in sorted(reached.items()))
    )


def test_only_the_package_init_imports_the_version_module():
    """Code reads the version as ``daecore.__version__``; the package's own
    ``__init__`` is the one importer of ``daecore._version``."""
    importers = set()
    for path in _census.source_python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import | ast.ImportFrom) and "daecore._version" in (
                _census.resolve_import_target(path, node)
            ):
                importers.add(path.relative_to(SRC).as_posix())
    for _route, path, target, _deferred in _import_graph.string_route_edges():
        if target == "daecore._version":
            importers.add(path.relative_to(SRC).as_posix())
    assert importers == {"__init__.py"}, (
        f"read daecore.__version__ instead of importing daecore._version: {sorted(importers)}"
    )


def test_module_level_edges_match_allowed_table():
    edges = _collect_edges()
    observed: dict[str, set[str]] = {}
    for (src_pkg, dst_pkg), _files in edges.items():
        observed.setdefault(src_pkg, set()).add(dst_pkg)

    unexpected = []
    for (src_pkg, dst_pkg), files in sorted(edges.items()):
        if dst_pkg not in ALLOWED.get(src_pkg, set()):
            unexpected.append(f"  '{src_pkg}' -> '{dst_pkg}'  via {sorted(files)}")
    stale = []
    for src_pkg, dsts in sorted(ALLOWED.items()):
        for dst_pkg in sorted(dsts - observed.get(src_pkg, set())):
            stale.append(f"  '{src_pkg}' -> '{dst_pkg}' (no live edge — remove)")

    problems = ""
    if unexpected:
        problems += "\nEdges not in ALLOWED (new architecture edges?):\n" + "\n".join(
            unexpected
        )
    if stale:
        problems += "\nStale ALLOWED entries:\n" + "\n".join(stale)
    assert not problems, problems


def _table_cycles(allowed: dict[str, set[str]]) -> list[list[str]]:
    graph = {package: set(targets) for package, targets in allowed.items()}
    for targets in allowed.values():
        for target in targets:
            graph.setdefault(target, set())
    return [
        sorted(component)
        for component in _census.strongly_connected_components(graph)
        if len(component) > 1
    ]


def test_the_allowed_table_has_no_cycle():
    # The table matches the live module-level edges, so an acyclic table
    # means no package reaches itself through module-level imports.
    assert _table_cycles(ALLOWED) == []


def test_a_cycle_in_the_table_is_found():
    assert _table_cycles({"memory": {"inference"}, "inference": {"storage", "memory"}}) == [
        ["inference", "memory"],
    ]


# A patch target or import_module name ("daecore.relay.tcp_alive") and code run in a child interpreter
# ("from daecore.relay import ...") name the generated relay as a string.
_GENERATED_RELAY_STRING = re.compile(r"^daecore\.relay(?:\.|$)|\b(?:from|import)\s+daecore\.relay\b")
# The installation verifier reads the public contracts of the relay artifact installed in its rehearsal runtime,
# from that runtime's own interpreter.
_RELAY_ARTIFACT_READERS = frozenset({
    "scripts/installation_verifier/runner.py",
    "scripts/installation_verifier/update_drills.py",
})


def test_nothing_imports_the_generated_relay():
    """Code imports the relay's source modules; the generated relay is only launched or loaded by path.

    Importing ``daecore.relay`` would load a second copy of the relay's state (its secret cache, election
    lock and exception classes) beside the source modules package code uses, and a test patching one copy
    would silently miss the other. String targets count: a patch of the generated copy misses every caller.
    """
    found = []
    for root in ("src", "tests", "scripts"):
        for path in sorted((_census.REPO / root).rglob("*.py")):
            relative = path.relative_to(_census.REPO)
            if _census._EXCLUDED_PARTS.intersection(relative.parts):
                continue
            strings_allowed = relative.as_posix() in _RELAY_ARTIFACT_READERS or relative.parts[:2] == (
                "tests", "architecture",
            )
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if not strings_allowed and _GENERATED_RELAY_STRING.search(node.value):
                        found.append(f"{relative.as_posix()}:{node.lineno}")
                    continue
                if not isinstance(node, ast.Import | ast.ImportFrom):
                    continue
                if getattr(node, "level", 0) and not path.is_relative_to(SRC):
                    continue  # a relative import outside the package cannot name it
                if "daecore.relay" in _census.resolve_import_target(path, node):
                    found.append(f"{relative.as_posix()}:{node.lineno}")
    assert found == [], f"import or patch the relay_support modules instead: {found}"
