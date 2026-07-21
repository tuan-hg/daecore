"""Package-layering contract — the tree structure is an enforced invariant.

``ALLOWED`` maps each daecore package to the NON-LEAF packages it may import
at MODULE level. Root leaf modules (``ROOT_LEAVES``) are freely importable
and are asserted to import no daecore code themselves, so they never appear
as targets in the table. Function-scoped (lazy) imports are exempt by
design: they are the sanctioned pattern for startup latency and optional
heavy dependencies.

A new module-level edge outside this table is an architecture change, not a
convenience: update the table AND docs/ARCHITECTURE.md ("Package layering")
in the same commit, deliberately. The table is also checked in the reverse
direction — an ``ALLOWED`` entry with no live edge must be removed, so the
contract can never drift into aspiration.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "daecore"

# Root modules with zero daecore imports of their own. Importing a leaf
# creates no layering risk, so leaves are excluded from the edge table.
ROOT_LEAVES = {
    "_atomic_file",
    "_branding",
    "_exclusive_lock",
    "_integrity",
    "_version",
    "envconf",
    "paths",
    "sqlite_identity",
    "term",
    "time_utils",
}

# package -> non-leaf packages it may import at module level. Every entry is
# justified by a live edge (the reverse check enforces it); the comment names
# the load-bearing dependency, not every file.
ALLOWED: dict[str, set[str]] = {
    # Public API facade: `daecore.Daecore` wraps MemoryStore.
    "(root):__init__": {"memory"},
    # Discovery walker + config schema feed classify_workspace/build_config_data.
    "admission": {"auto_init", "config"},
    "agentic": {"observability", "retrieval"},
    # Snapshots and restores MemoryStore stores; operations: the shared
    # journal-bound rollback-snapshot integrity primitives
    # (operations.rollback_snapshot) back the restore recovery adapter.
    "backup": {"memory", "operations"},
    # Operator plane: the CLI may wire to any subsystem it fronts.
    "cli": {
        "admission",
        "agent_use",
        "backup",
        "config",
        "daemon",
        "memory",
        "observability",
        "operations",
        "security",
        "setup",
        "storage",
        "store",
    },
    # Maintenance fence, manifest, adjudication, and background schedulers
    # bind admitted operation contexts and policy descriptors.
    "daemon": {"operations"},
    # Operator plane: doctor inspects daemon/inference/setup state; the index
    # check resolves the generational pointer (storage.index_generations)
    # before probing index health.
    "doctor": {"agent_use", "daemon", "inference", "sentinel", "setup", "storage"},
    "eval": {"memory", "retrieval", "salience"},
    # memory: CLASSIFIER_FACETS in comprehension_classifier — one half of the
    # documented memory<->inference pair (see 'memory' below).
    "inference": {"memory", "observability"},
    # inference: native_import's classifier warmup — the other half of the
    # documented cycle. Both halves import leaf-ward at runtime; breaking the
    # cycle needs the facet constants extracted, tracked as future work.
    # operations: guarded store writers require admitted operation authority.
    "memory": {"inference", "observability", "operations", "storage"},
    # resource_posture reads the inference memory probe (accelerator) and the
    # pure residency decision to classify whether a refresh fits the live lane or
    # must escalate to the offline fence — a downward dependency on the inference
    # compute layer, matching memory / retrieval / doctor. No real import cycle:
    # it reaches inference.{accelerator,residency}, neither of which imports
    # operations.
    "operations": {"inference"},
    "retrieval": {
        "config",
        "inference",
        "memory",
        "observability",
        "parsers",
        "storage",
    },
    "salience": {"config", "memory", "retrieval"},
    "server": {
        "agentic",
        "config",
        "daemon",
        "mcp",
        "memory",
        "observability",
        "retrieval",
        "storage",
        "workspace",
    },
    # operations: key-material mutation guards on the keystore writers.
    "security": {"operations"},
    # operations: host/configuration mutation guards on setup writers.
    "setup": {"agent_use", "config", "observability", "operations", "sentinel"},
    # detect.py's MEMORY_SCHEMA_VERSION compat probe ONLY — pinned by
    # test_storage_memory_edge_is_schema_version_only.
    # operations: canonical-store and recovery-artifact guards on writers.
    "storage": {"memory", "operations"},
    "ui": {"config", "observability", "storage"},
}


def _iter_module_level_stmts(body):
    """Module-level statements, descending into if/try blocks (TYPE_CHECKING,
    guarded imports) but never into function or class bodies."""
    for node in body:
        yield node
        if isinstance(node, ast.If):
            yield from _iter_module_level_stmts(node.body)
            yield from _iter_module_level_stmts(node.orelse)
        elif isinstance(node, ast.Try):
            yield from _iter_module_level_stmts(node.body)
            for handler in node.handlers:
                yield from _iter_module_level_stmts(handler.body)
            yield from _iter_module_level_stmts(node.orelse)
            yield from _iter_module_level_stmts(node.finalbody)


def _daecore_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in _iter_module_level_stmts(tree.body):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "daecore" or alias.name.startswith("daecore."):
                    found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "daecore":
                found.update(f"daecore.{alias.name}" for alias in node.names)
            elif mod.startswith("daecore."):
                found.add(mod)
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


def _collect_edges() -> dict[tuple[str, str], set[str]]:
    """(source package, target package) -> source files carrying the edge."""
    edges: dict[tuple[str, str], set[str]] = {}
    for py in sorted(SRC.rglob("*.py")):
        src_pkg = _source_package(py)
        if src_pkg in ROOT_LEAVES or (
            src_pkg.startswith("(root):") and src_pkg.split(":")[1] in ROOT_LEAVES
        ):
            continue  # leaves (module or package form) asserted separately
        for target in _daecore_imports(py):
            dst_pkg = _target_package(target)
            if dst_pkg in ROOT_LEAVES:
                continue
            if dst_pkg == src_pkg:
                continue
            edges.setdefault((src_pkg, dst_pkg), set()).add(py.relative_to(SRC).as_posix())
    return edges


class LayeringContractTests(unittest.TestCase):
    def test_root_leaves_import_no_daecore(self):
        for leaf in sorted(ROOT_LEAVES):
            paths = _leaf_paths(leaf)
            self.assertTrue(paths, f"ROOT_LEAVES names a missing module/package: {leaf}")
            for path in paths:
                imports = _daecore_imports(path)
                self.assertEqual(
                    imports,
                    set(),
                    f"root leaf {path.relative_to(SRC).as_posix()} must not import "
                    f"daecore code at module level; found: {sorted(imports)}",
                )

    def test_module_level_edges_match_allowed_table(self):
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
        self.assertFalse(problems, problems)

    def test_memory_never_imports_eval(self):
        offenders = {
            (s, d): f for (s, d), f in _collect_edges().items() if s == "memory" and d == "eval"
        }
        self.assertEqual(
            offenders,
            {},
            "daecore.memory must never import daecore.eval at module level "
            "(import cycle + eager eval cost on `import daecore.memory`)",
        )

    def test_storage_memory_edge_is_schema_version_only(self):
        # storage may know memory's schema VERSION (compat detection) and
        # nothing else — anything more inverts the storage<-memory layering.
        offenders: list[str] = []
        for py in sorted((SRC / "storage").rglob("*.py")):
            for target in _daecore_imports(py):
                if not target.startswith("daecore.memory"):
                    continue
                tree = ast.parse(py.read_text(encoding="utf-8"))
                names: set[str] = set()
                for node in _iter_module_level_stmts(tree.body):
                    if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                        "daecore.memory"
                    ):
                        names.update(alias.name for alias in node.names)
                if py.name != "detect.py" or names - {"MEMORY_SCHEMA_VERSION"}:
                    offenders.append(f"{py.relative_to(SRC).as_posix()} imports {sorted(names)}")
        self.assertEqual(
            offenders,
            [],
            f"storage may import only MEMORY_SCHEMA_VERSION, only in detect.py: {offenders}",
        )


if __name__ == "__main__":
    unittest.main()
