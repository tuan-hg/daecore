"""Package-layering contract — the tree structure is an enforced invariant.

``ALLOWED`` records each package's permitted module-level non-leaf imports.
Relative imports (``from ..cli import data``) resolve to the same edges as
absolute ones. Root leaf modules (``ROOT_LEAVES``) are freely importable
and are asserted to import no daecore code themselves, so they never appear
as targets in the table. The one exception is ``relay``: the stdlib-only
wire-contract owner imports nothing, and other leaves may import it so home
resolution and the time/integrity validators have a single definition the
published relay copy also runs. Lazy imports remain available for optional
dependencies.

A new module-level edge outside this table is an architecture change, not a
convenience: update the table AND docs/ARCHITECTURE.md ("Package layering")
in the same commit, deliberately. The table is also checked in the reverse
direction — an ``ALLOWED`` entry with no live edge must be removed, so the
contract can never drift into aspiration. Function-local imports stay outside
this table; ``tests/architecture/test_import_edges.py`` ratchets the ones whose
reverse is a module-level edge.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

from tests.architecture import _census

SRC = Path(__file__).resolve().parents[2] / "src" / "daecore"

# Root modules with zero daecore imports; leaves stay out of the edge table.
# The census owns the set so this guard and the function-local edge ratchet
# describe one layering.
ROOT_LEAVES = _census.ROOT_LEAVES

# Leaves other leaves may import at module level. Each must itself import no
# daecore code at all, so leaf-to-leaf edges cannot form a cycle.
LEAF_IMPORTABLE_LEAVES = {"document_formats", "relay"}

# package -> non-leaf packages it may import at module level. Every entry is
# justified by a live edge (the reverse check enforces it); the comment names
# the load-bearing dependency, not every file.
ALLOWED: dict[str, set[str]] = {
    # The root package exposes only lightweight version metadata.
    # Discovery walker + config schema feed classify_workspace/build_config_data.
    "admission": {"config"},
    # Assurance owns the durable contract/ledger/repair control plane;
    # admitted mutations bind the shared operation authority.
    "assurance": {"operations"},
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
        "work",
    },
    # Operator plane: CLI may wire to any subsystem it fronts. Sentinel
    # probes are call-time imports now — no module-level edge remains.
    # package_install: the update verb resolves runtime executables through
    # the installer's pip helper at module level (cli/update_commands.py).
    "cli": {
        "assurance",
        "backup",
        "config",
        "daemon",
        "doctor",
        "memory",
        "operations",
        "package_install",
        "reports",
        "retrieval",
        "security",
        "setup",
        "status",
        "storage",
        "sync",
        "transfer",
    },
    # storage.schema identity/hash primitives (passage_content_hash,
    # stable_qrel_target_id) anchor geometry identity to the persisted layout.
    "chunking": {"storage"},
    # Configuration publishes its bounded health provider through assurance.
    "config": {"assurance"},
    # Maintenance fence, manifest, adjudication, and background schedulers
    # bind admitted operation contexts and policy descriptors. Daemon health
    # is projected through assurance using observability evidence.
    "daemon": {"assurance", "observability", "operations", "retrieval", "work"},
    # Doctor reads durable assurance evidence for the fast tier and owns the
    # explicit backup-backed Deep proof session. Feature-specific probes are
    # function-scoped so importing Doctor stays neutral.
    "doctor": {"assurance", "backup"},
    "eval": {"memory", "retrieval"},
    # memory: CLASSIFIER_FACETS in classifier — one half of the
    # documented memory<->inference pair (see 'memory' below).
    "inference": {"assurance", "memory", "observability", "storage", "work"},
    # inference: native_import's classifier warmup — the other half of the
    # documented cycle. Both halves import leaf-ward at runtime; breaking the
    # cycle needs the facet constants extracted, tracked as future work.
    # operations: guarded store writers require admitted operation authority.
    # chunking: native parsing shares the pure structural header-boundary validator.
    "memory": {"assurance", "chunking", "inference", "operations", "storage", "workspace"},
    # Event continuity publishes its own bounded assurance provider.
    "observability": {"assurance"},
    # resource_posture reads the inference memory probe (accelerator) and the
    # pure residency decision to classify whether a refresh fits the live lane or
    # must escalate to the offline fence — a downward dependency on the inference
    # compute layer, matching memory / retrieval / doctor. No real import cycle:
    # it reaches inference.{accelerator,residency}, neither of which imports
    # operations.
    "operations": {"inference"},
    # Structural atom emission: parsers hand structural units to the chunking
    # geometry that projects them into passages.
    "parsers": {"chunking"},
    "retrieval": {
        "assurance",
        "config",
        "inference",
        "memory",
        "observability",
        "parsers",
        "storage",
    },
    "server": {
        "config",
        "daemon",
        "mcp",
        "memory",
        "observability",
        "retrieval",
        "storage",
        "workspace",
    },
    # operations: host/configuration mutation guards on setup writers. The
    # setup shell's use of the CLI's designed-verb parser and data rendering
    # is call-time only (cli fronts setup at module level); the reverse pair
    # is recorded in tests/architecture/_baselines, not admitted here.
    "setup": {
        "agent_use",
        "assurance",
        "memory",
        "work",  # Frozen approved sources hold reader leases until apply/cancel.
        "observability",
        "operations",
        "security",
        "sentinel",
    },
    "sync": {"daemon", "memory", "workspace"},
    # Continuity transfer publishes through the offline fence; its recovery
    # adapter binds the journal-bound rollback-snapshot primitives, while its
    # wire validator uses memory's canonical record/reference rules.
    "transfer": {"memory", "operations", "work"},
    # operations: canonical-store and recovery-artifact guards on writers.
    "storage": {"assurance", "operations", "work"},
}


def _daecore_imports(path: Path) -> set[str]:
    """Absolute ``daecore.*`` targets of every module-level import, relative
    spellings resolved against the importing module's package. The census
    owns the walk (compound module-level blocks included, function and class
    bodies excluded) so this guard and the function-local edge ratchet count
    one module-level order."""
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
                imports = {
                    target for target in _daecore_imports(path)
                    if target != own
                    and not target.startswith(f"{own}.")
                    and target not in shared
                }
                self.assertEqual(
                    imports,
                    set(),
                    f"root leaf {path.relative_to(SRC).as_posix()} must not import "
                    f"daecore code outside itself at module level; "
                    f"found: {sorted(imports)}",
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

if __name__ == "__main__":
    unittest.main()
