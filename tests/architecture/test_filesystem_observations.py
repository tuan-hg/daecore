"""Safety owners must not mistake a suppressed filesystem error for absence.

This boundary covers custody, recovery, source publication and assurance. It
does not outlaw optional executable discovery or require an existence check
before an operation: direct reads with FileNotFoundError handling are valid.
"""
from __future__ import annotations

import ast

from tests.architecture import _census

# Package boundaries stay protected when new modules join them. Root modules
# and mixed packages name only owners whose decisions require observation.
SAFETY_OWNERS = (
    'backup/', 'storage/', 'transfer/', 'assurance/integrity/', 'assurance/intent.py', 'assurance/campaign.py',
    'assurance_runtime/authority.py', 'config/application.py', 'config/loader.py',
    'memory/canonical/', 'memory/store.py', 'memory/forget.py',
    'memory/native_import/', 'memory/assurance_provider.py',
    'operations/rollback_snapshot.py', 'operations/tree_snapshot.py', 'security/key_material/', 'security/posture.py',
    'workspace/registry.py', 'workspace/_registry', 'workspace/recovery.py', 'workspace/reattach.py', 'workspace/intake', 'workspace/moved_folder.py',
    'retrieval/build/', 'retrieval/assurance_provider/', 'retrieval/rebuild.py',
    'retrieval/workspace_resolution.py', 'retrieval/watch_specs.py', 'parsers/__init__.py',
    'daemon/activation.py', 'daemon/candidate_checks.py', 'daemon/update/', 'daemon/release_notices.py',
    'daemon/runtime_install.py',
    'daemon/uninstall_barrier.py', 'daemon/uninstall_transaction.py', 'daemon/relocation', 'daemon/runtime_retirement.py', 'daemon/runtime_switch.py',
    'daemon/fence.py', 'daemon/identity.py', 'daemon/drift_state.py', 'daemon/tls.py',
    'daemon/maintenance/', 'daemon/assurance_provider/', 'daemon/runtime/', 'daemon/pidfile.py',
    'setup/uninstall', 'setup/execute.py', 'setup/bootstrap/',
    'server/boot.py', 'server/watch/native_sync.py', 'server/watch/native_findings.py', 'server/watch/corpus_mutation.py',
    'server/watch/relevance.py', 'server/watch/update_policy.py', 'server/watch/rescans.py',
    'server/maintenance.py', 'inference/model/cache/', 'inference/model/blob_store.py',
    'inference/assurance_provider.py', '_atomic_file.py', 'private_files.py', 'paths.py',
    'path_lock.py', 'operation_files/', 'subprocesses.py', 'doctor/identity.py', 'disk_capacity.py',
    'status/inventory.py', 'status/snapshot.py', 'relay_support/identity.py', 'relay_support/startup.py', 'relay_support/start_barriers.py', 'relay_support/spawn_launch.py', 'relay_support/spawn_process.py', 'relay_support/startup_files.py', 'relay_support/spawn_tracking.py', 'relay_support/spawn_records.py', 'relay_support/spawn_broker.py',
    'observability/rotate.py', 'observability/telemetry_seal.py',
    'assurance_runtime/provider_set.py', 'inference/memory_budget.py',
    'package_build.py',
    'cli/commands/update/command.py', 'source_build.py', 'release_install.py', 'managed_pythons.py',
    'cli/commands/update/packages.py',
    'cli/commands/lifecycle.py',
    'retrieval/delta.py', 'retrieval/searcher.py', 'retrieval/freshness.py',
    'server/reads/exact/_snapshot.py', 'server/reads/recent_context.py', 'setup/cli.py', 'setup/hosts.py',
    'setup/merge/skill_file.py',
)
SUPPRESSED = frozenset({
    'exists', 'lexists', 'is_file', 'is_dir', 'isfile', 'isdir', 'glob', 'rglob',
    'is_symlink', 'is_junction', 'islink', 'isjunction',
})
# These are os.scandir DirEntry values, whose type checks already raise. They
# retain cached metadata and the domain's explicit link-following policy.
DIRECTORY_ENTRIES = {
    ('operations/tree_snapshot.py', '_describe_entry', 'child'),
    ('relay_support/spawn_records.py', 'sweep_spawn_artifacts', 'entry'),
    ('memory/native_import/claude.py', '_project_dirs', 'entry'),
}


class _Probes(_census._PrivateReachVisitor):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.functions = []
        self.failures = []

    def _record(self, _target, _name):
        pass

    def visit_FunctionDef(self, node):
        self.functions.append(node.name)
        super().visit_FunctionDef(node)
        self.functions.pop()

    def visit_Call(self, node):
        resolved = self._resolve(node.func) or ''
        member = node.func.attr if isinstance(node.func, ast.Attribute) else resolved.rsplit('.', 1)[-1]
        if resolved == 'os.walk' and not (
            self.path == 'inference/model/cache/_storage.py' and '_tree_size' in self.functions
        ):
            self.failures.append(f'{self.path}:{node.lineno}: os.walk suppresses scan errors without onerror')
        if member in SUPPRESSED:
            receiver = node.func.value.id if isinstance(node.func, ast.Attribute) and isinstance(
                node.func.value, ast.Name) else ''
            admitted_entry = any((self.path, function, receiver) in DIRECTORY_ENTRIES for function in self.functions)
            # ChunkSelection.exists(connection) is a database selection, not a filesystem probe.
            database_selection = self.path == 'retrieval/searcher.py' and receiver == 'selection' and member == 'exists'
            if not admitted_entry and not database_selection:
                self.failures.append(f'{self.path}:{node.lineno}: {member} suppresses filesystem errors')
        self.generic_visit(node)


def test_safety_owners_use_explicit_filesystem_observations():
    failures = []
    entry = _census.REPO / 'src/_daecore_entry.py'
    for path in (*_census.source_python_files(), entry):
        relative = path.name if path == entry else path.relative_to(_census.SRC).as_posix()
        if path == entry or relative.startswith(SAFETY_OWNERS):
            visitor = _Probes(relative)
            visitor.visit(ast.parse(path.read_text(encoding='utf-8')))
            failures.extend(visitor.failures)
    assert failures == [], '\n'.join(failures)


def test_boundary_finds_direct_and_aliased_suppressing_probes():
    visitor = _Probes('memory/store.py')
    visitor.visit(ast.parse('''
from os.path import exists as present
from pathlib import Path as File
def read(path):
    return present(path), File(path).is_file(), File.exists(path), path.rglob('*')
'''))
    assert len(visitor.failures) == 4
