"""Observe admissible workspace files without document parsing or model work."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from dataclasses import replace
from pathlib import Path, PurePosixPath

from daecore import exception_text
from daecore.eligibility import visit_source_files
from daecore.file_read import (
    FileChangedError,
    lexical_path,
    read_regular_observation,
    regular_file_stamp,
)
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalIncompleteError,
    resolved_logical_path,
    walk_files,
)
from daecore.ignore_policy import (
    PatternList,
    WorkspaceIgnore,
    is_linked_worktree,
    workspace_ignore_case,
)
from daecore.name_coverage import NameCoverage
from daecore.name_presence import MAX_CODE_BYTES, code_file, code_tokens, matching_policy_digest
from daecore.storage.index.name_inventory import (
    InventoryFile,
    InventoryWriter,
    NameScan,
    encode_tokens,
)


def _removed(path: Path) -> bool:
    """Whether a path is positively gone; one that cannot be examined is not."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        # Denied access hides what the folder holds; it does not prove it empty.
        return False
    return False

def scan_workspace(conn, *, root: Path, workspace_id: str, policy_hash: str,
                   declared_sources=(), ignore_patterns=(), discovery_enabled=True,
                   boot_id: str, cancelled=None, verify_current=None, clock=time.time,
                   expected_root_identity: str = '') -> NameScan:
    """Cache one scan and publish completion only with unchanged authority.

    `verify_current` binds a long walk to the caller's current registry,
    policy and index generation. A complete result observes the filesystem
    over its recorded interval; it is not an atomic filesystem snapshot.
    """
    from daecore.workspace.filesystem import root_identity

    started = clock()
    root = lexical_path(root)
    identity, initial_error = expected_root_identity, None
    try:
        identity = root_identity(root)
        if expected_root_identity and expected_root_identity != identity:
            raise OSError('workspace root identity changed')
    except (OSError, ValueError) as exc:
        initial_error = exception_text.type_name(exc)
    writer = InventoryWriter(conn, workspace_id, started_at=started, boot_id=boot_id,
                             policy_hash=policy_hash, root_identity=identity)
    if initial_error:
        return writer.finish(finished_at=clock(), coverage_hash=None, error=initial_error, files_read=0)
    files_read = 0
    coverage, error = None, initial_error
    recipe = matching_policy_digest()
    excluded = set()
    hidden = set()
    empty_tokens = encode_tokens(())

    def check_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise InterruptedError('name scan cancelled')

    try:
        resolved_root = resolved_logical_path(root)
        rules = WorkspaceIgnore(root, ignore_patterns)
        declared_case = workspace_ignore_case(root) if declared_sources else None

        def ignored(relative: str, actual: str, *, is_dir: bool) -> bool:
            # Check ancestors before reading a leaf's rules: an alias must
            # not cause .gitignore reads inside a physically excluded folder.
            return any(rules.is_ignored(path, is_dir=is_dir) for path in (relative, actual))

        def hidden_entry(relative: str, actual: str, *, is_dir: bool) -> None:
            mode = (root / relative).stat().st_mode
            if not (stat.S_ISDIR(mode) if is_dir else stat.S_ISREG(mode)):
                raise FileChangedError('ignored entry changed type during scan')
            hidden.add((relative, actual, 'directory' if is_dir else 'file'))

        def prune_directory(relative: str) -> str | None:
            check_cancelled()
            try:
                return prune_reason(relative)
            except FileNotFoundError:
                # Removed since its parent listed it: nothing is left to walk or to hide.
                return 'directory removed during the scan'

        def prune_reason(relative: str) -> str | None:
            resolved = resolved_logical_path(root / relative)
            try:
                actual = resolved.relative_to(resolved_root).as_posix()
            except ValueError:
                excluded.add((relative, 'outside'))
                return 'resolves outside workspace'
            if set(PurePosixPath(actual).parts) & INTRINSIC_SKIP_DIRS:
                excluded.add((relative, 'intrinsic'))
                return 'physical path is intrinsically excluded'
            if is_linked_worktree(root / (rules.excluded_ancestor(actual) or actual)):
                # Like `.git`, it never held this workspace's files, so skipping
                # it, or an alias into it, hides nothing from the check for names
                # that have gone.
                return 'linked worktree'
            if ignored(relative, actual, is_dir=True):
                hidden_entry(relative, actual, is_dir=True)
                return 'ignore policy excludes this directory'
            return None

        def visit(path: Path, *, declared=False) -> None:
            """Observe one file, reading ordinary work in the workspace as what it is.

            A file removed since it was listed is not there now. One that changed
            while it was read is read once more; if it is still changing, it stays
            out of the inventory and the coverage says so, which keeps this scan
            from finding a name that file could hold missing but lets it finish.
            """
            check_cancelled()
            try:
                try:
                    observe(path, declared=declared)
                except FileChangedError:
                    observe(path, declared=declared)
            except FileNotFoundError:
                return
            except FileChangedError:
                # Both spellings can witness a name: the path as listed and the file it resolves to.
                relative = lexical_path(path).relative_to(root).as_posix()
                excluded.add((relative, 'unstable'))
                try:
                    excluded.add((resolved_logical_path(path).relative_to(resolved_root).as_posix(), 'unstable'))
                except (OSError, ValueError):
                    # Where it leads is unknown, so it could hold any name.
                    excluded.add((relative, 'unresolved'))

        def observe(path: Path, *, declared: bool) -> None:
            nonlocal files_read
            relative = lexical_path(path).relative_to(root).as_posix()
            resolved = resolved_logical_path(path)
            try:
                actual = resolved.relative_to(resolved_root).as_posix()
            except ValueError:
                if declared:
                    raise ValueError('declared file resolves outside workspace') from None
                excluded.add((relative, 'outside'))
                return
            if set(PurePosixPath(actual).parts[:-1]) & INTRINSIC_SKIP_DIRS:
                excluded.add((relative, 'intrinsic'))
                return
            if not declared and ignored(relative, actual, is_dir=False):
                hidden_entry(relative, actual, is_dir=False)
                return
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise FileChangedError('visited file is no longer regular')
            stamp = regular_file_stamp(info)
            signature = json.dumps((recipe, str(resolved), stamp), separators=(',', ':'))
            cached = writer.cached(relative) or writer.cached(actual)
            state, digest, tokens = 'not_code', None, empty_tokens
            if code_file(actual):
                if info.st_size > MAX_CODE_BYTES:
                    state = 'oversized'
                else:
                    # Timestamps can be restored by editors and copy tools.
                    # Reuse tokenization only after checking the actual bytes.
                    data, observed = read_regular_observation(path, max_bytes=MAX_CODE_BYTES, root=root)
                    if observed != stamp or regular_file_stamp(path.stat()) != stamp:
                        raise FileChangedError('file changed between inventory and read')
                    files_read += 1
                    digest = hashlib.sha256(data).hexdigest()
                    if cached is not None and cached.signature == signature and cached.content_digest == digest:
                        state, tokens = cached.code_state, cached.tokens
                    else:
                        words = code_tokens(data)
                        state = 'binary' if words is None else 'tokens'
                        tokens = empty_tokens if words is None else encode_tokens(words)
            item = InventoryFile(relative, signature, state, digest, tokens)
            if (code_file(relative) or code_file(actual)) and item.code_state != 'tokens':
                excluded.add((relative, item.code_state))
            writer.put(item)
            if actual != relative:
                writer.put(replace(item, path=actual))
            if declared:
                hidden.discard((relative, actual, 'file'))

        if discovery_enabled:
            def keep_file(relative: str) -> bool:
                visit(root / relative)
                return False

            result = walk_files(root, recursive=True, skip_dirs=INTRINSIC_SKIP_DIRS,
                                containment_root=root, preserve_aliases=True, cancelled=cancelled,
                                directory_prune_reason=prune_directory,
                                keep_file=keep_file)
            unlisted = [issue for issue in result.report.issues if issue.affects_completeness]
            # A folder removed after its parent listed it could not be opened, and holds nothing now.
            if not result.report.complete and not (unlisted and all(
                    issue.reason.startswith('unreadable') and _removed(root / issue.rel_path)
                    for issue in unlisted)):
                raise TraversalIncompleteError(result.report)
            excluded.update((issue.rel_path, issue.reason) for issue in result.report.issues
                            if issue.reason.startswith(('resolves outside', 'directory alias cycle')))
        for source in declared_sources:
            visit_source_files(source.path, source.files, root, lambda path: visit(path, declared=True),
                               cancelled=cancelled, preserve_aliases=True)
        check_cancelled()
        for relative, actual, kind in tuple(hidden):
            check_cancelled()
            path = root / relative
            try:
                mode = path.stat().st_mode
            except FileNotFoundError:
                # An ignored entry removed during the scan hides nothing.
                hidden.discard((relative, actual, kind))
                continue
            if (resolved_logical_path(path).relative_to(resolved_root).as_posix() != actual
                    or not (stat.S_ISDIR(mode) if kind == 'directory' else stat.S_ISREG(mode))):
                raise FileChangedError('ignored entry changed type or target during scan')
        if not rules.coverage_unchanged():
            raise FileChangedError('ignore inputs changed during scan')
        if root_identity(root) != identity or (verify_current is not None and not verify_current()):
            raise FileChangedError('workspace or index authority changed during scan')
        declarations = tuple(sorted((source.path, bool(source.files), bool(declared_case),
                                     PatternList('\n'.join(source.files), ignore_case=bool(declared_case)).matching_rules)
                                    for source in declared_sources))
        # Publication identity remains on the scan and is checked by readers.
        # History continuity depends on the actual traversal/matching inputs,
        # not a new publication or comments in otherwise identical rules.
        coverage = NameCoverage(identity, recipe, discovery_enabled, declarations,
                                rules.coverage_rules(), tuple(sorted(excluded)), tuple(sorted(hidden)))
    except (OSError, ValueError) as exc:
        if isinstance(exc, InterruptedError) or (isinstance(exc, TraversalIncompleteError)
                                                and exc.report.error == 'TraversalCancelled'):
            # A cancelled round stops here, whichever walk saw it: this workspace's scan is recorded as
            # unfinished, and the round ends instead of going on to check names with it.
            writer.finish(finished_at=clock(), coverage_hash=None, error='InterruptedError', files_read=files_read)
            raise InterruptedError('name scan cancelled') from exc
        error = exception_text.type_name(exc)
    return writer.finish(finished_at=clock(), coverage_hash=None if coverage is None else coverage.digest,
                         coverage=coverage, error=error, files_read=files_read)


def unavailable_workspace(conn, *, workspace_id: str, policy_hash: str, root_identity: str,
                          boot_id: str, error: str, clock=time.time) -> NameScan:
    """Persist unknown coverage even when workspace policy cannot be resolved."""
    writer = InventoryWriter(conn, workspace_id, started_at=clock(), boot_id=boot_id,
                             policy_hash=policy_hash, root_identity=root_identity)
    return writer.finish(finished_at=clock(), coverage_hash=None, error=error, files_read=0)


__all__ = ['scan_workspace', 'unavailable_workspace']
