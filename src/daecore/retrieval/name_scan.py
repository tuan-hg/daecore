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
from daecore.file_read import (
    FileChangedError,
    lexical_path,
    open_checked_regular,
    read_regular_observation,
    regular_file_stamp,
)
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalIncompleteError,
    resolved_logical_path,
    walk_files,
)
from daecore.ignore_policy import PatternList, WorkspaceIgnore, workspace_ignore_case
from daecore.name_presence import MAX_CODE_BYTES, code_file, code_tokens, matching_policy_digest
from daecore.parsers import visit_source_files
from daecore.storage.index.name_inventory import (
    InventoryFile,
    InventoryWriter,
    NameScan,
    encode_tokens,
)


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
    coverage_hash, error = None, initial_error
    recipe = matching_policy_digest()
    excluded = set()
    empty_tokens = encode_tokens(())

    def check_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise InterruptedError('name scan cancelled')

    try:
        resolved_root = resolved_logical_path(root)
        rules = WorkspaceIgnore(root, ignore_patterns)
        declared_case = workspace_ignore_case(root) if declared_sources else None

        def visit(path: Path, *, declared=False) -> None:
            nonlocal files_read
            check_cancelled()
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
            if not declared and (rules.excludes(relative, is_dir=False)
                                 or rules.excludes(actual, is_dir=False)
                                 or rules.excluded_ancestor(actual) is not None):
                return
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise FileChangedError('visited file is no longer regular')
            stamp = regular_file_stamp(info)
            signature = json.dumps((recipe, str(resolved), stamp), separators=(',', ':'))
            cached = writer.cached(relative) or writer.cached(actual)
            if cached is not None and cached.signature == signature:
                if cached.code_state == 'tokens':
                    # Unchanged metadata is not permission to reuse unreadable
                    # evidence. Check current read access without reading bytes.
                    with open_checked_regular(path, max_bytes=MAX_CODE_BYTES, root=root) as fd:
                        if regular_file_stamp(os.fstat(fd)) != stamp:
                            raise FileChangedError('cached file changed while it was opened')
                item = replace(cached, path=relative)
            else:
                state, digest, tokens = 'not_code', None, empty_tokens
                if code_file(actual):
                    if info.st_size > MAX_CODE_BYTES:
                        state = 'oversized'
                    else:
                        data, observed = read_regular_observation(path, max_bytes=MAX_CODE_BYTES, root=root)
                        if observed != stamp or regular_file_stamp(path.stat()) != stamp:
                            raise FileChangedError('file changed between inventory and read')
                        files_read += 1
                        words = code_tokens(data)
                        state = 'binary' if words is None else 'tokens'
                        digest = hashlib.sha256(data).hexdigest()
                        tokens = empty_tokens if words is None else encode_tokens(words)
                item = InventoryFile(relative, signature, state, digest, tokens)
            if (code_file(relative) or code_file(actual)) and item.code_state != 'tokens':
                excluded.add((relative, item.code_state))
            writer.put(item)
            if actual != relative:
                writer.put(replace(item, path=actual))

        if discovery_enabled:
            def keep_file(relative: str) -> bool:
                visit(root / relative)
                return False

            result = walk_files(root, recursive=True, skip_dirs=INTRINSIC_SKIP_DIRS,
                                containment_root=root, preserve_aliases=True, cancelled=cancelled,
                                directory_prune_reason=lambda path: (
                                    'ignore policy excludes this directory' if rules.excludes(path, is_dir=True) else None),
                                keep_file=keep_file)
            if not result.report.complete:
                raise TraversalIncompleteError(result.report)
            excluded.update((issue.rel_path, issue.reason) for issue in result.report.issues
                            if issue.reason.startswith(('resolves outside', 'directory alias cycle')))
        for source in declared_sources:
            visit_source_files(source.path, source.files, root, lambda path: visit(path, declared=True),
                               cancelled=cancelled, preserve_aliases=True)
        check_cancelled()
        if not rules.coverage_unchanged():
            raise FileChangedError('ignore inputs changed during scan')
        if root_identity(root) != identity or (verify_current is not None and not verify_current()):
            raise FileChangedError('workspace or index authority changed during scan')
        declarations = sorted((source.path, bool(source.files), PatternList('\n'.join(source.files),
                                                       ignore_case=bool(declared_case)).matching_digest or '')
                              for source in declared_sources)
        # Publication identity remains on the scan and is checked by readers.
        # History continuity depends on the actual traversal/matching inputs,
        # not a new publication or comments in otherwise identical rules.
        material = (identity, recipe, discovery_enabled, PatternList('\n'.join(ignore_patterns)).matching_digest, declarations,
                    declared_case, rules.coverage_inputs(), sorted(excluded))
        coverage_hash = hashlib.sha256(json.dumps(material, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    except (OSError, ValueError) as exc:
        error = exception_text.type_name(exc)
    return writer.finish(finished_at=clock(), coverage_hash=coverage_hash, error=error, files_read=files_read)


def unavailable_workspace(conn, *, workspace_id: str, policy_hash: str, root_identity: str,
                          boot_id: str, error: str, clock=time.time) -> NameScan:
    """Persist unknown coverage even when workspace policy cannot be resolved."""
    writer = InventoryWriter(conn, workspace_id, started_at=clock(), boot_id=boot_id,
                             policy_hash=policy_hash, root_identity=root_identity)
    return writer.finish(finished_at=clock(), coverage_hash=None, error=error, files_read=0)


__all__ = ['scan_workspace', 'unavailable_workspace']
