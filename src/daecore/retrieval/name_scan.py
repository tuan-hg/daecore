"""Observe admissible workspace files without document parsing or model work."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path, PurePosixPath

from daecore import exception_text
from daecore.eligibility.declared import DeclaredWalk
from daecore.eligibility.survey import Survey
from daecore.eligibility.survey_walk import SurveyWalk
from daecore.file_read import (
    FileChangedError,
    lexical_path,
    read_regular_observation,
    regular_file_stamp,
)
from daecore.filesystem_walk import (
    INTRINSIC_SKIP_DIRS,
    TraversalIncompleteError,
    TraversalReport,
    WalkOutcome,
    WalkRules,
    resolved_logical_path,
    walk_shared,
)
from daecore.ignore_policy import (
    PatternList,
    WorkspaceIgnore,
    is_linked_worktree,
    workspace_ignore_case,
)
from daecore.name_coverage import NameCoverage
from daecore.name_presence import MAX_CODE_BYTES, code_file, code_tokens, matching_policy_digest
from daecore.retrieval._name_directory import NameDirectory
from daecore.retrieval.survey_storage import runtime_survey_storage
from daecore.storage.index.name_inventory import (
    EMPTY_TOKENS,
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


class NameScanWalk:
    """Share discovery with a survey and publish only under the original scan authority."""

    def __init__(self, conn, *, root: Path, workspace_id: str, policy_hash: str, declared_sources=(),
                 ignore_patterns=(), discovery_enabled=True, boot_id: str, cancelled=None, verify_current=None,
                 clock=time.time, expected_root_identity: str = ''):
        from daecore.workspace.filesystem import root_identity

        started = clock()
        self.root = lexical_path(root)
        self.declared_sources = tuple(declared_sources)
        self.discovery_enabled = discovery_enabled
        self.cancelled = cancelled
        self.verify_current = verify_current
        self.clock = clock
        self.identity, self.initial_error = expected_root_identity, None
        try:
            self.identity = root_identity(self.root)
            if expected_root_identity and expected_root_identity != self.identity:
                raise OSError('workspace root identity changed')
        except (OSError, ValueError) as exc:
            self.initial_error = exception_text.type_name(exc)
        self.writer = InventoryWriter(conn, workspace_id, started_at=started, boot_id=boot_id,
                                      policy_hash=policy_hash, root_identity=self.identity)
        self.rules: list[WalkRules] = []
        # Each declaration's walk, and where the walk of its folder is in ``rules``.
        self.declared: list[tuple[DeclaredWalk, int | None]] = []
        self.latched = False
        if self.initial_error:
            return
        self.files_read = 0
        self.recipe = matching_policy_digest()
        self.excluded: set = set()
        self.hidden: set = set()
        # A failure while preparing is classified with the scan's other failures when it finishes.
        self.failure: OSError | ValueError | None = None
        try:
            self.resolved_root = resolved_logical_path(self.root)
            self.ignore = WorkspaceIgnore(self.root, ignore_patterns)
            self.declared_case = workspace_ignore_case(self.root) if self.declared_sources else None
        except (OSError, ValueError) as exc:
            self.failure = exc
            return
        self._prepare_walks()

    def _prepare_walks(self) -> None:
        self.directory = None
        if self.discovery_enabled:
            self.directory = NameDirectory.for_root(self.root, self.resolved_root, self._check_cancelled)
            self.rules.append(WalkRules(recursive=True, skip_dirs=INTRINSIC_SKIP_DIRS, preserve_aliases=True,
                                        cancelled=self._cancelled, directory_prune_reason=self._prune_directory,
                                        keep_file=self._keep_file))
        for source in self.declared_sources:
            # Each declared file keeps the name the declaration spells, as discovery keeps every spelling.
            walk = DeclaredWalk(source.path, source.files, self.root, cancelled=self._cancelled,
                                preserve_aliases=True)
            self.declared.append((walk, len(self.rules) if walk.rules is not None else None))
            if walk.rules is not None:
                self.rules.append(walk.rules)

    def _cancelled(self) -> bool:
        # Once any walk sees cancellation the entire scan must stop.
        if self.latched or self.cancelled is None:
            return self.latched
        if self.cancelled():
            self.latched = True
        return self.latched

    def _check_cancelled(self) -> None:
        if self._cancelled():
            raise InterruptedError('name scan cancelled')

    def _ignored(self, relative: str, actual: str, *, is_dir: bool) -> bool:
        # Check ancestors before reading a leaf's rules: an alias must
        # not cause .gitignore reads inside a physically excluded folder.
        return (self.ignore.is_ignored(relative, is_dir=is_dir)
                or (actual != relative and self.ignore.is_ignored(actual, is_dir=is_dir)))

    def _hidden_entry(self, relative: str, actual: str, *, is_dir: bool) -> None:
        mode = (self.root / relative).stat().st_mode
        if not (stat.S_ISDIR(mode) if is_dir else stat.S_ISREG(mode)):
            raise FileChangedError('ignored entry changed type during scan')
        self.hidden.add((relative, actual, 'directory' if is_dir else 'file'))

    def _prune_directory(self, relative: str) -> str | None:
        self._check_cancelled()
        try:
            return self._prune_reason(relative)
        except FileNotFoundError:
            # Removed since its parent listed it: nothing is left to walk or to hide.
            return 'directory removed during the scan'

    def _prune_reason(self, relative: str) -> str | None:
        resolved = resolved_logical_path(self.root / relative)
        try:
            actual = resolved.relative_to(self.resolved_root).as_posix()
        except ValueError:
            self.excluded.add((relative, 'outside'))
            return 'resolves outside workspace'
        if set(PurePosixPath(actual).parts) & INTRINSIC_SKIP_DIRS:
            self.excluded.add((relative, 'intrinsic'))
            return 'physical path is intrinsically excluded'
        if is_linked_worktree(self.root / (self.ignore.excluded_ancestor(actual) or actual)):
            # A separate worktree cannot establish absence in this workspace.
            return 'linked worktree'
        if self._ignored(relative, actual, is_dir=True):
            self._hidden_entry(relative, actual, is_dir=True)
            return 'ignore policy excludes this directory'
        return None

    def _keep_file(self, relative: str) -> bool:
        self._visit(self.root / relative, discovered=relative)
        return False

    def _visit(self, path: Path, *, discovered: str | None) -> None:
        """Retry a changed file once, then keep its possible names out of absence proofs."""
        self._check_cancelled()
        declared = discovered is None
        relative = discovered if discovered is not None else lexical_path(path).relative_to(self.root).as_posix()
        current = self.directory.lookup(relative) if self.directory is not None and not declared else None
        try:
            try:
                if current is not None:
                    self._ordinary(path, relative, current)
                else:
                    self._observe(path, relative, declared=declared)
            except FileChangedError:
                self._observe(path, relative, declared=declared)
        except FileNotFoundError:
            return
        except FileChangedError:
            # Both spellings can witness a name: the path as listed and the file it resolves to.
            self.excluded.add((relative, 'unstable'))
            try:
                self.excluded.add((resolved_logical_path(path).relative_to(self.resolved_root).as_posix(),
                                   'unstable'))
            except (OSError, ValueError):
                # Where it leads is unknown, so it could hold any name.
                self.excluded.add((relative, 'unresolved'))

    def _observe(self, path: Path, relative: str, *, declared: bool) -> None:
        resolved = resolved_logical_path(path)
        try:
            actual = resolved.relative_to(self.resolved_root).as_posix()
        except ValueError:
            if declared:
                raise ValueError('declared file resolves outside workspace') from None
            self.excluded.add((relative, 'outside'))
            return
        if set(PurePosixPath(actual).parts[:-1]) & INTRINSIC_SKIP_DIRS:
            self.excluded.add((relative, 'intrinsic'))
            return
        if not declared and self._ignored(relative, actual, is_dir=False):
            self._hidden_entry(relative, actual, is_dir=False)
            return
        item = self._inventory_file(path, resolved, relative, actual)
        self._record(item, actual)
        if declared:
            self.hidden.discard((relative, actual, 'file'))

    def _ordinary(self, path: Path, relative: str, current: os.stat_result) -> None:
        if self._ignored(relative, relative, is_dir=False):
            self._hidden_entry(relative, relative, is_dir=False)
            return
        signature = self._signature(path, regular_file_stamp(current))
        self.writer.put(InventoryFile(relative, signature, 'not_code', None, EMPTY_TOKENS))

    def _record(self, item: InventoryFile, actual: str) -> None:
        relative = item.path
        if item.code_state not in ('tokens', 'not_code'):
            self.excluded.add((relative, item.code_state))
        elif item.code_state == 'not_code' and actual != relative and code_file(relative):
            self.excluded.add((relative, item.code_state))
        self.writer.put(item)
        if actual != relative:
            self.writer.put(replace(item, path=actual))

    def _signature(self, resolved: Path, stamp: tuple[int, ...]) -> str:
        return json.dumps((self.recipe, str(resolved), stamp), separators=(',', ':'))

    def _inventory_file(self, path: Path, resolved: Path, relative: str, actual: str) -> InventoryFile:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise FileChangedError('visited file is no longer regular')
        stamp = regular_file_stamp(info)
        signature = self._signature(resolved, stamp)
        if not code_file(actual):
            return InventoryFile(relative, signature, 'not_code', None, EMPTY_TOKENS)
        if info.st_size > MAX_CODE_BYTES:
            return InventoryFile(relative, signature, 'oversized', None, EMPTY_TOKENS)

        # A rewrite can restore size and timestamp. Only reuse tokens after hashing the checked bytes.
        data, observed = read_regular_observation(path, max_bytes=MAX_CODE_BYTES, root=self.root)
        if observed != stamp or regular_file_stamp(path.stat()) != stamp:
            raise FileChangedError('file changed between inventory and read')
        self.files_read += 1
        return self._tokenize(relative, actual, signature, data)

    def _tokenize(self, relative: str, actual: str, signature: str, data: bytes) -> InventoryFile:
        digest = hashlib.sha256(data).hexdigest()
        cached = self.writer.cached(relative)
        if cached is None and actual != relative:
            cached = self.writer.cached(actual)
        if cached is not None and (cached.signature, cached.content_digest) == (signature, digest):
            return InventoryFile(relative, signature, cached.code_state, digest, cached.tokens)
        words = code_tokens(data)
        if words is None:
            return InventoryFile(relative, signature, 'binary', digest, EMPTY_TOKENS)
        return InventoryFile(relative, signature, 'tokens', digest, encode_tokens(words))

    def _only_removed(self, report: TraversalReport) -> bool:
        unlisted = [issue for issue in report.issues if issue.affects_completeness]
        if not unlisted:
            return False
        return all(issue.reason.startswith('unreadable') and _removed(self.root / issue.rel_path)
                   for issue in unlisted)

    def _check_discovery(self, outcome: WalkOutcome) -> None:
        report = outcome.result().report
        if not report.complete and not self._only_removed(report):
            raise TraversalIncompleteError(report)
        self.excluded.update((issue.rel_path, issue.reason) for issue in report.issues
                             if issue.reason.startswith(('resolves outside', 'directory alias cycle')))

    def _verify_hidden(self) -> None:
        for relative, actual, kind in tuple(self.hidden):
            self._check_cancelled()
            path = self.root / relative
            try:
                mode = path.stat().st_mode
            except FileNotFoundError:
                self.hidden.discard((relative, actual, kind))
                continue
            matches_type = stat.S_ISDIR(mode) if kind == 'directory' else stat.S_ISREG(mode)
            if resolved_logical_path(path).relative_to(self.resolved_root).as_posix() != actual or not matches_type:
                raise FileChangedError('ignored entry changed type or target during scan')

    def _verify_authority(self) -> None:
        from daecore.workspace.filesystem import root_identity

        if not self.ignore.coverage_unchanged():
            raise FileChangedError('ignore inputs changed during scan')
        if root_identity(self.root) != self.identity:
            raise FileChangedError('workspace or index authority changed during scan')
        if self.verify_current is not None and not self.verify_current():
            raise FileChangedError('workspace or index authority changed during scan')

    def _coverage(self, outcomes: Sequence[WalkOutcome]) -> NameCoverage:
        if self.failure is not None:
            raise self.failure
        if self.discovery_enabled:
            self._check_discovery(outcomes[0])
        if self.directory is not None:
            self.directory.finish()
        # Declared exceptions apply after discovery, in declaration order.
        for walk, index in self.declared:
            walk.finish(outcomes[index] if index is not None else None)
            for path in walk.members:
                self._visit(path, discovered=None)
        self._check_cancelled()
        self._verify_hidden()
        self._verify_authority()
        declarations = tuple(sorted((source.path, bool(source.files), bool(self.declared_case),
                                     PatternList('\n'.join(source.files),
                                                 ignore_case=bool(self.declared_case)).matching_rules)
                                    for source in self.declared_sources))
        return NameCoverage(self.identity, self.recipe, self.discovery_enabled, declarations,
                            self.ignore.coverage_rules(), tuple(sorted(self.excluded)), tuple(sorted(self.hidden)))

    def finish(self, outcomes: Sequence[WalkOutcome]) -> NameScan:
        """Record incomplete attempts before propagating cancellation to the round."""
        if self.initial_error:
            return self.writer.finish(finished_at=self.clock(), coverage_hash=None, error=self.initial_error,
                                      files_read=0)
        coverage, error = None, None
        try:
            coverage = self._coverage(outcomes)
        except (OSError, ValueError) as exc:
            stopped = isinstance(exc, TraversalIncompleteError) and exc.report.error == 'TraversalCancelled'
            if stopped or isinstance(exc, InterruptedError):
                self.writer.finish(finished_at=self.clock(), coverage_hash=None, error='InterruptedError',
                                   files_read=self.files_read)
                raise InterruptedError('name scan cancelled') from exc
            error = exception_text.type_name(exc)
        finally:
            if self.directory is not None:
                self.directory.close()
            self.directory = None
        return self.writer.finish(finished_at=self.clock(),
                                  coverage_hash=None if coverage is None else coverage.digest,
                                  coverage=coverage, error=error, files_read=self.files_read)


@runtime_survey_storage()
def scan_workspace(conn, **options) -> NameScan:
    """Cache one scan and publish completion only with unchanged authority."""
    scan = NameScanWalk(conn, **options)
    return scan.finish(walk_shared(scan.root, scan.rules, containment_root=scan.root) if scan.rules else ())


@runtime_survey_storage()
def scan_with_survey(scan: NameScanWalk, survey: SurveyWalk) -> tuple[NameScan, Survey]:
    """Share one walk while keeping failures separate and finishing the name scan first."""
    if resolved_logical_path(scan.root) != survey.root:
        raise ValueError('a name scan and a survey share a walk only of the same workspace root')
    rules = [*scan.rules, *survey.rules]
    outcomes = walk_shared(survey.root, rules, containment_root=survey.root) if rules else ()
    return scan.finish(outcomes[:len(scan.rules)]), survey.finish(outcomes[len(scan.rules):])


def unavailable_workspace(conn, *, workspace_id: str, policy_hash: str, root_identity: str,
                          boot_id: str, error: str, clock=time.time) -> NameScan:
    """Persist unknown coverage even when workspace policy cannot be resolved."""
    writer = InventoryWriter(conn, workspace_id, started_at=clock(), boot_id=boot_id,
                             policy_hash=policy_hash, root_identity=root_identity)
    return writer.finish(finished_at=clock(), coverage_hash=None, error=error, files_read=0)


__all__ = ['NameScanWalk', 'scan_with_survey', 'scan_workspace', 'unavailable_workspace']
