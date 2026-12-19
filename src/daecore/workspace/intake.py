"""Workspace intake: how a registering verb authors a workspace's configuration stanza.

Add previews the exact workspace policy for approval. Its transactional apply
composes that policy again under the registry and authority writer locks.
"""
from __future__ import annotations

import hashlib
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from daecore import file_probe
from daecore.exception_text import SINCE_REVIEW
from daecore.time_utils import utc_now
from daecore.workspace.reattach import Likeness


@dataclass(frozen=True)
class WorkspaceApproval:
    """An approved listing bound to the registration and directory that supplied it."""

    workspace_id: str
    root_path: str
    root_identity: str
    selection: Any

    @classmethod
    def listed(cls, workspace):
        from daecore.retrieval.build.workspaces import Approval, ApprovalStale
        from daecore.workspace.filesystem import root_identity

        identity = root_identity(workspace.root)
        survey = workspace.survey()
        if not survey.complete or not identity or root_identity(workspace.root) != identity:
            raise ApprovalStale(f'{workspace.workspace_id}: cannot approve an incomplete or changing workspace')
        return cls(workspace.workspace_id, workspace.entry.root_path, identity, Approval.listed(workspace.policy, survey))

    def validate(self, entry):
        from daecore.retrieval.build.workspaces import ApprovalStale
        from daecore.workspace.filesystem import root_identity
        from daecore.workspace.identity import root_key

        if (entry is None or self.workspace_id != entry.workspace_id or root_key(self.root_path) != root_key(entry.root_path)
                or root_identity(Path(entry.root_path)) != self.root_identity):
            raise ApprovalStale('approved workspace identity does not match its registry entry')


def review_intake(approval, entry, config):
    """Measure local files from the listed selection before an interactive approval."""
    from daecore.eligibility.survey_walk import survey_workspace
    from daecore.file_read import ReadFailed
    from daecore.ignore_policy import WorkspaceIgnore
    from daecore.input_budget import DocumentLimitExceeded
    from daecore.storage.index.hygiene_review import group_selections, preview_review

    approval.validate(entry)
    root = Path(entry.root_path)
    roster = approval.selection.files
    survey = survey_workspace(root, declarations=config.sources, discovers=config.discovery.enabled,
                              ignore_rules=WorkspaceIgnore(root, config.ignore_patterns))
    sources = {source.name: source for source in config.sources}
    skipped = copies_only = 0

    def files():
        nonlocal skipped, copies_only
        if not survey.complete:
            skipped = len(roster)
            return
        for key, (lane, owner, spelling, _) in roster.items():
            seen = survey.files.get(key)
            if (seen is None or (lane, owner, spelling) != (seen.lane, seen.source_name, seen.spelling)
                    or seen.locality != 'local'):
                skipped += 1
                continue
            try:
                item = _measure(root, key, seen, sources.get(owner), approval.root_identity)
            except (OSError, ReadFailed, DocumentLimitExceeded):
                item = None
            if item is None:
                skipped += 1
            else:
                # A decoded format is compared by its bytes only, so only its exact copies are flagged.
                copies_only += item[4] is None
                yield item

    report = preview_review(files())
    report['groups'] = group_selections(report['groups'], survey, root, config.ignore_patterns)
    report['unexamined'] = skipped
    report['copies_only'] = copies_only
    return report


def review_findings(report) -> list[str]:
    """Each flagged group of a review, with its signal counts and the scope of its action."""
    lines = []
    for group in report['groups']:
        reasons = ', '.join(f"{n} {label.replace('_', ' ')}" for label, n in group['signal_counts'].items())
        count = group['selected_count']
        summary = f"{group['path']} — {group['flagged_count']} of {count} {'file' if count == 1 else 'files'} flagged ({reasons})"
        if group['declaration']:
            summary += f". Narrow the {group['declaration']!r} declaration to exclude these files."
        elif not group['ignore_line']:
            summary += '. No safe ignore line is available for this selection.'
        lines.append(summary)
    return lines


def review_gaps(report) -> list[str]:
    """The files a review could not check."""
    lines = []
    if n := report['unexamined']:
        lines.append(f"Could not preview {n} {'file' if n == 1 else 'files'}.")
    if paths := report['not_fully_compared']:
        n = len(paths)
        lines.append(f"{n} {'file' if n == 1 else 'files'} not fully compared because of common passages.")
    return lines


def intake_review_lines(report):
    """Describe the signal counts and the scope of each action before indexing."""
    lines = review_findings(report) or ['No suggestions for the files previewed.']
    lines.append('For PDF, Word, PowerPoint and HTML, this preview checks exact copies. Other signals appear after indexing.')
    lines.extend(review_gaps(report))
    lines.append('Later, ask your agent to review the suggestions from daecore sources --review.')
    return lines


def _measure(root, key, seen, source, expected_root):
    import hashlib
    import os

    from daecore.documents.hygiene import HygieneEvidence
    from daecore.documents.readers import file_reader
    from daecore.file_read import open_checked_regular
    from daecore.filesystem_walk import logical_relative_path
    from daecore.input_budget import charge, parsing_budget
    from daecore.source_capture import content_locality, file_identity, input_limit
    from daecore.workspace.filesystem import root_identity

    path = root / key
    reader = file_reader(key, declared=source is not None)
    with open_checked_regular(path, root=root, max_bytes=input_limit(path)) as fd:
        info = os.fstat(fd)
        try:
            current_key = logical_relative_path(path, root)
        except ValueError:  # An ancestor moved outside the approved root after the open.
            return None
        if (root_identity(root) != expected_root or current_key != key
                or content_locality(info) != 'local' or not seen.identity or file_identity(info) != seen.identity
                or (info.st_size, info.st_mtime_ns) != (seen.size, seen.mtime_ns)):
            return None
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            if reader.decoded:
                digest = hashlib.sha256()
                remaining = info.st_size
                while remaining:
                    block = stream.read(min(65536, remaining))
                    if not block:
                        return None
                    digest.update(block)
                    remaining -= len(block)
                return key, seen.source_name, digest.digest(), info.st_mtime_ns, None
            with parsing_budget(key):
                reader.charge_input_bytes(info.st_size)
                raw = stream.read(info.st_size)
                if len(raw) != info.st_size:
                    return None
                result = reader.read(raw, key, source.parser_options if source else None)
                if result.disposition != 'parsed':
                    return None
                if not reader.charges_input:
                    charge(objects=len(result.units))
                return key, seen.source_name, result.document.input_digest, info.st_mtime_ns, HygieneEvidence.from_reader(result)


@dataclass(frozen=True)
class WorkspaceIntakePostimage:
    """Exact authority result of one read-only workspace-intake preview."""

    payload: bytes
    authority_existed: bool
    authority_sha256: str | None
    policy_hash: str
    changed: bool


def prospective_workspace_policy(
    doc, workspace_id: str, sources, discovery, ignore_patterns=(),
):
    """Effective corpus policy this workspace has once its stanza exists.

    When the authority document already carries a stanza for the workspace
    that stanza governs. Otherwise the policy is computed against the stanza
    intake is about to author: the plan's declared sources (discovered sources
    are runtime facts, never configuration) and the workspace's explicit
    discovery setting, under the installation's global ignore layer.
    """
    import dataclasses

    from daecore.config import (
        DiscoveryConfig,
        WorkspaceStanza,
        resolve_workspace_policy,
    )

    if workspace_id in doc.stanzas:
        return resolve_workspace_policy(doc, workspace_id)
    stanza = WorkspaceStanza(
        workspace_id=workspace_id,
        sources=tuple(s for s in sources if s.origin != 'discovered'),
        ignore_patterns=tuple(ignore_patterns),
        discovery=discovery or DiscoveryConfig(),
    )
    prospective = dataclasses.replace(
        doc, stanzas={**doc.stanzas, workspace_id: stanza},
    )
    return resolve_workspace_policy(prospective, workspace_id)


def _toml_value(value: Any) -> str:
    import json

    if isinstance(value, bool):
        return 'true' if value else 'false'
    if isinstance(value, str):
        # Keep literal filenames legible while making control and bidi characters
        # valid TOML escapes. Terminal rendering must show exactly the saved bytes.
        return ''.join(c if c.isprintable() else f'\\u{ord(c):04x}' if ord(c) <= 0xffff else f'\\U{ord(c):08x}'
                       for c in json.dumps(value, ensure_ascii=False))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, list | tuple):
        return '[' + ', '.join(_toml_value(item) for item in value) + ']'
    if isinstance(value, dict):
        import json as _json

        entries = ', '.join(
            f'{_json.dumps(str(key), ensure_ascii=False)} = {_toml_value(item)}'
            for key, item in value.items()
        )
        return '{ ' + entries + ' }'
    raise ValueError(f'unsupported workspace stanza value: {value!r}')


@dataclass(frozen=True)
class ReviewLines:
    """The literal ignore table shown for a new workspace and appended on approval."""
    patterns: tuple[str, ...]
    day: str

    def block(self, workspace_id: str) -> str:
        return '\n'.join((f'# Document review, {self.day}', f'[workspace."{workspace_id}".ignore]',
                          'patterns = [', *(f'    {_toml_value(p)},' for p in self.patterns), ']'))


def _render_workspace_stanza(
    entry,
    sources,
    *,
    selector_label,
    enabled,
    enabled_explicit,
    ignore_patterns=(),
    review=None,
) -> str:
    """Render one workspace stanza block, comment-labeled for the operator."""
    workspace_id = entry.workspace_id
    import json

    label = json.dumps(f'{entry.display_name} — {entry.root_path}', ensure_ascii=False)[1:-1].replace('\x7f', '\\u007f')
    if any(ord(char) < 32 or 127 <= ord(char) <= 159 for char in selector_label):
        selector_label = workspace_id
    lines = [
        '',
        f'# {label}',
        f'# Evidence: daecore sources --workspace {selector_label}',
        f'[workspace."{workspace_id}"]',
    ]
    if review:
        lines.extend(('', review.block(workspace_id)))
    elif ignore_patterns:
        lines += [
            '',
            f'[workspace."{workspace_id}".ignore]',
            f'patterns = {_toml_value(list(ignore_patterns))}',
        ]
    if enabled_explicit:
        lines += [
            '',
            f'[workspace."{workspace_id}".discovery]',
            f'enabled = {"true" if enabled else "false"}',
        ]
    for source in sources:
        lines += ['', f'[[workspace."{workspace_id}".sources]]']
        lines.append(f'name = {_toml_value(source.name)}')
        lines.append(f'path = {_toml_value(source.path)}')
        if source.files:
            lines.append(f'files = {_toml_value(list(source.files))}')
        if source.parser_options:
            lines.append(f'parser_options = {_toml_value(source.parser_options)}')
    return '\n'.join(lines) + '\n'


def preview_workspace_intake(
    entry,
    *,
    declared_config,
    registry,
    ignore_patterns: tuple[str, ...],
    review: ReviewLines | None = None,
) -> WorkspaceIntakePostimage:
    """Compose and fully validate intake without writing either authority.

    Preview and transactional apply use the same stanza renderer, overlap
    rule and policy identity. Apply repeats the check under the writer locks.
    """
    from daecore.config import (
        authority_config_path,
        packaged_authority_template_bytes,
        parse_authority_document,
        validate_authority_document,
        workspace_policy_hash,
    )

    sources = tuple(getattr(declared_config, 'sources', ()) or ())
    declared_sources = tuple(
        source
        for source in sources
        if getattr(source, 'origin', 'declared') == 'declared'
    )
    ignore_patterns = review.patterns if review else tuple(ignore_patterns)

    active_path = authority_config_path()
    try:
        payload = active_path.read_bytes()
        authority_existed = True
    except FileNotFoundError:
        payload = packaged_authority_template_bytes()
        authority_existed = False
    current = parse_authority_document(payload, source=active_path)
    policy = prospective_workspace_policy(
        current,
        entry.workspace_id,
        sources,
        getattr(declared_config, 'discovery', None),
        ignore_patterns=ignore_patterns,
    )
    authority_sha256 = (
        hashlib.sha256(payload).hexdigest() if authority_existed else None
    )

    if entry.workspace_id in current.stanzas:
        validate_authority_document(current, registry)
        return WorkspaceIntakePostimage(
            payload=payload,
            authority_existed=authority_existed,
            authority_sha256=authority_sha256,
            policy_hash=policy.policy_hash,
            changed=False,
        )

    discovery = getattr(declared_config, 'discovery', None)
    from daecore.workspace.scope import selector_argument

    block = _render_workspace_stanza(
        entry,
        declared_sources,
        selector_label=selector_argument(entry, registry),
        enabled=bool(getattr(discovery, 'enabled', True)),
        enabled_explicit=bool(
            getattr(discovery, 'enabled_explicit', False)
        ),
        ignore_patterns=ignore_patterns,
        review=review,
    )
    if payload and not payload.endswith(b'\n'):
        payload += b'\n'
    postimage = payload + block.encode('utf-8')
    new_doc = parse_authority_document(postimage, source=active_path)
    validate_authority_document(new_doc, registry)
    if workspace_policy_hash(new_doc, entry.workspace_id) != policy.policy_hash:
        raise ValueError(
            'workspace intake postimage does not reproduce its approved '
            'corpus-policy identity'
        )
    return WorkspaceIntakePostimage(
        payload=postimage,
        authority_existed=authority_existed,
        authority_sha256=authority_sha256,
        policy_hash=policy.policy_hash,
        changed=True,
    )


def perform_workspace_intake(
    entry,
    *,
    declared_config=None,
    expected_registry=None,
    ignore_patterns: tuple[str, ...] | None = None,
    expected_authority_existed: bool | None = None,
    expected_authority_sha256: str | None = None,
    expected_policy_hash: str | None = None,
    review: ReviewLines | None = None,
):
    """Register one workspace and author its stanza as one recoverable unit.

    Add supplies the resolved corpus policy. Returns the updated registry.
    """
    from daecore.workspace.config_transaction import run_intake_transaction

    ignore_patterns = () if ignore_patterns is None else tuple(ignore_patterns)

    def compose(updated_registry):
        preview = preview_workspace_intake(
            entry,
            declared_config=declared_config,
            registry=updated_registry,
            ignore_patterns=ignore_patterns,
            review=review,
        )
        if (
            expected_authority_existed is not None
            and preview.authority_existed != expected_authority_existed
        ):
            raise ValueError(f"Daecore's settings file was {SINCE_REVIEW['existence']}")
        if (
            expected_authority_existed is not None
            and preview.authority_sha256 != expected_authority_sha256
        ):
            raise ValueError(f"Daecore's settings file was {SINCE_REVIEW['content']}")
        if (
            expected_policy_hash is not None
            and preview.policy_hash != expected_policy_hash
        ):
            raise ValueError("the workspace's indexing rules changed since the review")
        return preview.payload if preview.changed else None

    return run_intake_transaction(
        entry,
        expected_registry=expected_registry,
        compose_authority=compose,
    )


@dataclass(frozen=True)
class WorkspaceIntakePlan:
    """Immutable workspace-registration and indexing action plan."""

    entry: Any
    target_index: Path
    is_update: bool
    source_count: int
    document_count: int
    workspace_config: Any
    resolved_files: tuple[Path, ...]
    approval: WorkspaceApproval
    authority_path: Path
    authority_exists: bool
    authority_hash: str | None
    registry: Any
    review: ReviewLines | None = None

    def excluding(self, patterns, flagged):
        """Bind the preview's narrower policy and listing to the same new registration."""
        from daecore.config import load_authority
        from daecore.retrieval.build.workspaces import CandidateWorkspace

        if self.is_update:
            raise ValueError('review lines belong to a new workspace stanza')
        review = ReviewLines(tuple(patterns), self.entry.added_at[:10])
        authority = load_authority('exact')

        def candidate(lines):
            policy = prospective_workspace_policy(authority, self.entry.workspace_id, self.workspace_config.sources,
                                                  self.workspace_config.discovery, ignore_patterns=lines)
            return CandidateWorkspace.from_policy(self.workspace_config, self.entry, policy)

        workspace = candidate(review.patterns)
        approval = WorkspaceApproval.listed(workspace)
        current = WorkspaceApproval.listed(candidate(()))
        if current.root_identity != approval.root_identity or approval.root_identity != self.approval.root_identity:
            raise ValueError('workspace directory changed during the document review')
        kept = approval.selection.files.keys()
        if current.selection.files.keys() - kept != flagged or self.approval.selection.files.keys() - kept != flagged:
            return None
        # A concurrent arrival was never in the original offer. Leave it for the next sync.
        files = {k: v for k, v in approval.selection.files.items() if k in self.approval.selection.files}
        selection = replace(approval.selection, files=files)
        return replace(self, workspace_config=workspace.config, approval=replace(approval, selection=selection),
                       document_count=len(files), resolved_files=tuple(sorted(workspace.root / k for k in files)),
                       source_count=len({v[:2] for v in files.values()}), review=review)


@dataclass(frozen=True)
class UnchangedIntake:
    entry: Any
    detail: str
    complete: bool = True
    nothing_to_index: bool = False


class WorkspaceIntakeDisabled(ValueError):
    """A registered root cannot be indexed until it is enabled."""


def _require_enabled(entry, registry) -> None:
    from daecore.workspace.scope import selector_argument

    if entry.disabled:
        raise WorkspaceIntakeDisabled(f'Workspace is disabled: {entry.display_name}; run daecore enable {selector_argument(entry, registry)}')


def moved_workspace(registry, root: Path) -> tuple[str, Likeness | None] | None:
    """The workspace whose folder is now at ``root``, an unregistered folder, by ID.

    It comes alone when the filesystem proves that this is the same folder. It comes with a ``Likeness`` when its folder
    is gone and this one holds at least half of its recorded files, which a person has to confirm: a copy or a fresh
    clone looks the same. None when no workspace fits. Only names and sizes in ``root`` are compared, and the other folders are
    looked at behind the probes' deadline, so an unplugged drive cannot hold up ``add``.
    """
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.identity import root_key
    from daecore.workspace.probes import probe_workspaces

    # A removal the person asked for stands. One that only a missing folder started does not.
    entries = [entry for entry in registry.workspaces if entry.availability != 'removing' or entry.missing_since]
    alike = _alike([entry for entry in entries if not entry.disabled], root)
    identity = root_identity(root)
    samples = probe_workspaces([entry for entry in entries
                                if entry.workspace_id in alike or entry.root_identity == identity])
    for key, sample in samples.items():
        if sample.state == 'present':
            if root_key(sample.path) == root_key(root):
                return key, None
            alike.pop(key, None)  # Its own folder is still there, so this one is a copy.
    return max(alike.items(), key=lambda item: item[1].found, default=None)


def _alike(entries, root: Path) -> dict[str, Likeness]:
    """The workspaces at least half of whose recorded files are in ``root``, by ID."""
    from daecore.config import load_config
    from daecore.storage.index import connections, file_ledger

    def held(path, size) -> bool:
        try:
            return (root / path).stat().st_size == size
        except OSError:
            return False

    def here(files) -> int:
        return sum(held(*file) for file in files)

    alike = {}
    try:
        with closing(connections.open_db_readonly(load_config().index_path, require_current_schema=True,
                                                  allow_wal=True, metadata_only=True)) as conn:
            for entry in entries:
                # An empty file looks like any other.
                files = [(row.source_path, row.observed_size) for row in file_ledger.iter_files(conn, entry.workspace_id)
                         if row.observed_size]
                # A few files are enough to rule out an unrelated folder.
                few = files[::max(1, len(files) // 100)]
                if files and 4 * here(few) >= len(few) and 2 * (found := here(files)) >= len(files):
                    alike[entry.workspace_id] = Likeness(found, len(files))
    except Exception:  # noqa: BLE001 - without an index to compare with, this is a folder like any other
        return {}
    return alike


@contextmanager
def resolve_intake(path=None, *, preview=False, separate=False):
    """Resolve the registration, file list and policy covered by one intake approval.

    A folder that is or looks like a registered workspace's own, moved, resolves to that move. A plan with a
    ``likeness`` needs a person's answer, and ``separate`` is the answer that it is another folder.
    """
    from daecore.config import authority_config_path, load_authority, load_config
    from daecore.retrieval.build.workspaces import CandidateWorkspace
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.identity import (
        default_display_name,
        describe_root,
        mint_workspace_id,
        normalize_root,
    )
    from daecore.workspace.reattach import plan_reattach
    from daecore.workspace.recovery import require_settled_configuration
    from daecore.workspace.registry import WorkspaceEntry, load_registry
    from daecore.workspace.scope import (
        display_label,
        workspace_at_root,
        workspace_owning_path,
        workspaces_under_root,
    )

    require_settled_configuration()
    registry = load_registry()
    root = normalize_root(path or Path.cwd())
    registered = workspace_at_root(registry, root)
    if (registered and registered.root_identity and file_probe.path_is_dir(root)
            and root_identity(root) != registered.root_identity):
        yield plan_reattach(registry, registered.workspace_id, str(root))
        return
    if not file_probe.path_is_dir(root):
        raise ValueError(f'{root} is not a directory; choose an existing workspace directory')
    if registered:
        _require_enabled(registered, registry)
    publication = workspace_publication(registered)
    if publication == 'complete':
        # An older publication does not make a workspace that is still catching up complete.
        complete = registered.availability == 'available'
        yield UnchangedIntake(
            registered,
            f'{display_label(registered, registry)} is already registered' if complete else 'corpus catch-up is pending',
            complete,
        )
        return
    if registered is None:
        container = workspace_owning_path(registry, root)
        if container is not None:
            raise ValueError(f'this path is inside a registered workspace: {display_label(container, registry)} ({normalize_root(container.root_path)}); '
                             'use its registered root or move this directory outside it')
        moved = None if separate else moved_workspace(registry, root)
        if moved is not None:
            workspace_id, likeness = moved
            _require_enabled(registry.get(workspace_id), registry)
            yield replace(plan_reattach(registry, workspace_id, str(root)), likeness=likeness)
            return
        swallowed = workspaces_under_root(registry, root)
        if swallowed:
            raise ValueError('this path contains registered workspaces: ' + ', '.join(display_label(w, registry) for w in swallowed))
    root_config = load_config()
    if registered is None:
        from daecore.workspace.project_membership import read_projects

        retained = read_projects(registry, config=root_config)
        taken = retained.registered.keys() | retained.descriptors.keys()
    entry = registered or WorkspaceEntry(
        workspace_id=mint_workspace_id(taken),
        display_name=default_display_name(root), root_path=str(root), git_remote=describe_root(root).git_remote,
        added_at=utc_now().strftime('%Y-%m-%dT%H:%M:%SZ'), root_identity=root_identity(root),
    )
    authority_path = authority_config_path()
    try:
        authority_payload = authority_path.read_bytes()
    except FileNotFoundError:
        authority_payload = None
    document = load_authority('exact')
    policy = prospective_workspace_policy(document, entry.workspace_id, (), None)
    workspace = CandidateWorkspace.from_policy(root_config, entry, policy)
    approval = WorkspaceApproval.listed(workspace)
    files = tuple(sorted(root / key for key in approval.selection.files))
    # Even an empty selection must replace an interrupted first publication.
    if registered and not files and publication is None:
        yield UnchangedIntake(entry, f'{entry.display_name} is already registered; there is still nothing to index',
                              nothing_to_index=True)
        return
    yield WorkspaceIntakePlan(
        entry=entry, target_index=Path(root_config.index_path), is_update=registered is not None,
        source_count=len({(item[0], item[1]) for item in approval.selection.files.values()}),
        document_count=len(files), workspace_config=workspace.config, approval=approval, resolved_files=files,
        authority_path=authority_path, authority_exists=authority_payload is not None,
        authority_hash=hashlib.sha256(authority_payload).hexdigest() if authority_payload is not None else None,
        registry=registry,
    )


def workspace_publication(entry: Any) -> Literal['partial', 'complete'] | None:
    """Distinguish an interrupted first publication from an empty registration.

    A missing or unreadable publication is deliberately treated as unfinished:
    repeating ``add`` must retry the build instead of reporting a false
    success. The index build remains the authority that explains any real
    failure once the operator approves that retry.
    """
    if entry is None:
        return None
    try:
        from daecore.config import load_config
        from daecore.storage.index import connections, file_ledger

        with closing(connections.open_db_readonly(load_config().index_path, require_current_schema=True,
                                                  allow_wal=True, metadata_only=True)) as conn:
            row = file_ledger.read_workspace(conn, entry.workspace_id)
            if row is None or row.policy_sha256 is None:
                return None
            return 'partial' if file_ledger.initial_indexing(conn, (entry.workspace_id,)) else 'complete'
    except Exception:  # noqa: BLE001 - uncertainty must resume, never skip, repair
        return None


def validate_intake_plan(plan: WorkspaceIntakePlan) -> str | None:
    """Revalidate the identity, registry and config the approval covered.

    The approved list bounds this build. Its selected files are read at build time.
    """
    from daecore.config import authority_config_path
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import workspace_at_root

    if authority_config_path().resolve() != plan.authority_path.resolve():
        return "Daecore's folder moved since the review"

    if plan.entry.root_identity and root_identity(Path(plan.entry.root_path)) != plan.entry.root_identity:
        return 'the folder was replaced since the review'

    # Identity is never re-derived: it was minted for this root (new intake) or
    # read from the registry (repeat intake). What must still hold is that the
    # root's ownership has not changed under the plan.
    owner = workspace_at_root(plan.registry, plan.entry.root_path)
    if plan.is_update:
        if owner is None or owner.workspace_id != plan.entry.workspace_id:
            return "this folder's registration changed since the review"
    elif owner is not None:
        return 'another command added this folder since the review'
    try:
        payload = plan.authority_path.read_bytes()
    except FileNotFoundError:
        payload = None
    except OSError as exc:
        return f'could not validate workspace config: {exc}'
    if (payload is not None) != plan.authority_exists:
        return f"Daecore's settings file was {SINCE_REVIEW['existence']}"
    actual_hash = hashlib.sha256(payload).hexdigest() if payload is not None else None
    if actual_hash != plan.authority_hash:
        return f"Daecore's settings file was {SINCE_REVIEW['content']}"
    try:
        if load_registry() != plan.registry:
            return 'the workspace list changed since the review'
    except (OSError, ValueError) as exc:
        return f'could not revalidate workspace registry: {exc}'
    return None


def rebuild_registered_workspace(workspace_id: str) -> dict:
    """Build a moved workspace against its newly registered root."""
    from daecore.config import load_config
    from daecore.retrieval.rebuild import rebuild_index
    from daecore.workspace.registry import load_registry

    return rebuild_index(load_config(), load_registry(), workspace_id=workspace_id)
