"""The workspaces a build takes, and the approvals a setup or ``add`` build publishes them under."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from daecore.chunk_identity import canonical_json
from daecore.config import Config
from daecore.digests import is_sha256
from daecore.eligibility.survey import Unread
from daecore.eligibility.survey_walk import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval.workspace_rules import WorkspaceRules


@dataclass(frozen=True)
class CandidateWorkspace:
    """A workspace a ledger build brings up to date: its registry entry, its resolved configuration (None while
    its folder is unavailable) and its policy."""

    entry: object
    config: Config | None
    policy: object
    approved_identity: str | None = None

    @classmethod
    def from_policy(cls, installation: Config, entry, policy) -> CandidateWorkspace:
        """Bind the installation's reader settings to this workspace, without opening or enumerating its files."""
        config = replace(installation, repo_root=Path(entry.root_path), workspace_id=entry.workspace_id, is_global=False,
                         sources=policy.sources, ignore_patterns=policy.ignore_patterns, policy_hash=policy.policy_hash,
                         discovery=policy.discovery)
        return cls(entry, config, policy)

    @property
    def workspace_id(self) -> str:
        return str(self.entry.workspace_id)

    @property
    def root(self) -> Path:
        return Path(self.entry.root_path)

    @property
    def rules(self) -> WorkspaceRules:
        return WorkspaceRules.under(self.workspace_id, self.root, self.policy)

    @property
    def approval_root(self) -> list[str | None]:
        return [self.entry.root_path, self.approved_identity]

    def ignore_rules(self) -> WorkspaceIgnore:
        return WorkspaceIgnore(self.root, self.policy.ignore_patterns)

    def survey(self, found=None):
        return survey_workspace(self.root, declarations=self.policy.sources,
                                discovers=self.policy.discovery.enabled, ignore_rules=self.ignore_rules(), found=found)


class ApprovalStale(ValueError):
    """A setup or ``add`` approval no longer describes the workspace: its rules, its ignore files or what its
    declarations select changed since. No further file can be published under that approval."""


@dataclass(frozen=True)
class Approval:
    """What a setup or ``add`` approval binds for one workspace: the rules it was made under and the files it listed.

    ``policy_sha256`` and ``ignore_files`` are the composed rules and the ignore files the listing read. ``files``
    gives each listed file's lane, the declaration that owns it (None for discovery), the path its owner reached it
    by, and every declaration that selects it, owner first; ``declared_matches`` how many files each declaration
    selected. File contents are not bound: a file edited after the approval is read as it is. ``unread`` tells the
    person what the listing could not see. A build leaves it as the index has it, and a later sweep takes it in.
    """

    policy_sha256: str
    ignore_files: tuple[tuple[str, bool, str | None], ...]
    files: dict[str, tuple[str, str | None, str | None, tuple[str, ...]]]
    declared_matches: dict[str, int]
    anchors: dict[str, tuple[str, str]]
    unread: tuple[Unread, ...] = ()

    @classmethod
    def listed(cls, policy, survey) -> Approval:
        """The approval of what ``survey``, a look under ``policy``, lists."""
        return cls(policy.policy_hash, _ignore_evidence(survey),
                   {key: (seen.lane, seen.source_name, seen.spelling, survey.selectors.get(key, ()))
                    for key, seen in survey.files.items()},
                   dict(survey.declared_matches), dict(survey.anchors), survey.unread)

    def rules_for(self, workspace: CandidateWorkspace) -> WorkspaceRules:
        """The workspace's rules under the policy this approval was made with."""
        return replace(workspace.rules, policy_sha256=self.policy_sha256)

    def export(self) -> dict:
        """The exact selection and rules that travel with the approval, without file contents."""
        return asdict(self)

    @classmethod
    def from_export(cls, data: dict) -> Approval:
        """Restore an approval from its JSON representation; missing evidence cannot grant approval."""
        try:
            if set(data) != {'policy_sha256', 'ignore_files', 'files', 'declared_matches', 'anchors', 'unread'}:
                raise ValueError('missing or unexpected fields')
            if not is_sha256(data['policy_sha256']) or not isinstance(data['ignore_files'], list):
                raise ValueError('invalid rule evidence')
            ignores = _restored_ignore_files(data['ignore_files'])
            matches = data['declared_matches']
            anchors = _restored_anchors(data['anchors'], matches)
            files = _restored_files(data['files'], matches)
            return cls(data['policy_sha256'], ignores, files, dict(matches), anchors,
                       tuple(Unread(**gap) for gap in data['unread']))
        except (AttributeError, TypeError, ValueError, KeyError) as exc:
            raise ValueError(f'invalid workspace approval: {exc}') from exc

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.export()).encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class WorkspaceApproval:
    """An approved listing bound to the registration and directory that supplied it."""

    workspace_id: str
    root_path: str
    root_identity: str
    selection: Approval

    @classmethod
    def listed(cls, workspace: CandidateWorkspace) -> WorkspaceApproval:
        from daecore.workspace.filesystem import root_identity

        identity = root_identity(workspace.root)
        survey = workspace.survey()
        if problem := survey.unusable:
            raise ApprovalStale(f'{workspace.root} cannot be listed: {problem}')
        if not identity or root_identity(workspace.root) != identity:
            raise ApprovalStale(f'{workspace.root} changed while Daecore listed it; try again')
        return cls(workspace.workspace_id, workspace.entry.root_path, identity, Approval.listed(workspace.policy, survey))

    def validate(self, entry) -> None:
        from daecore.workspace.filesystem import root_identity
        from daecore.workspace.identity import root_key

        same = (entry is not None and self.workspace_id == entry.workspace_id
                and root_key(self.root_path) == root_key(entry.root_path))
        if not same or root_identity(Path(entry.root_path)) != self.root_identity:
            raise ApprovalStale('approved workspace identity does not match its registry entry')


def _restored_ignore_files(listed: list) -> tuple:
    ignores = tuple((path, local, digest) for path, local, digest in listed)
    if not all(_is_ignore_file(*item) for item in ignores):
        raise ValueError('invalid ignore file')
    return ignores


def _is_ignore_file(path, local, digest) -> bool:
    return isinstance(path, str) and type(local) is bool and (digest is None or is_sha256(digest))


def _restored_anchors(listed: dict, matches: dict) -> dict:
    anchors = {name: (path, kind) for name, (path, kind) in listed.items()}
    known = all(_is_anchor(*anchor) for anchor in anchors.values())
    if not known or not all(name in anchors and _is_count(n) for name, n in matches.items()):
        raise ValueError('invalid declaration')
    return anchors


def _is_anchor(path, kind) -> bool:
    return isinstance(path, str) and kind in ('file', 'folder', 'missing', 'unlistable')


def _is_count(value) -> bool:
    return type(value) is int and value >= 0


def _restored_files(listed: dict, matches: dict) -> dict:
    files = {}
    for key, (lane, owner, spelling, selectors) in listed.items():
        if not isinstance(selectors, list) or not all(name in matches for name in selectors):
            raise ValueError('invalid selecting declarations')
        if not _inside_workspace(key) or not _is_selection(lane, owner, spelling, selectors):
            raise ValueError('invalid file selection')
        files[key] = lane, owner, spelling, tuple(selectors)
    return files


def _inside_workspace(key: str) -> bool:
    return bool(key) and not Path(key).is_absolute() and '..' not in Path(key).parts


def _is_selection(lane, owner, spelling, selectors: list) -> bool:
    """Whether a file's owner fits its lane: discovery names none, and a declared file's owner selects it first."""
    if lane == 'declared':
        return bool(selectors) and selectors[0] == owner and isinstance(spelling, str)
    return (lane, owner, spelling, selectors) == ('discovered', None, None, [])


def check_approval(workspace: CandidateWorkspace, approval: Approval):
    """Look at the workspace again, reading no file, and raise ``ApprovalStale`` unless the approval still describes
    it; return the look."""
    survey = workspace.survey()
    if faults := [*_rule_faults(workspace, approval, survey), *_emptied_declarations(approval, survey)]:
        more = f' (and {len(faults) - 5} more)' if len(faults) > 5 else ''
        raise ApprovalStale(f'the approval of {workspace.workspace_id} no longer describes it: '
                            f'{"; ".join(faults[:5])}{more}')
    return survey


def _rule_faults(workspace: CandidateWorkspace, approval: Approval, survey):
    if survey.unusable:
        yield f'its folder cannot be listed ({survey.unusable})'
    if approval.policy_sha256 != workspace.policy.policy_hash:
        yield 'its rules changed'
    if _ignore_evidence(survey) != approval.ignore_files:
        yield 'an ignore file changed'


def _emptied_declarations(approval: Approval, survey):
    """The declarations that selected files and select none now. A file another declaration now owns is built under
    its owner now, as any build would build it."""
    for name in (name for name, count in approval.declared_matches.items() if count):
        selects = survey.declared_matches.get(name) or name in survey.unlisted_declarations
        if not selects and not survey.missing_file_anchor(name, approval.anchors):
            yield f'declaration {name!r} selects no file now'


def _ignore_evidence(survey) -> tuple:
    return tuple(sorted(tuple(item) for item in survey.ignore_files))


__all__ = ['Approval', 'ApprovalStale', 'CandidateWorkspace', 'WorkspaceApproval', 'check_approval']
