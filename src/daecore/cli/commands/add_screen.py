"""What ``daecore add`` shows: its title, the short review of a plan, and its one question."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from daecore import term
from daecore.workspace import intake, intake_review
from daecore.workspace.reattach import ReattachPlan


def add_flow(root, preview: bool, out: TextIO):
    """add's screen: its title and its verdicts in plain words."""
    if preview:
        return term.lifecycle(f'Previewing {root}', stream=out, verdicts={
            'complete': 'Preview only', 'partial': 'Added in part', 'failed': 'Preview did not finish'})
    return term.lifecycle(f'Adding {root}', stream=out, verdicts={
        'ready': 'Workspace ready', 'partial': 'Added in part', 'failed': 'Add did not finish'})


def agent_memory_note() -> str:
    from daecore.memory.native_providers import NATIVE_MEMORY_PROVIDERS

    apps = ' and '.join(item.display_name for item in NATIVE_MEMORY_PROVIDERS if item.workspace_scoped)
    return (
        f'{apps} memory for this folder connects at the next sync, '
        'unless you disconnected it or left it unticked in setup'
    )


def render_plan(plan, out: TextIO, report=None) -> None:
    """What add does, in short, before its question and as a preview's answer. A move names both
    folders and anything that changes."""
    rows = _move_rows(plan) if isinstance(plan, ReattachPlan) else _intake_rows(plan, out)
    term.panel('', rows + ([] if report is None else _review_rows(report)), stream=out)


def _move_rows(plan) -> list[tuple[str, str]]:
    """Which workspace a move concerns, its two folders and what changes. One that only its files suggest says so."""
    old, new = str(Path(plan.old_root)), str(Path(plan.new_root))
    if plan.likeness is not None:
        found, held = plan.likeness.found, plan.likeness.held
        rows = [('Looks like', f"your {plan.display_name} workspace: {found:,} of its {term.count(held, 'file')} "
                               f"{'is' if held == 1 else 'are'} here"),
                ('Old folder', f'{old} (not found)'), ('New folder', new)]
    elif old == new:
        rows = [('Workspace', plan.display_name), ('Folder', new), ('Found', 'a different folder than before, such as a fresh clone')]
    else:
        rows = [('Workspace', plan.display_name), ('Old folder', old), ('New folder', new)]
    return rows + [('Changes', note) for note in plan.unpreserved]


def _intake_rows(plan, out: TextIO) -> list[tuple[str, str]]:
    entry = plan.entry
    rows = [('Workspace', _name(plan, out))]
    if plan.is_update:
        partial = intake.workspace_publication(entry) == 'partial'
        rows.append(('Added before', 'some files are already searchable' if partial else 'its files are not indexed yet'))
    if entry.git_remote:
        rows.append(('Git remote', entry.git_remote))
    rows.append(('Files', f'{plan.document_count:,} to index' if plan.document_count else 'nothing to index yet'))
    rows += labelled('Not readable', intake_review.unread_lines(plan.unread))
    if not plan.is_update:
        rows.append(('Agent memory', agent_memory_note()))
    return rows


def _name(plan, out: TextIO) -> str:
    """The workspace's name, told apart from another workspace of the same name."""
    from daecore.workspace.identity import qualified_name

    entry, name = plan.entry, plan.entry.display_name
    if all(other.display_name != name or other.workspace_id == entry.workspace_id for other in plan.registry.workspaces):
        return name
    return f"{qualified_name(name, entry.workspace_id)} {term.glyph('·', out)} another workspace is also called {name}"


def _review_rows(report) -> list[tuple[str, str]]:
    """What the look at the files found before the question, and nothing when it found nothing: each flagged
    group with the limits of the look and where later suggestions appear, then any file it could not check."""
    findings = intake_review.review_findings(report)
    if findings:
        if report['copies_only']:
            findings.append('PDF, Word, PowerPoint and HTML files are checked only for exact copies before indexing')
        findings.append('`daecore sources --review` lists any more after indexing')
    return labelled('Suggestions', findings) + labelled('Not checked', intake_review.review_gaps(report))


def labelled(label: str, lines: list[str]) -> list[tuple[str, str]]:
    """Panel rows that carry one label together."""
    return [('' if index else label, line) for index, line in enumerate(lines)]


@dataclass(frozen=True)
class Question:
    """add's one question. ``input_fn`` stands in for the person's answer, for previews."""

    out: TextIO
    assume_yes: bool
    input_fn: object = None

    @property
    def interactive(self) -> bool:
        """Whether a person can answer here."""
        try:
            return not self.assume_yes and sys.stdin.isatty()
        except (AttributeError, OSError, ValueError):
            return False

    def ask(self, flow, plan, report):
        """Ask beneath the review. Returns the plan to apply, smaller when the person chose to leave flagged files
        out and None when a folder that looks moved is another one, and the decision."""
        from daecore.approval import ask

        step, prompt = _wording(plan)
        chosen = plan

        def decide():
            nonlocal chosen
            chosen, decision = self._decide(plan, report, prompt)
            return decision

        decision = ask(flow, decide, step=step, stream=self.out)
        return chosen, decision

    def _decide(self, plan, report, prompt: str):
        from daecore.approval import approve_binary

        if isinstance(plan, ReattachPlan) and plan.likeness is not None:
            return self._decide_likely_move(plan, prompt)
        if report and (offer := _IgnoreOffer.of(plan, report)):
            if (smaller := offer.smaller()) is not None:
                return self._decide_what_to_leave_out(offer, smaller, prompt)
            term.paragraph(_LISTING_CHANGED, stream=self.out)
        return plan, approve_binary(prompt=prompt, assume_yes=self.assume_yes, dry_run=False, stream=self.out,
                                    input_fn=self.input_fn)

    def _choose(self, prompt: str, choices: list[tuple[str, str]]) -> str:
        return term.choose(prompt, [*choices, ('n', 'Cancel')], default='n', stream=self.out, input_fn=self.input_fn)

    def _decide_likely_move(self, plan, prompt: str):
        """A folder that only looks like a moved workspace needs a person's answer."""
        if self.input_fn is None and not self.interactive:
            # A copy or a fresh clone looks the same, so --yes cannot answer this.
            from daecore.workspace.scope import command_argument

            return plan, _decision('REFUSED', (
                f'only you can tell whether {plan.display_name} moved here; run this again in a terminal without --yes, '
                f'or run `daecore remove {command_argument(plan.display_name)}` first to add a new workspace'))
        choice = self._choose(prompt, [
            ('y', f'Yes, use this folder for {plan.display_name}. Its settings and memories stay'),
            ('s', 'No, this is another folder. Add it as a new workspace')])
        if choice == 'n':
            return plan, _decision('DECLINED', 'operator declined the plan')
        if choice == 's':
            return None, _decision('APPROVED', 'you said this is another folder')
        return plan, _decision('APPROVED', f'you said {plan.display_name} moved here')

    def _decide_what_to_leave_out(self, offer: _IgnoreOffer, smaller, prompt: str):
        """Flagged files that ignore lines can leave out add a choice: index everything, save the lines and index
        the rest, or cancel."""
        from daecore.approval import ANSWERED_YES

        plan = offer.plan
        term.paragraph('Lines to save in daecore.toml:', stream=self.out)
        term.block(smaller.review.block(plan.entry.workspace_id), stream=self.out)
        choice = self._choose(prompt, [
            ('y', f"Index all {term.count(plan.document_count, 'file')}"),
            ('s', f"Save these lines and index {term.count(smaller.document_count, 'file')}")])
        if choice == 'n':
            return plan, _decision('DECLINED', 'operator declined the plan')
        if choice == 'y':
            return plan, _decision('APPROVED', ANSWERED_YES)
        smaller = offer.smaller()
        if smaller is None:
            term.paragraph(_LISTING_CHANGED, stream=self.out)
            return plan, _decision('DECLINED', _LISTING_CHANGED)
        return smaller, _decision('APPROVED', 'you chose to leave the flagged files out')


def _decision(status: str, detail: str):
    from daecore.approval import ApprovalDecision, ApprovalStatus

    return ApprovalDecision(ApprovalStatus[status], detail)


_LISTING_CHANGED = 'The listing changed during review. Run add again for updated ignore lines.'


@dataclass(frozen=True)
class _IgnoreOffer:
    """The ignore lines a review suggests for a plan, and the flagged files they leave out."""

    plan: intake.WorkspaceIntakePlan
    patterns: tuple[str, ...]
    flagged: frozenset[str]

    @classmethod
    def of(cls, plan, report) -> _IgnoreOffer | None:
        groups = [group for group in report['groups'] if group['ignore_line']]
        if not groups:
            return None
        return cls(plan, tuple(group['ignore_line'] for group in groups),
                   frozenset(file['path'] for group in groups for file in group['files']))

    def smaller(self):
        """The plan without those files, or None when the folder no longer holds exactly what was reviewed."""
        return self.plan.excluding(self.patterns, self.flagged)


def _wording(plan) -> tuple[str, str]:
    """The approval step's label and the one question add asks."""
    if isinstance(plan, ReattachPlan):
        if plan.likeness is not None:
            return 'Confirm the move', f'Did {plan.display_name} move to this folder?'
        return 'Approve the folder', f'Use this folder for {plan.display_name} from now on?'
    name, files = plan.entry.display_name, term.count(plan.document_count, 'file')
    if plan.is_update:
        return 'Approve indexing', f'Index the {files} in {name}?'
    return 'Approve adding', f'Add {name} and index its {files}?' if plan.document_count else f'Add {name}?'


__all__ = ['Question', 'add_flow', 'agent_memory_note', 'labelled', 'render_plan']
