"""Interactive commands for moving saved memories between devices."""
from __future__ import annotations

import os
import sys
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from daecore import exit_codes, term
from daecore.cli import data
from daecore.config import load_config
from daecore.transfer.contracts import ExportOutcome, ImportOutcome
from daecore.transfer.export import export_memories
from daecore.transfer.import_flow import import_memories


def _stream_is_console(stream) -> bool:
    try:
        if not stream.isatty():
            return False
        fd = stream.fileno()
    except Exception:  # noqa: BLE001 - a stream without isatty is non-interactive
        return False
    if os.name != 'nt':
        return True
    # Windows character devices such as NUL can pass isatty without a console.
    import ctypes
    import msvcrt

    mode = ctypes.c_uint32()
    handle = msvcrt.get_osfhandle(fd)
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))


def _interactive_ready(chrome) -> bool:
    return _stream_is_console(sys.stdin) and _stream_is_console(chrome)


# Each file command's screen: its title, its failed verdict, and what a plan not approved leaves unchanged.
_SCREENS = {
    'export': ('Exporting memories', 'Export did not finish', 'No export file was saved'),
    'import': ('Adding memories from another device', 'Import did not finish', 'No memories were added'),
}


def _ask(prompt, step, *, flow, stream, input_fn):
    """One reviewed plan's question, through the approval owner, and its decision."""
    from daecore import approval

    def decide():
        decision = approval.approve_binary(prompt=prompt, assume_yes=False, dry_run=False, stream=stream,
                                           input_fn=input_fn)
        if decision.status is approval.ApprovalStatus.REFUSED:
            # These commands have no --yes, so a refusal names only what happened.
            return approval.ApprovalDecision(decision.status, decision.detail.partition('; pass --yes')[0])
        return decision

    return approval.ask(flow, decide, step=step, stream=stream)


def approve_export(preview, *, stream, input_fn=None, flow=None):
    """Return the approval decision. Callers must check its approved field."""
    from daecore.memory.native_providers import NATIVE_MEMORY_PROVIDERS

    counts = preview.manifest.counts
    total = f'{counts["records"]:,}'
    converted = counts['converted_native_records']
    if converted:
        agents = [provider.display_name for provider in NATIVE_MEMORY_PROVIDERS if provider.kind in preview.converted_kinds]
        if len(preview.converted_kinds) > len(agents):
            agents.append('other connected agents' if agents else 'connected agents')
        sources = ' and '.join(agents) or 'connected agents'
        total += f': {counts["preserved_records"]:,} saved, and {converted:,} from {sources} that become saved memories'
    rows = [('Memories', total)]
    if combined := counts['combined_native_duplicates']:
        duplicates = term.count(combined, 'agent memory', 'agent memories')
        verb = 'is' if combined == 1 else 'are'
        rows.append(('Duplicates', f'{duplicates} with the same text as another memory {verb} combined'))
    if preview.withheld_native_records:
        rows.append(('Withheld', f"{term.count(preview.withheld_native_records, 'agent memory', 'agent memories')} "
                                 'this device erased'))
    rows.extend((('Not included', 'documents, settings and agent app connections'), ('Folder', str(preview.folder))))
    term.review(rows, stream=stream)
    amount = term.count(counts['records'], 'memory', 'memories')
    return _ask(f'Export {amount} to {preview.folder}?', 'Approve export', flow=flow, stream=stream, input_fn=input_fn)


def show_export_code(code, *, stream):
    term.emit_line('', stream=stream)
    term.emit_line(f'Code: {code.reveal()}', stream=stream, required=True)


def read_export_code(prompt, *, stream):
    """Echo the code during entry and erase the entire input, including wrapped lines, on return."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import DummyHistory
    from prompt_toolkit.output.defaults import create_output

    session = PromptSession(output=create_output(stdout=stream), history=DummyHistory(), erase_when_done=True)
    return session.prompt(prompt, is_password=False)


def enter_export_code(attempt, reason, *, stream, read=None):
    if reason:
        term.paragraph(reason, stream=stream)
    try:
        return (read or read_export_code)('Code: ' if attempt == 1 else f'Code ({attempt}/3): ', stream=stream)
    except (EOFError, KeyboardInterrupt):
        return None


def approve_import(preview, *, stream, input_fn=None, show_time=term.format_when, flow=None):
    """Return the approval decision. Callers must check its approved field."""
    from daecore.transfer.capacity import space_detail

    manifest = preview.manifest
    when = show_time(datetime.fromisoformat(manifest.created_at))
    amount = term.count(preview.new_records, 'memory', 'memories')
    rows = [('From', f'{manifest.device_label}, exported {when}'), ('Adding', f'{amount} to your saved memories')]
    if preview.already_here:
        rows.append(('Already here', f'{term.count(preview.already_here, "memory", "memories")}; '
                                     'this device keeps its copy'))
    if preview.skipped_records:
        subject = term.count(preview.skipped_records, 'memory', 'memories')
        verb = 'depends' if preview.skipped_records == 1 else 'depend'
        rows.append(('Skipped', f'{subject} that {verb} on corrections from the other device'))
    if preview.withheld_records:
        rows.append(('Withheld', f"{term.count(preview.withheld_records, 'memory', 'memories')} this device erased or undid"))
    if preview.removed_links:
        rows.append(('Links left out', term.count(preview.removed_links, 'link')))
    for offer in preview.project_offers:
        if len(offer.targets) > 1:
            folders = ', '.join(target.label for target in offer.targets)
            rows.append((offer.display_name, f'{folders} share this Git remote. '
                                             'Run `daecore add FOLDER` on the folder to link.'))
    rows.append(('Not included', 'documents'))
    rows.extend(('Space' if index == 0 else '', space_detail(volume)) for index, volume in enumerate(preview.space))
    term.review(rows, stream=stream)
    prompt = (f'Add {amount} from {manifest.device_label}?' if preview.new_records else
              f'Import from {manifest.device_label}?')
    return _ask(prompt, 'Approve import', flow=flow, stream=stream, input_fn=input_fn)


class FileScreen(ExitStack):
    """Own the live work and prompts, keeping the settled title at the preview."""

    def __init__(self, *, stream, as_json=False):
        from daecore.time_utils import calendar

        super().__init__()
        self.stream = stream
        self.as_json = as_json
        self.show_time = calendar().show if as_json else term.format_when
        self.started = time.monotonic()
        self.flow = None
        self.kind = None
        # The last approval asked, so a plan not approved ends with what it left unchanged.
        self.decision = None
        self.untitled = None
        self.work = ExitStack()
        self.bar = None
        self.step = None

    def _end_step(self):
        self.work.close()
        self.bar = self.step = None

    def _work_flow(self):
        if self.flow is not None and not self.flow.finished:
            return self.flow
        if self.untitled is None:
            self.untitled = self.enter_context(term.child_flow(stream=self.stream))
        return self.untitled

    def __exit__(self, *exception):
        # Return the live row before its flow closes, even on an interrupted prompt.
        self.callback(self._end_step)
        return super().__exit__(*exception)

    def _open(self, kind):
        self._end_step()
        if self.untitled is not None:
            self.untitled.finish('complete')
            self.untitled = None
        if self.flow is None:
            title, failed, _unchanged = _SCREENS[kind]
            self.kind = kind
            self.flow = self.enter_context(term.lifecycle(title, stream=self.stream, started=self.started,
                                                          verdicts={'failed': failed}))
        return self.flow

    def _decide(self, ask) -> bool:
        self.decision = ask()
        return self.decision.approved

    def enter_code(self, attempt, reason, *, read=None):
        self._end_step()
        if not self.as_json:
            self._work_flow()
        return enter_export_code(attempt, reason, stream=self.stream, read=read)

    def approve_export(self, preview, *, input_fn=None):
        flow = self._open('export')
        return self._decide(lambda: approve_export(preview, stream=self.stream, input_fn=input_fn, flow=flow))

    def approve_forget(self, request, *, input_fn=None):
        """A forget request waiting to erase memories the export would hold: erase them now, or stop the export."""
        from daecore.cli.common import forget_scope_label

        flow = self._open('export')
        count = term.count(request.record_count, 'memory', 'memories')
        when = self.show_time(request.execute_after)
        dot = term.glyph('·', self.stream)
        them = 'this memory' if request.record_count == 1 else f'these {count}'
        if request.status == 'executing':
            state, prompt = f'due {when}, already erasing', f'Finish erasing {them} now, before exporting?'
        else:
            state, prompt = f'erased after {when}', f"Erase {them} now, before exporting? It can't be undone."
        term.review([('Forget request', f'{forget_scope_label(request.scope)} {dot} {count} {dot} {state}')],
                    stream=self.stream)
        try:
            return self._decide(lambda: _ask(prompt, 'Approve erasure', flow=flow, stream=self.stream,
                                             input_fn=input_fn))
        except KeyboardInterrupt:
            # Interrupting this offer is a no: it starts nothing early and stops the export.
            from daecore.approval import ApprovalDecision, ApprovalStatus

            self.decision = ApprovalDecision(ApprovalStatus.DECLINED, 'interrupted')
            return False

    def approve_link(self, offer, *, input_fn=None):
        from daecore.cli.common import project_link_prompt

        self._end_step()
        return term.confirm(project_link_prompt(offer.display_name, offer.targets[0].label, offer.reason),
                            stream=self.stream, input_fn=input_fn)

    def approve_import(self, preview, *, input_fn=None):
        flow = self._open('import')
        return self._decide(lambda: approve_import(preview, stream=self.stream, input_fn=input_fn,
                                                   show_time=self.show_time, flow=flow))

    def saved(self, code, outcome):
        self._end_step()
        self.flow.finish('complete', title='Export file saved',
                         detail=f'{outcome.path} ({term.format_bytes(outcome.total_bytes)})')
        show_export_code(code, stream=self.stream)

    def progress(self, label, counts):
        if self.as_json:
            return
        total = counts[1] if counts is not None else None
        if self.step != (label, total):
            self._end_step()
            self.step = label, total
            flow = self._work_flow()
            if total is None:
                self.work.enter_context(term.loading(label, flow=flow))
            else:
                self.bar = self.work.enter_context(term.Progress(label, total, stream=self.stream))
        if self.bar is not None:
            self.bar.update(counts[0])

    def added(self, outcome):
        flow = self._open('import')
        if flow.finished:
            return
        if outcome.report == 'history_unavailable':
            flow.finish('complete', title='Already imported', detail=outcome.detail)
        elif outcome.report == 'repaired':
            flow.finish('complete', title='Import report repaired',
                        detail='The original report was restored. No memories were added again.')
        else:
            amount = term.count(outcome.counts['records'], 'memory', 'memories')
            title = 'Memories added' if outcome.counts['records'] else 'Nothing new to add'
            if outcome.detail == 'Project links updated':
                title = outcome.detail
            flow.finish('complete', title=title,
                        detail=(f'{amount} from {outcome.exporting_device} · search ready · verified'
                                if outcome.counts['records'] else f'Checked the export file from {outcome.exporting_device}.'))

    def offer_delete(self, outcome, path, *, input_fn=None):
        self.added(outcome)
        return term.confirm(f'Delete the export file {path}?', stream=self.stream, input_fn=input_fn)

    def _refused(self, outcome):
        # A no to the plan, or to erasing what a forget request holds, stops the command and needs no fix.
        unapproved = (self.flow is not None and not self.flow.finished and self.decision is not None
                      and not self.decision.approved)
        if isinstance(outcome, ImportOutcome) and outcome.refusal_code == 'insufficient_space' and not self.as_json:
            self._open('import').finish('failed', detail=outcome.detail)
        elif unapproved:
            from daecore.approval import close_unapproved

            close_unapproved(self.flow, self.decision, unchanged=_SCREENS[self.kind][2])
        elif self.flow is not None and not self.flow.finished:
            self.flow.finish('interrupted' if outcome.refusal_code == 'declined' else 'failed', detail=outcome.detail)
        elif not self.as_json:
            term.paragraph(outcome.detail, stream=sys.stderr)
        if outcome.recovery_command and not self.as_json and not unapproved:
            term.fix_hint(outcome.recovery_command, stream=sys.stderr)

    def _show_code(self, outcome):
        term.emit_line('', stream=self.stream)
        term.paragraph('You need this code to import the file. Keep it somewhere safe, apart from the file.',
                       indent=2, stream=self.stream)
        term.paragraph('It is shown only once. Memories saved on this device from now on are not in this file.',
                       indent=2, stream=self.stream)

    def finish(self, outcome):
        self._end_step()
        if not outcome.ok:
            self._refused(outcome)
        elif isinstance(outcome, ExportOutcome):
            self._show_code(outcome)
        else:
            self.added(outcome)
            if not self.as_json:
                detail = {'kept': 'Export file kept.', 'deleted': 'Export file deleted.',
                          'changed': 'The export file changed or was moved. It was left alone.',
                          'unavailable': f'The export file could not be deleted. {outcome.file_detail}'}
                if outcome.file_disposition:
                    term.paragraph(detail[outcome.file_disposition], indent=2, stream=self.stream)
        if self.as_json:
            data.emit_json(outcome.to_dict())
        if outcome.ok:
            return exit_codes.OK
        return exit_codes.USAGE if outcome.refusal_code == 'usage' else exit_codes.FAILED


def cmd_export(args) -> int:
    stream = sys.stderr if args.json else sys.stdout
    with FileScreen(stream=stream, as_json=args.json) as screen:
        if not _interactive_ready(stream):
            outcome = ExportOutcome(False, 'Open an interactive terminal to save an export file.', refusal_code='usage')
        else:
            outcome = export_memories(load_config(), folder=Path(args.folder),
                                      approve=screen.approve_export, approve_forget=screen.approve_forget, show_code=screen.saved,
                                      progress=None if args.json else screen.progress)
        return screen.finish(outcome)


def cmd_import(args) -> int:
    stream = sys.stderr if args.json else sys.stdout
    with FileScreen(stream=stream, as_json=args.json) as screen:
        if not _interactive_ready(stream):
            outcome = ImportOutcome(False, 'Open an interactive terminal to add saved memories.', refusal_code='usage')
        else:
            outcome = import_memories(load_config(), file=Path(args.file), enter_code=screen.enter_code,
                                      approve=screen.approve_import, approve_link=screen.approve_link,
                                      progress=None if args.json else screen.progress,
                                      offer_delete=None if args.json else screen.offer_delete,
                                      show_time=screen.show_time)
        return screen.finish(outcome)
