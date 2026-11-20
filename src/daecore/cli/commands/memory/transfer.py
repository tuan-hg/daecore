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
    # On Windows ``isatty`` is true for every character device, including
    # ``NUL``; only a handle the console subsystem recognizes can prompt.
    import ctypes
    import msvcrt

    mode = ctypes.c_uint32()
    handle = msvcrt.get_osfhandle(fd)
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(mode)))


def _interactive_ready(chrome) -> bool:
    return _stream_is_console(sys.stdin) and _stream_is_console(chrome)


def _row(label, detail, *, stream):
    term.step('info', label, detail=detail, persistent=True, stream=stream)


def approve_export(preview, *, stream, input_fn=None):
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
    _row('Memories', total, stream=stream)
    if combined := counts['combined_native_duplicates']:
        duplicates = term.count(combined, 'agent memory', 'agent memories')
        verb = 'is' if combined == 1 else 'are'
        _row('Duplicates', f'{duplicates} with the same text as another memory {verb} combined', stream=stream)
    if preview.withheld_native_records:
        _row('Withheld by this device’s forget decisions',
             term.count(preview.withheld_native_records, 'agent memory', 'agent memories'), stream=stream)
    _row('Not included', 'documents, settings and agent app connections', stream=stream)
    _row('Folder', str(preview.folder), stream=stream)
    return term.confirm('Continue?', stream=stream, input_fn=input_fn)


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


def approve_import(preview, *, stream, input_fn=None, show_time=term.format_when):
    from daecore.transfer.capacity import space_detail

    manifest = preview.manifest
    when = show_time(datetime.fromisoformat(manifest.created_at))
    _row('From', f'{manifest.device_label}, exported {when}', stream=stream)
    amount = term.count(preview.new_records, 'memory', 'memories')
    _row('Adding', f'{amount} to your saved memories', stream=stream)
    if preview.already_here:
        _row('Already here', f'{term.count(preview.already_here, "memory", "memories")}; this device keeps its copy',
             stream=stream)
    if preview.skipped_records:
        subject = term.count(preview.skipped_records, 'memory', 'memories')
        verb = 'depends' if preview.skipped_records == 1 else 'depend'
        _row('Skipped', f'{subject} that {verb} on corrections from the other device', stream=stream)
    if preview.withheld_records:
        _row('Withheld by this device’s forget decisions',
             term.count(preview.withheld_records, 'memory', 'memories'), stream=stream)
    if preview.removed_links:
        _row('Links left out', term.count(preview.removed_links, 'link'), stream=stream)
    for offer in preview.project_offers:
        if len(offer.targets) > 1:
            folders = ', '.join(target.label for target in offer.targets)
            _row(offer.display_name, f'{folders} share this Git remote. '
                 'Run `daecore add FOLDER` on the folder to link.', stream=stream)
    _row('Not included', 'documents', stream=stream)
    for volume in preview.space:
        _row('Space', space_detail(volume), stream=stream)
    return term.confirm('Import?', stream=stream, input_fn=input_fn)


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

    def _open(self, title):
        self._end_step()
        if self.untitled is not None:
            self.untitled.finish('complete')
            self.untitled = None
        if self.flow is None:
            self.flow = self.enter_context(term.lifecycle(title, stream=self.stream, started=self.started))
        return self.flow

    def enter_code(self, attempt, reason, *, read=None):
        self._end_step()
        if not self.as_json:
            self._work_flow()
        return enter_export_code(attempt, reason, stream=self.stream, read=read)

    def approve_export(self, preview, *, input_fn=None):
        self._open('Export memories')
        return approve_export(preview, stream=self.stream, input_fn=input_fn)

    def approve_forget(self, request, *, input_fn=None):
        from daecore.cli.common import forget_scope_label

        self._open('Export memories')
        count = term.count(request.record_count, 'memory', 'memories')
        _row('Permanent forget', f'{forget_scope_label(request.scope)} · {count}', stream=self.stream)
        when = self.show_time(request.execute_after)
        if request.status == 'executing':
            prompt = f'The permanent forget scheduled for {when} has started. Finish it now to continue exporting?'
        else:
            prompt = (f'A permanent forget is scheduled for {when}. Run it now so it isn\'t left behind? '
                      "It can't be undone after that.")
        try:
            return term.confirm(prompt, stream=self.stream, input_fn=input_fn)
        except KeyboardInterrupt:
            return False
        except RuntimeError as exc:
            if isinstance(exc.__cause__, EOFError):
                return False
            raise

    def approve_link(self, offer, *, input_fn=None):
        from daecore.cli.common import project_link_prompt

        self._end_step()
        return term.confirm(project_link_prompt(offer.display_name, offer.targets[0].label, offer.reason),
                            stream=self.stream, input_fn=input_fn)

    def approve_import(self, preview, *, input_fn=None):
        self._open('Add memories from another device')
        return approve_import(preview, stream=self.stream, input_fn=input_fn, show_time=self.show_time)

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
        flow = self._open('Add memories from another device')
        if not flow.finished:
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

    def finish(self, outcome):
        self._end_step()
        if not outcome.ok:
            if isinstance(outcome, ImportOutcome) and outcome.refusal_code == 'insufficient_space' and not self.as_json:
                self._open('Add memories from another device').finish('failed', title='Not enough space', detail=outcome.detail)
            elif self.flow is not None and not self.flow.finished:
                self.flow.finish('interrupted' if outcome.refusal_code == 'declined' else 'failed', detail=outcome.detail)
            elif not self.as_json:
                term.paragraph(outcome.detail, stream=sys.stderr)
            if outcome.recovery_command and not self.as_json:
                term.fix_hint(outcome.recovery_command, stream=sys.stderr)
        elif isinstance(outcome, ExportOutcome):
            term.emit_line('', stream=self.stream)
            term.paragraph('You need this code to import the file. Keep it somewhere safe, apart from the file.',
                           indent=2, stream=self.stream)
            term.paragraph('It is shown only once. Memories saved on this device from now on are not in this file.',
                           indent=2, stream=self.stream)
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
