"""Interactive commands for moving saved memories between devices."""
from __future__ import annotations

import os
import sys
import time
from contextlib import ExitStack
from functools import partial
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


def approve_import(preview, *, stream, input_fn=None):
    manifest = preview.manifest
    _row('From', f'{manifest.device_label}, exported {term.format_when(manifest.created_at)}', stream=stream)
    added = manifest.counts['records'] - preview.withheld_records
    _row('Adding', f'{term.count(added, "memory", "memories")} to your saved memories', stream=stream)
    if preview.withheld_records:
        _row('Withheld by this device’s forget decisions',
             term.count(preview.withheld_records, 'memory', 'memories'), stream=stream)
    _row('Not included', 'documents', stream=stream)
    return term.confirm('Import?', stream=stream, input_fn=input_fn)


class FileScreen(ExitStack):
    """Open the titled flow at preview, after code entry, and keep it through the result."""

    def __init__(self, *, stream, as_json=False):
        super().__init__()
        self.stream = stream
        self.as_json = as_json
        self.started = time.monotonic()
        self.flow = None

    def _open(self, title):
        if self.flow is None:
            self.flow = self.enter_context(term.lifecycle(title, stream=self.stream, started=self.started))
        return self.flow

    def approve_export(self, preview, *, input_fn=None):
        self._open('Export memories')
        return approve_export(preview, stream=self.stream, input_fn=input_fn)

    def approve_import(self, preview, *, input_fn=None):
        self._open('Add memories from another device')
        return approve_import(preview, stream=self.stream, input_fn=input_fn)

    def saved(self, code, outcome):
        self.flow.finish('complete', title='Export file saved',
                         detail=f'{outcome.path} ({term.format_bytes(outcome.total_bytes)})')
        show_export_code(code, stream=self.stream)

    def progress(self, stage, detail):
        label = {'writing': detail, 'published': 'Rebuilding search', 'indexed': 'Verifying saved memories'}.get(stage)
        if label:
            term.step('info', label, stream=self.stream)

    def finish(self, outcome):
        if not outcome.ok:
            if self.flow is not None and not self.flow.finished:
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
            amount = term.count(outcome.counts['records'], 'memory', 'memories')
            self._open('Add memories from another device').finish(
                'complete', title='Memories added',
                detail=f'{amount} from {outcome.exporting_device} · search ready · verified',
            )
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
                                      approve=screen.approve_export, show_code=screen.saved, progress=screen.progress)
        return screen.finish(outcome)


def cmd_import(args) -> int:
    stream = sys.stderr if args.json else sys.stdout
    with FileScreen(stream=stream, as_json=args.json) as screen:
        if not _interactive_ready(stream):
            outcome = ImportOutcome(False, 'Open an interactive terminal to add saved memories.', refusal_code='usage')
        else:
            outcome = import_memories(load_config(), file=Path(args.file), enter_code=partial(enter_export_code, stream=stream),
                                      approve=screen.approve_import, progress=screen.progress,
                                      show_time=None if args.json else term.format_when)
        return screen.finish(outcome)
