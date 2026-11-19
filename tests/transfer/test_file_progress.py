"""File commands report the work they actually perform through the shared terminal row."""
from functools import partial
from itertools import groupby

import pytest

from daecore.cli.commands.memory.transfer import FileScreen
from daecore.config import load_config
from daecore.term import loader
from daecore.transfer.export import export_memories
from daecore.transfer.export_file import KdfCost
from tests.term.shape import strip_ansi, terminal_screen
from tests.term.streams import ColorTTY, PlainTTY, Utf8Pipe
from tests.transfer._harness import cli_operation


@pytest.mark.parametrize('stream_type', [ColorTTY, Utf8Pipe], ids=['live', 'captured'])
def test_file_commands_render_each_wait_and_its_measured_work(homes, monkeypatch, stream_type):
    monkeypatch.setattr(loader, 'DELAY', 0)
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    homes.seed_source(imported=False, owned=2)
    homes.prepare_destination()
    homes.seed_destination_record()
    stream = stream_type()
    events = []

    def report(label, counts):
        events.append((label, counts))
        screen.progress(label, counts)
        if stream.isatty():
            rows = terminal_screen(stream.getvalue())
            working = [row for row in rows if '...' in row]
            assert len(working) == 1 and label + '...' in working[0], rows
            if counts:
                done, total = counts
                assert f'{done:,} / {total:,}' in ' '.join(rows[-3:])
        else:
            assert label + '...' not in stream.getvalue()

    codes = []
    with FileScreen(stream=stream) as screen, homes.as_source(), cli_operation('memory export'):
        def saved(code, outcome):
            screen.saved(code, outcome)
            codes.append(code)

        exported = export_memories(load_config(), folder=homes.exchange, kdf_cost=KdfCost(64, 1, 1),
                                   approve=partial(screen.approve_export, input_fn=lambda: 'y'),
                                   show_code=saved, progress=report)
        assert exported.ok, exported.detail
        screen.finish(exported)
    code, = codes
    size = exported.path.stat().st_size
    assert [key for key, _ in groupby(label for label, _ in events)] == [
        'Preparing saved memories', 'Writing the export file', 'Saving the export file', 'Finishing the export',
    ]
    written = [counts for _, counts in events if counts]
    assert written == sorted(written) and written[0] == (0, size) and written[-1] == (size, size)

    events.clear()
    with FileScreen(stream=stream) as screen:
        result = homes.import_file(
            exported.path, code, enter_code=partial(screen.enter_code, read=lambda *_, **__: code.reveal()),
            approve=partial(screen.approve_import, input_fn=lambda: 'y'), progress=report,
            offer_delete=partial(screen.offer_delete, input_fn=lambda: 'y'),
        )
        assert result.ok, result.detail
        assert result.file_disposition == 'deleted', result.file_detail
        screen.finish(result)

    groups = [(label, [counts for _, counts in group if counts])
              for label, group in groupby(events, key=lambda event: event[0])]
    # There can be several pinned canonical databases, each with its own page count.
    labels = [label for label, _ in groups if label != 'Copying recovery data']
    assert [label for label, _ in groupby(labels)] == [
        'Opening the export file', 'Checking the export file', 'Reading and checking memories',
        'Checking free space', 'Reading and checking memories', 'Checking memory history', 'Comparing with this device’s memories',
        'Pausing Daecore', 'Rechecking this device’s memories', 'Saving a recovery copy',
        'Adding saved memories', 'Updating search', 'Embedding texts', 'Updating search',
        'Verifying saved memories', 'Resuming Daecore', 'Saving the import result', 'Finishing the import',
        'Checking the file before deletion',
    ]
    staged = [count for label, count in events if label == 'Reading and checking memories']
    assert staged == sorted(staged) and all(total == size for _, total in staged) and staged[-1] == (size, size)
    copies = [counts for label, counts in groups if label == 'Copying recovery data']
    assert copies
    for index, (label, _) in enumerate(groups):
        if label == 'Copying recovery data':
            assert groups[index - 1][0] == groups[index + 1][0] == 'Saving a recovery copy'
    for counts in copies:
        total = counts[0][1]
        assert total > 0 and counts[0] == (0, total) and counts[-1] == (total, total)
        assert counts == sorted(counts)
    assert dict(groups)['Embedding texts'] == [(0, 2), (1, 2), (2, 2)]
    indexed = [counts for label, counts in events if label == 'Updating search' and counts is not None]
    assert list(dict.fromkeys(indexed)) == [(0, 2), (2, 2)]
    deletion = dict(groups)['Checking the file before deletion']
    assert deletion[0] == (0, size) and deletion[-1] == (size, size)
    settled = '\n'.join(terminal_screen(stream.getvalue()))
    assert '...' not in settled
    assert settled.count('Export file saved') == settled.count('Memories added') == 1
    assert 'Export file deleted.' in settled


@pytest.mark.parametrize('stream_type', [ColorTTY, PlainTTY])
def test_quick_file_steps_leave_no_loader_or_bar(monkeypatch, stream_type):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setattr(loader, 'DELAY', 60)
    stream = stream_type()
    with FileScreen(stream=stream) as screen:
        screen.enter_code(1, None, read=lambda *_, **__: 'code')
        screen.progress('Checking the export file', None)
        screen.progress('Reading and checking memories', (0, 24))
        screen.progress('Reading and checking memories', (24, 24))
    assert '...' not in strip_ansi(stream.getvalue())
    assert terminal_screen(stream.getvalue()) == []
