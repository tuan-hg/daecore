"""Exercise actual encoding, not a StringIO which accepts every glyph."""
import io

import pytest
from rich.cells import cell_len

from daecore import term


class EncodedTTY(io.TextIOWrapper):
    def isatty(self):
        return True


@pytest.mark.parametrize('encoding', ['ascii', 'cp437', 'utf-8'])
def test_a_step_and_a_place_cut_to_one_row_obey_stream_encoding(monkeypatch, encoding):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('COLUMNS', '48')
    output = io.BytesIO()
    with EncodedTTY(output, encoding=encoding, errors='strict', newline='\n', write_through=True) as stream:
        term.step('warn', 'Long label ' * 8, detail='Required action stays complete', stream=stream)
        with term.Progress('Copy', 10, stream=stream) as progress:
            progress.set_place('a long folder/' * 9 + 'last file.md')
            progress.update(1)
        text = output.getvalue().decode(encoding)
        assert 'Required action stays complete' in text
        assert 'Long label' in text
        assert 'last file.md' in text and text.count('a long folder/') < 9
        assert '\x1b[' not in text


@pytest.mark.parametrize('surface', ['step', 'panel'])
@pytest.mark.parametrize('tty', [False, True])
@pytest.mark.parametrize('width', [24, 48, 120])
def test_durable_rows_keep_complete_content_at_every_width(monkeypatch, surface, tty, width):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('COLUMNS', str(width))
    output = io.BytesIO()
    label, value = 'LABEL' + 'L' * 80 + 'END', 'VALUE' + 'V' * 80 + 'END'
    title = 'TITLE' + 'T' * 80 + 'END'
    stream_type = EncodedTTY if tty else io.TextIOWrapper
    with stream_type(output, encoding='ascii', errors='strict', write_through=True) as stream:
        if surface == 'step':
            term.step('warn', label, detail=value, stream=stream)
        else:
            term.panel(title, [(label, value)], stream=stream)
        text = output.getvalue().decode('ascii')
        compact = ''.join(text.split())
        assert label in compact
        assert value in compact
        if surface == 'panel':
            assert title in compact
        if tty:
            assert all(len(line) <= width for line in text.splitlines())
        else:
            assert (f'{label} -- {value}' if surface == 'step' else f'{label}  {value}') in text
            assert text.count('\n') == (1 if surface == 'step' else 3)


def test_utf8_pipe_keeps_glyphs_without_color_or_wrapping(monkeypatch):
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '24')
    output = io.BytesIO()
    with io.TextIOWrapper(output, encoding='utf-8', write_through=True) as stream:
        term.step('warn', 'Complete label ' * 6, detail='Complete detail ' * 6, stream=stream)
        text = output.getvalue().decode('utf-8')
        assert text.startswith('  ▲ ')
        assert text.count('Complete label') == 6
        assert text.count('Complete detail') == 6
        assert text.count('\n') == 1
        assert '\x1b[' not in text


@pytest.mark.parametrize('encoding', ['ascii', 'cp437'])
def test_legacy_indicators_do_not_leave_a_hidden_cursor(monkeypatch, encoding):
    monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.setenv('COLUMNS', '24')
    output = io.BytesIO()
    label = 'Long temporary operation label'
    with EncodedTTY(output, encoding=encoding, errors='strict', newline='\n', write_through=True) as stream:
        with term.task(label, stream=stream):
            pass
        text = output.getvalue().decode(encoding)
        # The label wraps at 24 columns, keeping every word.
        assert ''.join(label.split()) in ''.join(text.split())
        assert '\x1b[?25l' not in text
        assert '\r' not in text


@pytest.mark.parametrize('surface', ['step', 'panel'])
@pytest.mark.parametrize('label', ['東京資料更新中' * 6, 'e\u0301' * 48])
def test_unicode_fields_wrap_by_cells_without_losing_combining_marks(monkeypatch, surface, label):
    monkeypatch.setenv('NO_COLOR', '1')
    monkeypatch.setenv('COLUMNS', '24')
    output = io.BytesIO()
    with EncodedTTY(output, encoding='utf-8', newline='\n', write_through=True) as stream:
        if surface == 'step':
            term.step('warn', label, detail=label, stream=stream)
        else:
            term.panel(label, [(label, label)], stream=stream)
        text = output.getvalue().decode('utf-8')
        assert all(cell_len(line) <= 24 for line in text.splitlines())
        assert ''.join(text.split()).count(label) == (2 if surface == 'step' else 3)
        assert not any(line.lstrip().startswith('\u0301') for line in text.splitlines())
