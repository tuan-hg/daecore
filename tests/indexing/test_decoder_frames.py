from __future__ import annotations

import io
import json
import subprocess
from contextlib import contextmanager

import pytest

from daecore.document_extraction import frames, session
from daecore.document_formats import READER_PACKAGES
from daecore.file_hash import sha256_file
from daecore.input_budget import DocumentLimitExceeded
from tests._helpers import decoder_program
from tests._helpers import extracted_documents as fixtures

pytestmark = pytest.mark.usefixtures('held_decoder')


def test_request_contains_only_format_number_length_and_captured_bytes(tmp_path, monkeypatch):
    path = fixtures.html(tmp_path / 'private-file-name.html')
    digest, raw = sha256_file(path), path.read_bytes()
    opened = []
    checked = session.open_checked_regular

    @contextmanager
    def remove_after_read(target):
        opened.append(target)
        with checked(target) as fd:
            yield fd
        target.unlink()

    sent = []
    send = frames.send

    def record(stream, tag, number, body):
        wire = io.BytesIO()
        send(wire, tag, number, body)
        sent.append(wire.getvalue())
        send(stream, tag, number, body)

    monkeypatch.setattr(session, 'open_checked_regular', remove_after_read)
    monkeypatch.setattr(frames, 'send', record)
    with session.ExtractionSession() as decoder:
        result = decoder.extract(path, suffix='.html', sha256=digest)
    assert opened == [path] and not path.exists()
    assert sent == [frames.HEADER.pack(b'.html', 1, len(raw)) + raw]
    assert result.disposition == 'parsed' and fixtures.TEXT in result.document['text']


def test_regular_file_and_per_format_limits_are_checked_before_launch(tmp_path, monkeypatch):
    from daecore import input_budget
    from daecore.file_read import ReadFailed

    monkeypatch.setattr(input_budget, 'HTML_INPUT_BYTES', 2)
    html = fixtures.html(tmp_path / 'guide.html')
    with session.ExtractionSession() as decoder:
        with pytest.raises(ReadFailed, match='input_unreadable'):
            decoder.extract(tmp_path, suffix='.html', sha256='0' * 64)
        with pytest.raises(DocumentLimitExceeded, match='input byte limit exceeded') as raised:
            decoder.extract(html, suffix='.HTM', sha256=sha256_file(html))
        assert raised.value.cause == 'file_limit' and decoder._resources.worker is None
        pdf = fixtures.pdf(tmp_path / 'good.pdf')
        assert decoder.extract(pdf, suffix='.pdf', sha256=sha256_file(pdf)).disposition == 'parsed'


def test_oversized_declaration_is_refused_without_a_body_read():
    class HeaderOnly(io.BytesIO):
        def read(self, size):
            assert size == frames.HEADER.size and self.tell() == 0
            return super().read(size)

    source = HeaderOnly(frames.HEADER.pack(frames.RESULT, 1, frames.limits.RESULT_BYTES + 1))
    with pytest.raises(frames.InvalidFrame, match='byte limit'):
        frames.receive(source, frames.RESULT, 1)


@pytest.mark.parametrize('tag,number,size', [(b'.html', 1, 0xffffffff), (b'.pdf', 2, 0), (b'unknown', 1, 0)])
def test_real_decoder_stops_at_a_refused_request_header(tag, number, size):
    with subprocess.Popen(decoder_program.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as child:
        try:
            frames.receive(child.stdout, frames.READY, 0)
            child.stdin.write(frames.HEADER.pack(tag, number, size))
            child.stdin.flush()
            # Stdin stays open. A reader waiting for the body instead of refusing its header would hang.
            assert child.wait(timeout=5) != 0
            assert child.stdout.read() == b''
        finally:
            if child.poll() is None:
                child.kill()


def test_real_decoder_imports_only_reader_modules_after_reading_each_format(tmp_path):
    # Run the production entry and record its module inventory on exit, outside the protocol.
    command = decoder_program.command()
    entry = command.index('-u') + 1
    script = """
import atexit, json, os, runpy, sys
writes = []
def opened(event, args):
    if event == 'open' and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
        writes.append(str(args[0]))
sys.addaudithook(opened)
def report():
    modules = sorted(m for m in sys.modules if m.split('.')[0] == 'daecore')
    installed = {m.split('.')[0] for m, module in sys.modules.items()
                 if 'site-packages' in (getattr(module, '__file__', None) or '')}
    print(json.dumps([modules, writes, sorted(installed - {'daecore'})]), file=sys.stderr)
atexit.register(report)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    requests = io.BytesIO()
    for number, name in enumerate(('pdf', 'html', 'docx', 'pptx'), 1):
        path = getattr(fixtures, name)(tmp_path / ('guide.' + name))
        frames.send(requests, ('.' + name).encode(), number, path.read_bytes())
    result = subprocess.run([*command[:entry], '-c', script, *command[entry:]], input=requests.getvalue(),
                            capture_output=True, timeout=30, check=True)
    replies = io.BytesIO(result.stdout)
    frames.receive(replies, frames.READY, 0)
    for number in range(1, 5):
        assert json.loads(frames.receive(replies, frames.RESULT, number))['disposition'] == 'parsed'
    assert replies.read() == b''
    actual, writes, installed = json.loads(result.stderr.splitlines()[-1])
    assert writes == []
    # The reader's private copy on Windows holds these packages and no other.
    assert installed == ['lxml', 'pypdfium2', 'pypdfium2_cfg', 'pypdfium2_raw']
    assert set(installed) == {root for packages in READER_PACKAGES.values() for roots in packages.values() for root in roots}
    assert actual == sorted({
        'daecore', 'daecore.document_extraction', 'daecore.document_extraction.frames',
        'daecore.document_extraction.limits', 'daecore.document_extraction.readers',
        *(f'daecore.document_extraction.readers.{name}' for name in (
            'office_container', 'office_package', 'office_xml', 'page_elements', 'page_encoding', 'page_tables',
            'page_walk', 'pdf', 'pdf_links', 'powerpoint', 'slide_text', 'symbol_fonts', 'tree_limits', 'web_page',
            'word', 'word_styles', 'word_tables', 'word_text', 'word_xml')),
        'daecore.document_extraction.worker', 'daecore.document_formats',
        'daecore.documents', 'daecore.documents.link_targets', 'daecore.documents.native',
        'daecore.documents.native.builder', 'daecore.documents.native.form', 'daecore.documents.native.pieces',
        'daecore.documents.native.table_grid', 'daecore.input_budget', 'daecore.text_decoding',
    })
