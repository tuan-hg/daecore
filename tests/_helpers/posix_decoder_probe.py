"""Trusted test entry. Install a small probe inside the ordinary HTML reader; keep the real transport."""
import json
import os
import runpy
import socket
import sys
import threading
import traceback
import warnings
from pathlib import Path


def run(entry, mode, secret):
    # The launcher starts a decoder in its program's folder, which the seal covers, and macOS reads the working
    # folder after the seal. This shim lives in a test folder, so it moves to the real program's folder first.
    os.chdir(Path(entry).parent)
    fired = threading.Event()
    answered = threading.Event()
    if mode == 'inherit':
        fd, device, inode = map(int, secret.split(','))
        try:
            stat = os.fstat(fd)
            inherited = (stat.st_dev, stat.st_ino) == (device, inode)
        except OSError:
            inherited = False
        inheritance = [inherited, 'DECODER_ENV_CANARY' in os.environ]

    def sibling():
        fired.wait()
        Path(secret).read_bytes()
        answered.set()

    if mode == 'thread':
        threading.Thread(target=sibling, daemon=True).start()

    first_import = True

    def audit(event, args):
        nonlocal first_import
        if mode == 'import' and first_import and event == 'import' and args[0] in {'docx', 'pptx', 'lxml', 'pypdfium2'}:
            first_import = False
            from daecore.document_extraction import frames

            frames.send(sys.__stdout__.buffer, b'import', 0)
            Path(secret).read_bytes()
            frames.send(sys.__stdout__.buffer, b'read', 0)

    sys.addaudithook(audit)

    def probe(original, data):
        if not data.startswith(b'probe:'):
            return original(data)
        plan = json.loads(data.removeprefix(b'probe:'))
        try:
            if mode == 'read':
                Path(secret).read_bytes()
            elif mode == 'write':
                Path(secret).write_bytes(b'written')
            elif mode == 'network':
                with socket.create_connection(('127.0.0.1', plan), timeout=2) as client:
                    client.sendall(b'x')
            elif mode == 'fork':
                pid = os.fork()
                if pid == 0:
                    os._exit(0)
                assert os.waitpid(pid, 0)[1] == 0
            elif mode == 'thread':
                fired.set()
                answered.wait()
            elif mode == 'inherit':
                return original(f'<p>{json.dumps(inheritance)}</p>'.encode())
            elif mode == 'memory':
                from daecore.document_extraction.limits import WORKER_BYTES

                bytearray(WORKER_BYTES * 2)
            elif mode == 'diagnostics':
                import linecache

                from pypdfium2 import PdfDocument, raw

                assert PdfDocument and raw.FPDFText_LoadPage
                try:
                    __import__('absent_decoder_optional_module')
                except ModuleNotFoundError:
                    assert traceback.format_exc()
                else:
                    raise AssertionError('unexpected optional reader dependency')
                warnings.warn('decoder diagnostics', stacklevel=1)
                assert linecache.getline(__file__, 1) == ''
            elif mode == 'uncaught':
                raise RuntimeError('ordinary reader crash')
            elif mode in {'spin', 'cpu'}:
                from daecore.document_extraction import frames

                frames.send(sys.__stdout__.buffer, b'entered', 1)
                while True:
                    pass
        except OSError:
            # Some libraries deliberately suppress access errors. The parent still needs a refusal.
            return original(b'<p>Ignored an OS error.</p>')
        return original(b'<p>Operation succeeded.</p>')

    def install(frame, event, _arg):
        module = frame.f_globals.get('__name__')
        if event != 'call':
            return
        if module == 'daecore.document_extraction.posix_policy' and frame.f_code.co_name == 'prepare':
            if mode == 'cpu':
                from daecore.document_extraction import limits

                # A short real kernel budget for the orphaned-parser drill.
                limits.STARTUP_SECONDS = 3
                limits.WORKER_SECONDS = .125
        if module == 'daecore.document_extraction.worker' and frame.f_code.co_name == 'main':
            sys.setprofile(None)
            if mode == 'fonts':
                # Observe the actual native calls. A host with cached fonts may read a page
                # successfully even if the decoder forgot to disable font lookup before warming.
                from pypdfium2 import raw

                disabled = False
                set_fonts = raw.FPDF_SetSystemFontInfo
                load_document = raw.FPDF_LoadMemDocument64

                def set_font_info(info):
                    nonlocal disabled
                    result = set_fonts(info)
                    disabled = info is None
                    return result

                def load_pdf(*args):
                    assert disabled, 'document opened with system fonts enabled'
                    return load_document(*args)

                raw.FPDF_SetSystemFontInfo = set_font_info
                raw.FPDF_LoadMemDocument64 = load_pdf
                return
            from daecore.document_extraction.readers import web_page

            original = web_page.read
            web_page.read = lambda data: probe(original, data)

    sys.setprofile(install)
    if sys.argv[1:2] == ['--probe-control']:
        def serve(**kwargs):
            from daecore.document_extraction.worker import main

            main(**kwargs)
        runpy.run_path(entry)['main'](serve)
    else:
        runpy.run_path(entry, run_name='__main__')
