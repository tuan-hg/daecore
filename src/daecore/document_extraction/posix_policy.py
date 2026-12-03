"""Trusted child bootstrap for the POSIX decoder, before it accepts input."""
from __future__ import annotations

import codecs
import errno
import json
import math
import os
import sys
import warnings
from encodings.aliases import aliases
from pathlib import Path
from zipfile import ZipFile

from daecore.document_extraction import limits


class PolicyUnavailable(SystemExit):
    """This system could not apply the decoder's policy."""


def _seal(function, *args):
    try:
        function(*args)
    except OSError as error:
        if error.errno in {errno.ENOMEM, errno.EAGAIN, errno.EINTR}:
            raise
        raise PolicyUnavailable(os.EX_UNAVAILABLE) from error


def _load_reader_modules():
    """Resolve lazy reader imports while the trusted interpreter can still read its installation."""
    import pkgutil
    from importlib import import_module

    # lxml's reader surface is etree and its element-path helper. Walking all of lxml would also
    # execute unrelated programs, including usedoctest, which rewrites its caller's test runner.
    for name in ('lxml.etree', 'lxml._elementpath', 'xml.dom.expatbuilder', 'xml.parsers.expat'):
        import_module(name)
    for name in ('pypdf', 'docx', 'pptx'):
        package = import_module(name)
        for module in pkgutil.walk_packages(package.__path__, name + '.'):
            try:
                import_module(module.name)
            except ModuleNotFoundError as error:
                if error.name and error.name.partition('.')[0] == name:
                    raise
                # For example pypdf's second crypto backend in a single-backend installation.
    for optional in ('brotli', 'fontTools.cffLib'):
        try:
            import_module(optional)
        except ModuleNotFoundError as error:
            if error.name not in (optional, optional.partition('.')[0]):
                raise
    # Python loads a codec's module by name on first use. pypdf decodes many real fonts through the generic
    # charmap codec, which no alias names, so load every codec module before the import system closes.
    import encodings

    for module in pkgutil.iter_modules(encodings.__path__):
        try:
            import_module('encodings.' + module.name)
        except ImportError:
            pass  # A codec of another system, such as Windows' mbcs on Linux.


def _seal_python_imports():
    """The child serves from sys.modules. An absent optional import has its normal Python outcome."""
    import linecache
    import threading
    import traceback  # noqa: F401 - available to readers after the import system is closed

    warnings.simplefilter('ignore')
    # Exception rendering can stat even already cached source. The diagnostic stream is discarded.
    linecache.clearcache()
    linecache.getlines = lambda *args, **kwargs: []
    # 3.14 also retains source for synthetic code objects. Caret rendering reparses it and opens "<unknown>".
    linecache._getline_from_code = lambda *args: ''
    linecache.checkcache = lambda *args, **kwargs: None
    linecache.lazycache = lambda *args, **kwargs: False
    sys.excepthook = lambda *args: None
    sys.unraisablehook = threading.excepthook = lambda args: None
    sys.meta_path.clear()


def _close_extra_descriptors():
    import resource

    maximum = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    if maximum == resource.RLIM_INFINITY:
        maximum = os.sysconf('SC_OPEN_MAX')
    if maximum < 3:
        raise OSError('cannot determine the decoder descriptor limit')
    os.closerange(3, maximum)


def prepare(parent_pid, program):
    import signal

    from daecore_core import _native

    if sys.platform == 'linux':
        _seal(_native.prepare_linux_decoder, parent_pid)
    limits.limit_posix_memory()
    # CPU time accumulates across requests. The parent still enforces each request's wall deadline.
    seconds = math.ceil(limits.STARTUP_SECONDS + limits.DOCUMENTS_PER_WORKER * limits.WORKER_SECONDS)
    signal.signal(signal.SIGXCPU, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGXCPU})
    _native.limit_decoder_cpu(seconds)
    if sys.platform == 'darwin':
        # -I -S leaves only interpreter paths and the explicitly selected package roots on sys.path.
        roots = {Path(path).resolve() for path in sys.path}
        _close_extra_descriptors()
        _seal(_native.seal_macos_decoder, sorted(roots | {program, Path(sys.executable).resolve()}))
    elif sys.platform != 'linux':
        raise OSError('no decoder policy for this system')
    return warm_and_seal


def warm_and_seal():
    from daecore.document_extraction.worker import extract

    if sys.platform == 'linux':
        from docx.parts.styles import StylesPart

        _load_reader_modules()
        # python-docx rereads this immutable package asset for every document without a styles part.
        # Keep the bytes, so each document still receives its own newly parsed style tree.
        default_styles = StylesPart._default_styles_xml()
        StylesPart._default_styles_xml = staticmethod(lambda: default_styles)
        for encoding in sorted(set(aliases.values())):
            try:
                codecs.lookup(encoding)
            except LookupError:
                pass  # Includes platform-specific codecs absent from this interpreter.
    with ZipFile(Path(__file__).with_name('warmup.zip')) as samples:
        for suffix in ('.pdf', '.html', '.docx', '.pptx'):
            reply = json.loads(extract(samples.read('sample' + suffix), suffix))
            if reply['disposition'] != 'parsed':
                raise RuntimeError(f'{suffix} decoder failed to warm: {reply["reason"]}')
    if sys.platform == 'linux':
        from daecore_core import _native

        _seal_python_imports()
        # The archive has closed. Drop any persistent descriptors acquired by trusted library imports.
        _close_extra_descriptors()
        try:
            _seal(_native.seal_linux_decoder)
        except (AttributeError, OSError) as error:
            raise SystemExit(os.EX_UNAVAILABLE) from error
