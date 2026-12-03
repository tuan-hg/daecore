"""Exercise Linux's Python import boundary in a fresh interpreter, independently of kernel availability."""
import subprocess
import sys

from daecore.document_extraction import limits


def test_preload_serves_lazy_imports_and_diagnostics_without_opening_source():
    program = """
import sys, traceback, warnings, linecache
from daecore.document_extraction.posix_policy import _load_reader_modules, _seal_python_imports
_load_reader_modules()
_seal_python_imports()
sys.excepthook = lambda kind, error, tb: print(kind.__name__, str(error), file=sys.stderr)
opened = []
def audit(event, args):
    if event == 'open':
        opened.append(args[0])
sys.addaudithook(audit)
from pypdf.xmp import XmpInformation
from pypdf._codecs.core_font_metrics import CORE_FONT_METRICS
assert XmpInformation and CORE_FONT_METRICS
# No alias names the generic charmap codec, and pypdf decodes many real fonts through it.
assert b'text'.decode('charmap') == 'text'
try:
    import absent_optional_reader_dependency
except ModuleNotFoundError:
    assert 'absent_optional_reader_dependency' in traceback.format_exc()
else:
    raise AssertionError('unexpected optional dependency')
warnings.warn('reader warning')
assert not linecache.getline(traceback.__file__, 1)
assert not opened, opened
print('sealed reader diagnostics completed')
"""
    result = subprocess.run([sys.executable, '-B', '-c', program], capture_output=True, timeout=limits.STARTUP_SECONDS)
    assert (result.returncode, result.stdout.strip(), result.stderr) == (0, b'sealed reader diagnostics completed', b'')
