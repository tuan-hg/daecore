"""Cold Doctor and document readers can import the shared Markdown parser together."""
import subprocess
import sys

import pytest

_CONCURRENT_READS = '''
import importlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

assert 'markdown_it' not in sys.modules
package_locked = threading.Event()
reader_waiting = threading.Event()
module_lock = importlib._bootstrap._ModuleLock
acquire = module_lock.acquire


def interleave_imports(lock):
    index_thread = threading.current_thread().name == 'cold-read_0'
    if not index_thread and lock.name in {'markdown_it', 'daecore.documents._markdown'}:
        reader_waiting.set()
    acquired = acquire(lock)
    if index_thread and lock.name == 'markdown_it' and not package_locked.is_set():
        package_locked.set()
        assert reader_waiting.wait(10), 'the document reader never reached the parser import'
    return acquired


module_lock.acquire = interleave_imports
config = SimpleNamespace(index_path=Path(sys.argv[2]) / 'index.db')


def inspect_as_doctor():
    from daecore.retrieval.assurance_provider.full_inspection import inspect_retrieval_generation_full
    return inspect_retrieval_generation_full(config, b'm' * 32)


with ThreadPoolExecutor(max_workers=2, thread_name_prefix='cold-read') as pool:
    inspected = pool.submit(inspect_as_doctor)
    assert package_locked.wait(10), 'Doctor never reached the parser import'
    reader = pool.submit(importlib.import_module, sys.argv[1])
    assert not inspected.result(timeout=10).present
    assert reader.result(timeout=10).__name__ == sys.argv[1]
'''


@pytest.mark.parametrize('module', ['daecore.documents.outline', 'daecore.documents.markdown_reader'])
def test_doctor_and_document_readers_import_markdown_concurrently(tmp_path, module):
    # A subprocess starts with the real parser cold. The hook schedules the
    # actual import locks without replacing any import or generating an error.
    result = subprocess.run(
        [sys.executable, '-', module, str(tmp_path)], input=_CONCURRENT_READS,
        capture_output=True, text=True, timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
