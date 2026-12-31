"""Integrity, file layout and measured cost of the private decoder copy, without an OS profile."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from daecore.document_formats import READER_PACKAGES
from daecore.reader_sandbox import private_copy
from daecore.reader_sandbox.private_copy import PrivateCopy


def identity(path):
    info = path.stat()
    return [info.st_dev, info.st_ino]


def installed(tmp_path):
    runtime = tmp_path / 'runtime' / 'daecore-fixture'
    site = runtime / 'Lib' / 'site-packages'
    for name in ('lxml', 'pypdfium2', 'pypdfium2_cfg', 'pypdfium2_raw', 'unrelated'):
        (site / name).mkdir(parents=True)
        (site / name / '__init__.py').write_bytes(name.encode())
    entry = site / PrivateCopy.ENTRY
    entry.parent.mkdir(parents=True)
    entry.write_bytes(b'# first\n')
    return PrivateCopy(runtime), site


def publish(tree):
    with tree.replacement(identity(tree.runtime), None) as staged:
        staged.rename(tree.root)
    return identity(tree.root)


def test_private_copy_is_content_checked_exact_and_idempotent(tmp_path):
    tree, site = installed(tmp_path)
    (site / 'cryptography').mkdir()
    (site / '_cffi_backend.cp314-win_amd64.pyd').write_bytes(b'unrelated runtime extension')
    cache = site / 'lxml' / '__pycache__'
    cache.mkdir()
    (cache / 'unused.pyc').write_bytes(b'cache')
    bound = publish(tree)
    assert tree.entry.read_bytes() == (site / PrivateCopy.ENTRY).read_bytes()
    assert not tree.entry.samefile(site / PrivateCopy.ENTRY)
    assert not (tree.root / 'unrelated').exists() and not (tree.root / 'lxml' / '__pycache__').exists()
    assert not (tree.root / 'cryptography').exists() and not (tree.root / '_cffi_backend.cp314-win_amd64.pyd').exists()
    with tree.replacement(identity(tree.runtime), bound) as stage:
        assert stage is None
    stamp = tree.entry.stat()
    tree.entry.write_bytes(b'# other\n')
    os.utime(tree.entry, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    (tree.root / 'surprise.dll').write_bytes(b'stale')
    with tree.replacement(identity(tree.runtime), bound) as stage:
        assert (stage / PrivateCopy.ENTRY).read_bytes() == b'# first\n'
        assert not (stage / 'surprise.dll').exists()
        assert tree.entry.read_bytes() == b'# other\n'  # The old name survives until the replacement is complete.


def test_a_wheel_with_two_import_roots_copies_its_native_payload(tmp_path, monkeypatch):
    tree, site = installed(tmp_path)
    monkeypatch.setitem(READER_PACKAGES, 'pdf', {'fixture-wheel': ('binding', 'binding_raw')})
    (site / 'binding').mkdir()
    with pytest.raises(OSError, match='missing'):
        publish(tree)
    (site / 'binding_raw').mkdir()
    (site / 'binding_raw' / 'engine.dll').write_bytes(b'library bytes')
    publish(tree)
    assert (tree.root / 'binding_raw' / 'engine.dll').read_bytes() == b'library bytes'
    assert (tree.root / 'binding').is_dir() and not (tree.root / 'pypdfium2').exists()


def test_start_checks_metadata_without_opening_package_contents(tmp_path, monkeypatch):
    tree, _ = installed(tmp_path)
    bound = publish(tree)
    manifest = tree.manifest()
    with monkeypatch.context() as guard:
        guard.setattr(private_copy, 'open_checked_regular', lambda *_: pytest.fail('startup read file contents'))
        with tree.replacement(identity(tree.runtime), bound, manifest=manifest) as stage:
            assert stage is None
    # A different file object with the same size and write times still invalidates the manifest.
    stamp, folder = tree.entry.stat(), tree.entry.parent.stat()
    tree.entry.rename(tree.runtime / 'original')
    tree.entry.write_bytes(b'# other\n')
    os.utime(tree.entry, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    os.utime(tree.entry.parent, ns=(folder.st_atime_ns, folder.st_mtime_ns))
    with tree.replacement(identity(tree.runtime), bound, manifest=manifest) as stage:
        assert (stage / tree.ENTRY).read_bytes() == b'# first\n'


def test_corrupt_staged_file_cannot_be_published(tmp_path, monkeypatch):
    tree, _ = installed(tmp_path)
    original_open = Path.open

    @contextmanager
    def corrupt(path, *args, **kwargs):
        with original_open(path, *args, **kwargs) as stream:
            yield stream
            if args == ('xb',) and path.name == 'entry.py':
                stream.seek(0)
                stream.write(b'!')

    # Intercept just this destination file, after the copy and before its independent readback.
    def open_file(path, *args, **kwargs):
        if args == ('xb',) and path.name == 'entry.py':
            return corrupt(path, *args, **kwargs)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', open_file)
    with pytest.raises(OSError, match='differs'):
        publish(tree)
    assert not tree.root.exists()


def test_hardlink_in_private_tree_refuses_before_replacement(tmp_path):
    tree, site = installed(tmp_path)
    bound = publish(tree)
    outside = site / 'unrelated' / '__init__.py'
    os.link(outside, tree.root / 'extra')
    with pytest.raises(OSError, match='linked'):
        with tree.replacement(identity(tree.runtime), bound):
            pytest.fail('a hardlinked private tree reached publication')
    assert outside.read_bytes() == b'unrelated'


@pytest.fixture
def watch_opens(monkeypatch):
    """Call back with each opened file, and whether the checked read on the calling thread opened it."""
    real = private_copy.open_checked_regular

    def install(callback):
        def opened(path):
            callback(path, threading.current_thread() is threading.main_thread())
            return real(path)
        monkeypatch.setattr(private_copy, 'open_checked_regular', opened)
    return install


def test_every_new_file_is_opened_with_others_before_its_checked_read(tmp_path, watch_opens):
    tree, site = installed(tmp_path)
    for number in range(5):
        (site / 'lxml' / f'part{number}.py').write_bytes(b'part')
    seen = {True: [], False: []}
    late = []
    first, together = threading.Semaphore(8), threading.Barrier(8)

    def opened(path, checked):
        if checked and path not in seen[False]:
            late.append(path)
        seen[checked].append(path)
        # One at a time, the first opener would wait here for others that never come.
        if not checked and first.acquire(blocking=False):
            together.wait(30)

    watch_opens(opened)
    publish(tree)
    assert not late
    assert sorted(seen[False]) == sorted(seen[True])
    # Each of the 10 files is opened where it is installed and again in the copy.
    assert len(seen[True]) == len(set(seen[True])) == 2 * 10


def test_a_file_that_cannot_be_opened_early_is_still_copied(tmp_path, watch_opens):
    tree, site = installed(tmp_path)

    def refused(_path, checked):
        if not checked:
            raise PermissionError(13, 'held by another program')

    watch_opens(refused)
    publish(tree)
    assert tree.entry.read_bytes() == (site / PrivateCopy.ENTRY).read_bytes()


@pytest.mark.parametrize('copied', [False, True], ids=['installed-file', 'private-copy'])
def test_a_file_changed_after_its_early_open_is_judged_by_its_new_bytes(tmp_path, watch_opens, copied):
    tree, site = installed(tmp_path)
    target = Path('lxml/__init__.py')
    opened_early = []

    def change(path, checked):
        if checked and opened_early:
            opened_early.pop().write_bytes(b'changed later')
        elif not checked and path.parts[-2:] == target.parts and (path != site / target) == copied:
            opened_early.append(path)

    watch_opens(change)
    if copied:
        with pytest.raises(OSError, match='differs'):
            publish(tree)
        assert not tree.root.exists()
    else:
        publish(tree)
        assert (tree.root / target).read_bytes() == b'changed later'


@pytest.mark.parametrize(('damage', 'refusal'), [
    pytest.param('junction', 'linked decoder path',
                 marks=pytest.mark.skipif(sys.platform != 'win32', reason='Windows junction')),
    ('package is a file', 'unexpected reader package layout'),
    ('entry missing', 'decoder entry or required reader package is missing'),
])
def test_an_unsafe_installed_reader_is_never_copied(tmp_path, damage, refusal):
    tree, site = installed(tmp_path)
    package = site / 'lxml'
    if damage == 'entry missing':
        (site / PrivateCopy.ENTRY).unlink()
    else:
        shutil.rmtree(package)
    if damage == 'junction':
        import _winapi

        _winapi.CreateJunction(str(site / 'unrelated'), str(package))
    elif damage == 'package is a file':
        package.write_bytes(b'')
    with pytest.raises(OSError, match=refusal):
        publish(tree)


def test_a_private_copy_replaced_by_another_folder_is_refused(tmp_path):
    tree, site = installed(tmp_path)
    publish(tree)
    with pytest.raises(OSError, match='not the copy that Daecore made'), tree.replacement(identity(tree.runtime), identity(site)):
        pytest.fail('an unknown folder reached publication')


@pytest.fixture(scope='module')
def reader_cache(tmp_path_factory):
    from tests._helpers import extracted_documents
    from tests.indexing.test_windows_decoder_launcher import copy_runtime

    samples = tmp_path_factory.mktemp('tree-docs')
    data = {'.' + fmt: getattr(extracted_documents, fmt)(samples / ('input.' + fmt)).read_bytes()
            for fmt in ('pdf', 'html', 'docx', 'pptx')}
    # Copies of the base, installed reader wheels and this checkout. No hardlink points into the dev environment.
    base, entry, site = copy_runtime(tmp_path_factory.mktemp('tree-cache'), data)
    return base, entry.parents[1], site, data


@pytest.mark.skipif(sys.platform != 'win32', reason='size and time of Windows reader packages')
@pytest.mark.parametrize('cache_links', [False, True], ids=['copied-site', 'uv-linked-site'])
def test_real_reader_tree_copy_size_and_time(tmp_path, reader_cache, cache_links, record_property):
    import io
    import json

    from daecore.document_extraction import frames, limits

    base, program, cache, documents = reader_cache
    root = tmp_path / 'runtime' / 'daecore-reader'
    site = root / 'Lib' / 'site-packages'
    copy = os.link if cache_links else shutil.copyfile
    if cache_links:
        # Surface a denied hardlink once, before attempting to link an entire wheel cache.
        os.link(program / 'document_extraction' / 'entry.py', tmp_path / 'link-control')
    shutil.copytree(cache, site, copy_function=copy)
    shutil.copytree(program, site / 'daecore', copy_function=copy, ignore=shutil.ignore_patterns('probe.py'))
    tree = PrivateCopy(root)
    assert (site / tree.ENTRY).samefile(program / 'document_extraction' / 'entry.py') == cache_links
    start = time.perf_counter()
    publish(tree)
    elapsed = time.perf_counter() - start
    sizes = []
    for path in tree.root.rglob('*'):
        if path.is_file():
            info = path.stat()
            assert info.st_nlink == 1 and not path.samefile(site / path.relative_to(tree.root))
            sizes.append(info.st_size)
    record_property('copy_seconds', elapsed)
    record_property('copy_bytes', sum(sizes))
    print(f'cache_links={cache_links} verified_copy={elapsed:.3f}s files={len(sizes)} bytes={sum(sizes)}')
    manifest = tree.manifest()
    start = time.perf_counter()
    with tree.replacement(identity(root), identity(tree.root), manifest=manifest) as staged:
        assert staged is None
    print(f'unchanged_tree_check={time.perf_counter() - start:.3f}s')

    # The OS-profile test uses the confined launcher. This control isolates private import paths and DLL data.
    requests = io.BytesIO()
    for number, (suffix, data) in enumerate(documents.items(), 1):
        frames.send(requests, suffix.encode(), number, data)
    outputs = []
    for libraries in (site, tree.root):
        entry = libraries / tree.ENTRY
        if libraries == tree.root:
            site.rename(site.with_name('withheld-site'))
        env = {key: os.environ[key] for key in ('SystemRoot', 'LOCALAPPDATA')}
        plain = Path(__file__).resolve().parents[1] / '_helpers' / 'plain_entry.py'
        result = subprocess.run([base, '-I', '-B', '-S', '-u', plain, entry, libraries], env=env,
                                cwd=entry.parent, input=requests.getvalue(), capture_output=True,
                                timeout=limits.WORKER_SECONDS, check=True)
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]
    wire = io.BytesIO(outputs[1])
    frames.receive(wire, frames.READY, 0)
    for number in range(1, len(documents) + 1):
        assert json.loads(frames.receive(wire, frames.RESULT, number))['disposition'] == 'parsed'
    assert not wire.read()
