"""Select the same verified Ettin operations for placement and resident sessions."""
from __future__ import annotations

import hashlib
import os
import stat
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

from daecore.private_files import control_directory
from daecore.runtime_contracts import ONNX_RUNTIME_VERSION


class _PackageUnavailable(ValueError):
    """Only the optional graph and native library can take the fallback."""


@dataclass(frozen=True)
class Library:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ScorerBuild:
    """Inputs and outputs qualified together. Only the packaged build may be loaded."""

    package: Path
    qualified_runtime: str
    model: str
    weights: str
    graph: str
    library: Library | None
    weight_size: int = 299270144

    @contextmanager
    def verified_files(self, model: Path):
        """Hold all four files through native session construction."""
        if self.library is None:
            raise ValueError('No CUDA library for this platform')
        library = self.package / self.library.name
        with (control_directory(model.parent, trusted=os.name == 'posix') as model_dir,
              _reader(model, model_dir) as source, _reader(model.with_name('model.onnx.data'), model_dir) as weights,
              ExitStack() as held):
            if hashlib.file_digest(source, 'sha256').hexdigest() != self.model:
                raise ValueError('CUDA scorer model changed during selection')
            before = os.fstat(weights.fileno())
            if before.st_size != self.weight_size or hashlib.file_digest(weights, 'sha256').hexdigest() != self.weights:
                raise ValueError('CUDA scorer weights failed verification')
            # uv may hard-link these two files to its cache. Verify their
            # bytes under the Windows write/delete lock or use sealed bytes
            # on Linux. The model and external weights must remain private.
            try:
                directory = held.enter_context(control_directory(self.package, trusted=True))
                graph = held.enter_context(_reader(self.package / 'ettin.onnx', directory, packaged=True))
                binary = held.enter_context(_reader(library, directory, packaged=True))
                data = _bytes(graph, 82168, self.graph)
                code = _bytes(binary, self.library.size, self.library.sha256)
            except (OSError, ValueError) as exc:
                raise _PackageUnavailable('CUDA scorer package failed verification') from exc
            if os.name == 'nt':
                yield data, library, model.parent
            else:
                # Resolve the original weights relative to the held directory.
                # Refuse the session if the external data changed during load.
                folder = Path('/proc/self/fd') / str(model_dir)
                with _sealed_library(code) as image:
                    yield data, image, folder
                after = os.stat('model.onnx.data', dir_fd=model_dir, follow_symlinks=False)
                if not os.path.samestat(before, after) or before.st_ctime_ns != after.st_ctime_ns:
                    raise ValueError('CUDA scorer weights changed during session construction')


SCORER = 'ettin-cuda-v1'
LIBRARIES = {
    'win32': Library('scorer.dll', 424960, '8b4dff396b410fa8e040ff31ae916c179cfd22ef7e85f424465d93f51d70c135'),
    'linux': Library('scorer.so', 445344, 'b698f48db408916ad69e21d03aef69971f390833064135b391a4543581d3d764'),
}
BUILD = ScorerBuild(
    package=Path(__file__).absolute().parent / '_scoring',
    qualified_runtime='1.24.4',
    model='7df4a3b3cd89d216c016abd7d169f0fd215e9f79c06a2ffed57bac1abf556073',
    weights='78ddab681c2f506d62bbcd475fec5c10c62d867ed60d97a0170828efaff5bdde',
    graph='3a54bfa86af37afbbd455d719eb99f10a310d5db7072045891dcfceccdd7851d',
    library=LIBRARIES.get(sys.platform),
)
_PROVIDERS = ('CUDAExecutionProvider', 'CPUExecutionProvider')


@contextmanager
def _sealed_library(code: bytes):
    """Linux names can be replaced while open. Register only an immutable copy."""
    import fcntl

    # The managed Python can omit the constants from linux/fcntl.h.
    # On Linux x64, 1033 adds seals and 0x0f locks writes, size and seals.
    with ExitStack() as held:
        try:
            fd = os.memfd_create('daecore-cuda', os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            image = held.enter_context(os.fdopen(fd, 'wb'))
            image.write(code)
            image.flush()
            fcntl.fcntl(fd, 1033, 0x0f)
        except (AttributeError, OSError):
            # Host policy may disable anonymous executable files. Never
            # substitute a mutable library path in that case.
            yield None
        else:
            yield Path('/proc/self/fd') / str(fd)


@contextmanager
def _reader(path: Path, directory=None, *, packaged=False):
    """Keep Windows from replacing a checked file before the native open."""
    if os.name == 'posix':
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(path.name if directory is not None else path, flags, dir_fd=directory)
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or (not packaged and info.st_nlink != 1)
                    or info.st_uid not in {0, os.getuid()} or info.st_mode & 0o022):
                raise ValueError('The CUDA scorer requires a trusted regular file')
            yield stream
        return

    import msvcrt

    import pywintypes
    import win32con
    import win32file

    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or (not packaged and info.st_nlink != 1)
            or info.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise ValueError('The CUDA scorer requires a single regular file')
    try:
        handle = win32file.CreateFile(
            str(path), win32con.GENERIC_READ, win32con.FILE_SHARE_READ, None, win32con.OPEN_EXISTING,
            win32file.FILE_FLAG_OPEN_REPARSE_POINT, None,
        )
    except pywintypes.error as exc:
        raise OSError(f'Could not hold CUDA scorer file: {path.name}') from exc
    try:
        fd = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | os.O_BINARY)
    except BaseException:
        handle.Close()
        raise
    handle.Detach()
    with os.fdopen(fd, 'rb') as stream:
        opened = os.fstat(fd)
        if ((not packaged and opened.st_nlink != 1) or not os.path.samestat(info, opened)
                or opened.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError('The CUDA scorer file changed while opening')
        yield stream


def _bytes(stream, size: int, digest: str) -> bytes:
    data = stream.read(size + 1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('CUDA scorer artifact failed verification')
    return data


def eligible_model(path: Path, providers: list[str], version: str) -> bool:
    """Ignore all other exports, including other roles also named model.onnx."""
    if (BUILD.library is None or tuple(providers) != _PROVIDERS or version != ONNX_RUNTIME_VERSION
            or version != BUILD.qualified_runtime or path.name != 'model.onnx' or not BUILD.package.exists()
            or path.stat().st_size != 2231565):
        return False
    with _reader(path) as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() == BUILD.model


def open_scorer(ort, path: Path, providers: list[str], arguments):
    """Leave original model failures visible and fall back with fresh options."""
    if not eligible_model(path, providers, getattr(ort, '__version__', '')):
        return None
    try:
        with BUILD.verified_files(path) as (model, library, folder):
            if library is None or not _can_load(library):
                return None
            kwargs = arguments()
            options = kwargs['sess_options']
            try:
                options.add_session_config_entry('session.model_external_initializers_file_folder_path', str(folder))
                options.register_custom_ops_library(str(library))
                return ort.InferenceSession(model, **kwargs), SCORER
            except Exception as exc:  # noqa: BLE001 - ORT exposes several native exception types
                from daecore.inference.failures import AcceleratorError, is_capacity_refusal

                if isinstance(exc, (MemoryError, AcceleratorError)) or is_capacity_refusal(exc):
                    raise
                return None
    except _PackageUnavailable:
        return None


def _can_load(library: Path) -> bool:
    """Ask the driver to load the packaged kernels on the provider's actual device."""
    import ctypes

    try:
        # On Windows resolve dependencies only from the system directory.
        module = ctypes.CDLL(str(library), winmode=0x800) if os.name == 'nt' else ctypes.CDLL(str(library))
        return module.DaecoreCudaAvailable() == 1
    except (OSError, AttributeError):
        return False
