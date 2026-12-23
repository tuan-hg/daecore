"""Build one precompiled storage dependency from checksum-bound upstream sources.

The driver and Rust module use the same CPython/platform wheel tag. Only source
builders need Rust, a C compiler and the build requirements; ordinary installs
consume the finished wheel. No upstream patches or compatibility drivers run
inside an installation.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
import tarfile
import time
import tomllib
import urllib.request
from contextlib import ExitStack, chdir, contextmanager
from pathlib import Path

import maturin
from maturin import get_requires_for_build_wheel as get_requires_for_build_wheel
from maturin import prepare_metadata_for_build_wheel as prepare_metadata_for_build_wheel

ROOT = Path(__file__).resolve().parent
WRAPPER = (
    'https://files.pythonhosted.org/packages/40/cf/5ea192a45c79e93a1a05fed799e502ceb1bd728479d3dfeb7bd5cc7a661c/sqlcipher3-0.7.0.tar.gz',
    '715dca2516237cd0511b0ba1e14ec2091cb32bf7f0b5988b04115b4f908d4b66',
)
CIPHER = (
    'https://codeload.github.com/sqlcipher/sqlcipher/tar.gz/9c847bda1c2a24f1fdec634399529253163766fc',
    '9ca10e518ce6e8fec5e08b0db172893b4464f67af014698248a44d5130c112b9',
)
OPENSSL = 'openssl/3.5.10#da9860195189fb3a5812dc3243ec7869'
JOM = 'jom/1.1.4'


@contextmanager
def _measure(timings, name):
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = round((time.perf_counter() - started) * 1000, 3)


def _run(command, *, cwd=None, capture=False, env=None):
    command = [_executable(command[0]), *command[1:]]
    return subprocess.run(command, cwd=cwd or ROOT, check=True, text=True, env=env,
                          stdout=subprocess.PIPE if capture else None).stdout


def _executable(name):
    """Resolve tools through explicit absolute PATH entries, never implicit cwd."""
    if Path(name).is_absolute():
        return str(name)
    for directory in os.get_exec_path():
        if Path(directory).is_absolute():
            found = shutil.which(str(Path(directory) / name))
            if found is not None:
                return found
    raise RuntimeError(f'required native build tool is unavailable: {name}')


def _download(url, handle, label):
    remaining = 128 * 1024 * 1024
    with urllib.request.urlopen(url, timeout=120) as response:
        while block := response.read(min(64 * 1024, remaining + 1)):
            remaining -= len(block)
            if remaining < 0:
                raise RuntimeError(f'{label} source archive exceeds its download budget')
            handle.write(block)


def _source(root, label, declaration):
    url, digest = declaration
    archive = root / f'{label}-{digest[:16]}.tar.gz'
    destination = root / f'{label}-{digest[:16]}'
    # Only this invocation's bytes may become executable inputs. Hash and
    # extract through the same private descriptor; old extracted trees and
    # generated C files carry no source authority.
    with archive.open('x+b') as handle:
        _download(url, handle, label)
        handle.seek(0)
        if hashlib.file_digest(handle, 'sha256').hexdigest() != digest:
            raise RuntimeError(f'{label} download checksum differs from its declared source')
        destination.mkdir()
        handle.seek(0)
        with tarfile.open(fileobj=handle) as source:
            source.extractall(destination, filter='data')
    children = list(destination.iterdir())
    if len(children) != 1 or not children[0].is_dir():
        raise RuntimeError(f'{label} source has an unexpected archive root')
    return children[0]


def _visual_studio():
    """The script that sets up the newest installed C++ compiler."""
    installer = Path(os.environ['ProgramFiles(x86)']) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    if not installer.is_file():
        raise RuntimeError('Building daecore-core requires the Visual Studio C++ Build Tools.')
    installation = _run([
        str(installer), '-latest', '-products', '*',
        '-requires', 'Microsoft.VisualStudio.Component.VC.Tools.x86.x64',
        '-property', 'installationPath',
    ], capture=True).strip()
    setup = Path(installation) / 'VC/Auxiliary/Build/vcvarsall.bat'
    if not installation or not setup.is_file():
        raise RuntimeError('Building daecore-core requires the Visual Studio C++ workload.')
    return setup


def _compiler_environment():
    if sys.platform != 'win32':
        return
    setup = _visual_studio()
    target = 'x86_arm64' if platform.machine().lower() == 'arm64' else 'x86_amd64'
    # cmd's quoting rules differ from the C argument quoting used by
    # subprocess for a list. Pass its command text through the shell once.
    environment = subprocess.run(
        f'call "{setup}" {target} >nul && set', shell=True, cwd=ROOT,
        check=True, text=True, stdout=subprocess.PIPE,
    ).stdout
    for line in environment.splitlines():
        name, separator, value = line.partition('=')
        if separator and name:
            os.environ[name.upper()] = value


def _rust_environment():
    """Activate the PEP 517 toolchain for our own Cargo calls as well."""
    try:
        cargo = _executable('cargo')
    except RuntimeError:
        cargo = None
    if cargo is None:
        if os.environ.get('MATURIN_NO_INSTALL_RUST'):
            raise RuntimeError('Rust is unavailable and MATURIN_NO_INSTALL_RUST disables its build-cache setup.')
        # Maturin's dependency hook already supplies this helper when needed.
        # Metadata and wheel builds run in different processes: activate the
        # same cached toolchain here before compiling the storage dependency.
        from puccinialin import setup_rust

        os.environ.update(setup_rust())
        cargo = _executable('cargo')
    if cargo is None:
        raise RuntimeError('Rust build-cache setup did not provide Cargo.')
    # Resolve the pinned toolchain now, so an unusable installation fails before
    # downloads or the potentially lengthy OpenSSL compilation.
    _run([cargo, '--version'], capture=True)


def _crypto(root):
    # OpenSSL is pinned by recipe revision and options, so Conan's own package
    # identity governs reuse. Keep the cache beside the staging identities
    # rather than inside one: a Rust or metadata change must not force a fresh
    # OpenSSL compilation. An operator-supplied home still wins.
    owned = str(root.parent / f'conan-{platform.machine()}')
    # Judged against the owned path rather than presence: this process may
    # have set the variable itself on an earlier build.
    supplied = os.environ.get('CONAN_HOME', owned) != owned
    os.environ.setdefault('CONAN_HOME', owned)
    conan = [sys.executable, '-c', 'import sys; from conan.cli.cli import main; sys.exit(main(sys.argv[1:]))']
    # Re-detect only the cache this backend owns, which now outlives a single
    # source identity: a stale profile would serve a package built by a
    # toolchain this machine no longer has. An operator's own cache keeps its
    # profile, because overwriting one they maintain is not ours to do.
    _run([*conan, 'profile', 'detect', '--exist-ok' if supplied else '--force'])
    output = root / 'crypto'
    # OpenSSL's default nmake build is serial. JOM runs the same recipe and
    # options with bounded concurrency; it does not change the package identity.
    # The recipe accepts any JOM version. Conan applies tool replacements from
    # the host profile, so the default host profile is extended with the pin.
    parallel = []
    if sys.platform == 'win32':
        pin = root / 'jom.profile'
        pin.write_text(f'[replace_tool_requires]\njom/*: {JOM}\n', encoding='utf-8')
        parallel = [
            '--conf=user.openssl:windows_use_jom=True',
            f'--conf=tools.build:jobs={min(4, os.cpu_count() or 1)}',
            '--profile:host=default', f'--profile:host={pin}',
        ]
    graph = json.loads(_run([
        *conan, 'install', f'--requires={OPENSSL}', '--build=missing', '--format=json',
        '--options=openssl/*:shared=False', '--options=openssl/*:no_zlib=True',
        *parallel,
        '--output-folder', str(output),
    ], capture=True))
    packages = [Path(node['package_folder']) for node in graph['graph']['nodes'].values()
                if node.get('name') == 'openssl' and node.get('package_folder')]
    if len(packages) != 1:
        raise RuntimeError('the build did not resolve exactly one OpenSSL package')
    return packages[0]


def _amalgamation(root, source):
    output = root / 'amalgamation'
    output.mkdir()
    if sys.platform == 'win32':
        # The makefile starts a program that it has just built in this new folder. Some apps, such as Claude's,
        # forbid that to every shell they open.
        env = {name: value for name, value in os.environ.items() if name != 'NODEFAULTCURRENTDIRECTORYINEXEPATH'}
        _run(['nmake', '/nologo', '/f', str(source / 'Makefile.msc'), f'TOP={source}', 'sqlite3.c'], cwd=output, env=env)
    else:
        _run(['sh', str(source / 'configure'), '--disable-tcl'], cwd=output)
        _run(['make', '-j2', 'sqlite3.c'], cwd=output)
    return output


def _relocate_wrapper(wrapper, destination):
    destination.mkdir(exist_ok=True)
    for name in ('__init__.py', 'dbapi2.py'):
        text = (wrapper / 'sqlcipher3' / name).read_bytes()
        text = text.replace(b'from sqlcipher3.', b'from daecore_core.sqlcipher.')
        text += b'\n# Imports relocated by Daecore; upstream behavior is unchanged.\n'
        (destination / name).write_bytes(text)


def _driver_sources(root, wrapper, amalgamation):
    sources = root / 'driver'
    (sources / 'src').mkdir(parents=True)
    (sources / 'vendor').mkdir(exist_ok=True)
    for path in (wrapper / 'src').iterdir():
        if path.suffix in ('.c', '.h'):
            shutil.copy2(path, sources / 'src' / path.name)
    for name in ('sqlite3.c', 'sqlite3.h'):
        shutil.copy2(amalgamation / name, sources / 'vendor' / name)
    return sources


def _driver_module(sources, crypto):
    from setuptools import Extension

    macros = [(name, '1') for name in (
        'SQLITE_ENABLE_FTS3', 'SQLITE_ENABLE_FTS3_PARENTHESIS', 'SQLITE_ENABLE_FTS4', 'SQLITE_ENABLE_FTS5',
        'SQLITE_ENABLE_DBSTAT_VTAB', 'SQLITE_ENABLE_JSON1', 'SQLITE_ENABLE_LOAD_EXTENSION',
        'SQLITE_ENABLE_RTREE', 'SQLITE_ENABLE_STAT4', 'SQLITE_ENABLE_UPDATE_DELETE_LIMIT',
        'SQLITE_SOUNDEX', 'SQLITE_USE_URI', 'SQLITE_HAS_CODEC', 'SQLITE_THREADSAFE', 'HAVE_STDINT_H',
    )]
    macros.extend([
        ('MODULE_NAME', '"daecore_core.sqlcipher.dbapi2"'), ('SQLITE_TEMP_STORE', '2'),
        # SQLCipher needs both init hooks. The mutexed one finishes its setup before any connection can open.
        ('SQLITE_EXTRA_INIT', 'sqlcipher_extra_init'), ('SQLITE_EXTRA_INIT_MUTEXED', 'sqlcipher_extra_init'),
        ('SQLITE_EXTRA_SHUTDOWN', 'sqlcipher_extra_shutdown'),
        ('SQLITE_MAX_VARIABLE_NUMBER', '250000'), ('SQLITE_DEFAULT_PAGE_SIZE', '4096'),
        ('SQLITE_DEFAULT_CACHE_SIZE', '-8000'), ('inline', '__inline'),
    ])
    libraries = (['libcrypto', 'WS2_32', 'GDI32', 'ADVAPI32', 'CRYPT32', 'USER32']
                 if sys.platform == 'win32' else ['crypto', 'm'])
    return Extension(
        'daecore_core.sqlcipher._sqlite3',
        # Relative source paths keep MSVC's object paths bounded; setuptools
        # otherwise repeats the entire absolute source path beneath build_temp.
        sources=[str(path.relative_to(sources)) for path in sorted((sources / 'src').glob('*.c'))]
                + ['vendor/sqlite3.c'],
        define_macros=macros, libraries=libraries,
        include_dirs=['src', 'vendor', str(crypto / 'include')],
        library_dirs=[str(crypto / 'lib')],
        # Python's own Linux build settings ask for debug data, which was 12 of the driver's 21 MB.
        extra_link_args=['-Wl,--strip-all'] if sys.platform == 'linux' else [],
    )


def _driver(root, wrapper, amalgamation, crypto, package):
    from setuptools import Distribution
    from setuptools.command.build_ext import build_ext

    destination = package / 'sqlcipher'
    _relocate_wrapper(wrapper, destination)
    sources = _driver_sources(root, wrapper, amalgamation)
    module = _driver_module(sources, crypto)
    distribution = Distribution({'ext_modules': [module]})
    command = build_ext(distribution)
    command.build_lib = str(package.parent)
    command.build_temp = str(root / 'objects')
    command.force = True
    command.ensure_finalized()
    with chdir(sources):
        command.run()
    native = Path(command.get_ext_fullpath(module.name))
    if not native.is_file() or native.parent.resolve() != destination.resolve():
        raise RuntimeError('the driver was not built into its declared package')
    return native


_LICENSE_NAMES = ('LICENSE', 'LICENCE', 'COPYING')
_NOTICE_NAMES = (*_LICENSE_NAMES, 'COPYRIGHT', 'NOTICE', 'AUTHORS')


def _notices(directory):
    return [path for path in directory.iterdir() if path.is_file() and path.name.upper().startswith(_NOTICE_NAMES)]


def _hold_a_license(files):
    return any(path.name.upper().startswith(_LICENSE_NAMES) for path in files)


def _repository_notices(crates):
    """The notices of each repository and license, from its first crate that supplies them."""
    shared = {}
    for item in crates:
        files = _notices(Path(item['manifest_path']).parent)
        if item.get('repository') and _hold_a_license(files):
            shared.setdefault((item['repository'], item.get('license')), files)
    return shared


def _notices_of(name, directory, item, shared):
    files = _notices(directory)
    if _hold_a_license(files):
        return files
    # Workspace subcrates often omit their repository-level license.
    # Use the same pinned repository's supplied notices when present.
    inherited = shared.get((item.get('repository'), item.get('license')))
    if inherited:
        return [*files, *(path for path in inherited if path not in files)]
    if 'Apache-2.0' in (item.get('license') or ''):
        # The crate explicitly grants this license. Include its full
        # standard text and retain the crate's attribution.
        return [*files, ROOT / 'LICENSE']
    raise RuntimeError(f'license text is missing for linked dependency {name}')


def _licenses(wrapper, cipher, crypto, package):
    destination = package / 'licenses'
    destination.mkdir(exist_ok=True)
    metadata = json.loads(_run(['cargo', 'metadata', '--locked', '--format-version', '1'],
                               cwd=package.parents[1], capture=True))
    crates = {f"{item['name']}-{item['version']}": item for item in metadata['packages'] if item.get('source')}
    sources = [('sqlcipher3', wrapper), ('sqlcipher', cipher), ('openssl', crypto / 'licenses'),
               *((name, Path(item['manifest_path']).parent) for name, item in crates.items())]
    shared = _repository_notices(crates.values())
    attribution = []
    for name, directory in sources:
        item = crates.get(name, {})
        files = _notices_of(name, directory, item, shared)
        for path in files:
            (destination / f'{name}-{path.name}').write_bytes(path.read_bytes())
        attribution.append({'package': name, 'license': item.get('license'), 'repository': item.get('repository'),
                            'authors': item.get('authors', []), 'files': [f'{name}-{path.name}' for path in files]})
    (destination / 'attribution.json').write_text(json.dumps(attribution, indent=2) + '\n', encoding='utf-8')


# Retention follows successful completion, not directory mtimes that Cargo
# and extraction modify. Unmarked legacy or interrupted builds are not proven
# idle: a compiler can outlive a killed backend, so they remain untouched.
_COMPLETED = '.build-complete'
_RETAIN_BUILDS = 3
_TOMBSTONE = '.pruning-'


@contextmanager
def _build_lock(root):
    # Outside the removable directory, and never unlinked: every contender
    # must lock the same file even while the old staging tree is removed.
    descriptor = os.open(root.parent / f'.{root.name}.lock', os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            if sys.platform == 'win32':
                import msvcrt

                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}:
                raise
            yield False
            return
        yield True
    finally:
        os.close(descriptor)


def _completed_at(root):
    if not _real_directory(root):
        return None
    try:
        marker = (root / _COMPLETED).lstat()
        if stat.S_ISREG(marker.st_mode) and marker.st_size == 0:
            return marker.st_mtime_ns
    except OSError:
        pass  # Missing, linked or unreadable evidence never authorizes pruning.
    return None


def _prune_builds(cache):
    try:
        entries = list(cache.iterdir())
    except OSError as exc:
        print(f'Could not inspect native build retention: {exc}', file=sys.stderr)
        return
    for builds in _completed_builds(entries).values():
        for stamp, _name, root in sorted(builds, reverse=True)[_RETAIN_BUILDS:]:
            _retire(cache, root, stamp)


def _completed_builds(entries):
    """The finished builds of each interpreter and machine, which each keep their own newest."""
    completed = {}
    for root in entries:
        if root.name.startswith(_TOMBSTONE) and _real_directory(root):
            _remove(root)  # proven idle when it was renamed; an earlier removal stopped partway
            continue
        match = re.fullmatch(r'(.+?)-[0-9a-f]{16}(?:-[0-9a-f]{16})?', root.name)
        stamp = _completed_at(root) if match else None
        if stamp is not None:
            completed.setdefault(match.group(1), []).append((stamp, root.name, root))
    return completed


def _retire(cache, root, stamp):
    try:
        with _build_lock(root) as acquired:
            # A build may have started or completed since the census. The
            # held lease prevents a new start until it has moved away.
            unchanged = acquired and _completed_at(root) == stamp
            if not unchanged or root.resolve().parent != cache.resolve():
                return
            # A removal that fails partway must leave a tombstone, never a
            # half-deleted tree that a later build of this identity reuses.
            tombstone = root.rename(root.with_name(f'{_TOMBSTONE}{root.name}-{os.urandom(4).hex()}'))
    except OSError as exc:
        print(f'Could not prune native build {root.name}: {exc}', file=sys.stderr)
        return
    _remove(tombstone)


def _real_directory(root):
    try:
        return stat.S_ISDIR(root.lstat().st_mode) and not root.is_junction()
    except OSError:
        return False


def _remove(tombstone):
    try:
        shutil.rmtree(tombstone)
    except OSError as exc:
        print(f'Could not remove pruned native build {tombstone.name}: {exc}', file=sys.stderr)


def _create_on_posix(root):
    for parent in (root.parent, *root.parent.parents):
        if not _is_trusted(parent.lstat()):
            raise RuntimeError(f'native build parent is not trusted: {parent}')
    root.mkdir(mode=0o700)


def _is_trusted(info):
    others_may_replace = info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX
    return stat.S_ISDIR(info.st_mode) and info.st_uid in {0, os.getuid()} and not others_may_replace


def _private_access():
    """This user, and the access list that admits only them, the system and administrators."""
    import win32api
    import win32security

    token = win32security.OpenProcessToken(win32api.GetCurrentProcess(), win32security.TOKEN_QUERY)
    try:
        user = win32security.GetTokenInformation(token, win32security.TokenUser)[0]
    finally:
        token.Close()
    acl = win32security.ACL()
    for sid in (user, win32security.ConvertStringSidToSid('S-1-5-18'),
                win32security.ConvertStringSidToSid('S-1-5-32-544')):
        acl.AddAccessAllowedAceEx(win32security.ACL_REVISION, 3, 0x1F01FF, sid)
    return user, acl


def _create_directory(root, user, acl):
    import win32file
    import win32security

    descriptor = win32security.SECURITY_DESCRIPTOR()
    descriptor.SetSecurityDescriptorOwner(user, False)
    descriptor.SetSecurityDescriptorDacl(True, acl, False)
    descriptor.SetSecurityDescriptorControl(0x1000, 0x1000)
    attributes = win32security.SECURITY_ATTRIBUTES()
    attributes.SECURITY_DESCRIPTOR = descriptor
    win32file.CreateDirectory(str(root), attributes)


def _hold(directory, held, access=1):
    """Keep a directory open until ``held`` closes, so that nobody can put another in its place."""
    import win32file

    handle = win32file.CreateFile(str(directory), access, 3, None, 3, 0x02200000, None)
    held.callback(handle.Close)
    if win32file.GetFileInformationByHandle(handle)[0] & 0x400:
        raise RuntimeError(f'native build directory is an alias: {directory}')
    return handle


def _entries(acl):
    return None if acl is None else [acl.GetAce(number) for number in range(acl.GetAceCount())]


def _is_private(handle, user, acl):
    import win32security

    actual = win32security.GetSecurityInfo(
        handle, win32security.SE_FILE_OBJECT,
        win32security.OWNER_SECURITY_INFORMATION | win32security.DACL_SECURITY_INFORMATION,
    )
    protected = actual.GetSecurityDescriptorControl()[0] & 0x1000
    return (actual.GetSecurityDescriptorOwner() == user and bool(protected)
            and _entries(actual.GetSecurityDescriptorDacl()) == _entries(acl))


def _create_on_windows(root, held):
    import win32con

    user, acl = _private_access()
    for parent in reversed(root.parents):
        _hold(parent, held)
    _create_directory(root, user, acl)
    if not _is_private(_hold(root, held, 1 | win32con.READ_CONTROL), user, acl):
        raise RuntimeError(f'native build directory is not private: {root}')


@contextmanager
def _private_build_directory(root):
    """Create a fresh private build and retain its physical Windows namespace."""
    with ExitStack() as held:
        if sys.platform == 'win32':
            _create_on_windows(root, held)
        else:
            _create_on_posix(root)
        yield


@contextmanager
def _build_stage(root):
    root.parent.mkdir(parents=True, exist_ok=True)
    with _build_lock(root) as acquired:
        if not acquired:
            raise RuntimeError(f'A native build is already using {root}.')
        if root.is_symlink() or root.is_junction() or root.resolve().parent != root.parent.resolve():
            raise RuntimeError(f'Native build staging must be a direct directory: {root}')
        with _private_build_directory(root):
            yield
            try:
                (root / _COMPLETED).touch()
            except OSError as exc:
                print(f'Could not record native build completion for {root.name}: {exc}', file=sys.stderr)
                return  # Retention metadata must not replace a finished wheel with failure.
        _prune_builds(root.parent)


def _declared_inputs():
    """The files a wheel is built from, as ``[tool.daecore-core] build-inputs`` names them.

    A source update keys compiled-core reuse on the same declaration and expands
    a folder entry the same way, so the stage never holds a file that key misses.
    """
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    names = []
    for entry in project['tool']['daecore-core']['build-inputs']:
        if entry.endswith('/'):
            names.extend(path.relative_to(ROOT).as_posix() for path in (ROOT / entry).rglob('*') if path.is_file())
        else:
            names.append(entry)
    return names


@contextmanager
def _prepare(timings=None):
    timings = timings if timings is not None else {}
    with _measure(timings, 'toolchain'):
        _rust_environment()
    inputs = [(name, (ROOT / name).read_bytes()) for name in sorted(_declared_inputs())]
    digest = hashlib.sha256()
    for name, body in inputs:
        digest.update(name.encode() + b'\0' + hashlib.sha256(body).digest())
    identity = digest.hexdigest()[:16]
    root = Path(os.environ.get('CARGO_TARGET_DIR', ROOT / 'target')).absolute() / 'storage-build'
    root = root / f'{sys.implementation.cache_tag}-{platform.machine()}-{identity}-{os.urandom(8).hex()}'
    with _build_stage(root):
        stage = root / 'package'
        stage.mkdir(exist_ok=True)
        # Each interpreter builds in its own staging tree. Wheels can never pick
        # up a sibling interpreter's extension or a stale in-place build.
        for name, body in inputs:
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        package = stage / 'python' / 'daecore_core'
        package.mkdir(parents=True, exist_ok=True)
        with _measure(timings, 'source_downloads'):
            wrapper, cipher = _source(root, 'wrapper', WRAPPER), _source(root, 'cipher', CIPHER)
        with _measure(timings, 'compiler_environment'):
            _compiler_environment()
        with _measure(timings, 'openssl'):
            crypto = _crypto(root)
        with _measure(timings, 'sqlcipher_generation'):
            amalgamation = _amalgamation(root, cipher)
        with _measure(timings, 'storage_driver'):
            native = _driver(root, wrapper, amalgamation, crypto, package)
            _licenses(wrapper, cipher, crypto, package)
        env = dict(os.environ, PYTHONPATH=str(stage / 'python'))
        probe = (
            'from daecore_core import sqlcipher; '
            'c=sqlcipher.connect(":memory:"); '
            'assert c.execute("PRAGMA cipher_version").fetchone()[0].startswith("4.22.0"), "unexpected SQLCipher"; '
            'assert sqlcipher.Connection.__module__.startswith("daecore_core.sqlcipher"); c.close()'
        )
        subprocess.run([sys.executable, '-c', probe], cwd=root, env=env, check=True)
        with native.open('rb') as handle:
            digest = hashlib.file_digest(handle, 'sha256').hexdigest()
        print(f'Qualified storage driver for {sysconfig.get_platform()}: {digest}', flush=True)
        yield stage


def _build_wheel(wheel_directory, config_settings, metadata_directory, timings):
    with _prepare(timings) as stage:
        previous = os.environ.get('CARGO_TARGET_DIR')
        # Cargo can reuse a same-named crate's artifact from a different staging
        # path. Bind its output directory to these exact inputs and interpreter.
        os.environ['CARGO_TARGET_DIR'] = str(stage.parent / 'rust-target')
        try:
            with chdir(stage), _measure(timings, 'rust_and_packaging'):
                return maturin.build_wheel(wheel_directory, config_settings, metadata_directory)
        finally:
            if previous is None:
                os.environ.pop('CARGO_TARGET_DIR', None)
            else:
                os.environ['CARGO_TARGET_DIR'] = previous


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    timings = {}
    try:
        return _build_wheel(wheel_directory, config_settings, metadata_directory, timings)
    finally:
        destination = os.environ.get('DAECORE_BUILD_TIMINGS')
        if destination:
            try:
                Path(destination).write_text(json.dumps({'schema': 1, 'durations_ms': timings}), encoding='utf-8')
            except OSError as exc:
                print(f'Could not record native build timings: {exc}', file=sys.stderr)


def build_sdist(sdist_directory, config_settings=None):
    return maturin.build_sdist(sdist_directory, config_settings)
