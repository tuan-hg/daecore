"""Build and inspect a standalone Relay crate. Runs in the Linux floor image without a checkout."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

TARGETS = {
    'win32': 'x86_64-pc-windows-msvc',
    'linux': 'x86_64-unknown-linux-gnu',
    'darwin': 'aarch64-apple-darwin',
}


def crate_files(crate: Path) -> dict[str, bytes]:
    """Inventory the actual extracted crate, without access to the checkout."""
    files = {}
    pending = [crate]
    while pending:
        path = pending.pop()
        info = path.lstat()
        if not getattr(info, 'st_reparse_tag', 0):
            if stat.S_ISDIR(info.st_mode):
                pending.extend(path.iterdir())
                continue
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                files[path.relative_to(crate).as_posix()] = path.read_bytes()
                continue
        raise ValueError(f'expected a regular unlinked Relay input: {path.name}')
    return files


def checker_name(platform=sys.platform):
    return 'daecore-file-check.exe' if platform == 'win32' else 'daecore-file-check'


def build_identity(files: dict[str, bytes], program: bytes, notices: bytes, *, checker=None, platform=sys.platform) -> str:
    """Transport this digest separately from the executable and license texts."""
    identity = {
        'target': TARGETS[platform],
        'sources': {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
        'program': hashlib.sha256(program).hexdigest(),
        'notices': hashlib.sha256(notices).hexdigest(),
    }
    if checker is not None:
        identity['checker'] = hashlib.sha256(checker).hexdigest()
    elif 'filesystem/Cargo.toml' in files:
        raise ValueError('missing file checker in native build')
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def build_env(crate: Path, target: Path) -> dict[str, str]:
    """Remove checkout and registry paths from both Rust and native diagnostics."""
    env = dict(os.environ, PYTHON_SYS_EXECUTABLE=sys.executable, CARGO_TARGET_DIR=str(target))
    cargo = Path(env.get('CARGO_HOME', Path.home() / '.cargo')).resolve()
    env['CARGO_HOME'] = str(cargo)
    flags = [f'--remap-path-prefix={path}=/{label}' for path, label in (
        (crate, 'relay'), (target, 'target'), (cargo, 'cargo'),
    )]
    if sys.platform == 'win32':
        flags.append('-Ctarget-feature=+crt-static')
        # MSVC embeds absolute __FILE__ locations in AWS-LC diagnostics.
        # Verify the actual binary independently in case the flag is ignored.
        env['CL'] = f'"/d1trimfile:{cargo}"'
    else:
        env['CFLAGS'] = f'-ffile-prefix-map={cargo}=/cargo'
        if sys.platform == 'darwin':
            env['MACOSX_DEPLOYMENT_TARGET'] = '11.0'
    env['CARGO_ENCODED_RUSTFLAGS'] = '\x1f'.join(flags)
    return env


def check_paths(data: bytes, paths: list[Path]) -> None:
    folded = data.lower().replace(b'\\', b'/')
    for path in paths:
        name = path.as_posix()
        for encoding in ('utf-8', 'utf-16le'):
            if name.encode(encoding).lower() in folded:
                raise ValueError(f'Relay contains a private build path ({path.name})')


def _supported_glibc(versions, maximum):
    return bool(versions) and all(_within_floor(v, maximum) for v in versions)


def _within_floor(version, maximum):
    if not re.fullmatch(r'\d+\.\d+(?:\.\d+)?', version):
        return False
    return tuple(map(int, version.split('.'))) <= maximum


def check_linux(dynamic: str, versions: str, *, maximum=(2, 28)) -> list[str]:
    imports = re.findall(r'\(NEEDED\).+?\[(.*?)\]', dynamic)
    allowed = {'libgcc_s.so.1', 'libc.so.6', 'libm.so.6', 'libpthread.so.0', 'librt.so.1',
               'libdl.so.2', 'ld-linux-x86-64.so.2'}
    if 'libc.so.6' not in imports or set(imports) - allowed:
        raise ValueError(f'unexpected Linux runtime dependencies: {imports}')
    if re.search(r'\((RPATH|RUNPATH)\)', dynamic):
        raise ValueError(f'unexpected Linux runtime dependencies: {imports}')
    glibc = set(re.findall(r'Name: GLIBC_(\S+)', versions))
    if not _supported_glibc(glibc, maximum):
        raise ValueError(f'Relay exceeds the glibc {maximum[0]}.{maximum[1]} floor or has no version evidence: {sorted(glibc)}')
    return imports


def _apple_floor(targets):
    return len(targets) == 1 and re.fullmatch(r'11\.0(?:\.0)?', targets[0])


def _system_libraries(imports):
    return all(lib.startswith(('/usr/lib/', '/System/Library/')) for lib in imports)


def check_macos(commands: str, libraries: str) -> list[str]:
    targets = re.findall(r'^\s+minos\s+(\S+)', commands, re.M)
    imports = [line.strip().split(' (', 1)[0] for line in libraries.splitlines()[1:]]
    if not _apple_floor(targets):
        raise ValueError('unexpected macOS deployment target or dependency')
    if 'LC_RPATH' in commands or not imports:
        raise ValueError('unexpected macOS deployment target or dependency')
    if not _system_libraries(imports):
        raise ValueError('unexpected macOS deployment target or dependency')
    return imports


def check_target(data: bytes, platform: str) -> None:
    """The final Linux runner can also check the target without running foreign binaries."""
    if platform == 'linux':
        return _linux_target(data)
    if platform == 'darwin':
        if data[:8] != b'\xcf\xfa\xed\xfe\x0c\0\0\x01':
            raise ValueError('expected macOS arm64')
        return
    if platform == 'win32':
        return _windows_target(data)
    raise ValueError('unsupported Relay target')


def _linux_target(data):
    if data[:6] != b'\x7fELF\x02\x01' or data[18:20] != b'\x3e\x00':
        raise ValueError('expected Linux x86-64')


def _windows_target(data):
    start = int.from_bytes(data[60:64], 'little')
    if data[:2] != b'MZ' or start < 64:
        raise ValueError('expected Windows AMD64')
    if data[start:start + 6] != b'PE\0\0\x64\x86':
        raise ValueError('expected Windows AMD64')


def inspect_binary(path: Path, data: bytes, *, local=False) -> list[str]:
    def output(*args):
        return subprocess.check_output([*args, path], text=True)

    if not os.access(path, os.X_OK):
        raise ValueError('Relay is not executable')
    check_target(data, sys.platform)
    if sys.platform == 'linux':
        return _inspect_linux(output, local)
    if sys.platform == 'darwin':
        return _inspect_macos(output, path)
    return _inspect_windows(output)


def _inspect_linux(output, local):
    maximum = (2, 28)
    if local:
        libc, version = os.confstr('CS_GNU_LIBC_VERSION').split()
        if libc != 'glibc':
            raise ValueError('the local Relay needs glibc')
        maximum = tuple(map(int, version.split('.')))
    return check_linux(output('readelf', '-dW'), output('readelf', '-VW'), maximum=maximum)


def _inspect_macos(output, path):
    if output('lipo', '-archs').strip() != 'arm64':
        raise ValueError('expected macOS arm64')
    subprocess.run(['codesign', '--verify', '--strict', path], check=True)
    if 'com.apple.quarantine' in output('xattr').splitlines():
        raise ValueError('quarantined Relay')
    return check_macos(output('otool', '-l'), output('otool', '-L'))


def _inspect_windows(output):
    vswhere = Path(os.environ['ProgramFiles(x86)']) / 'Microsoft Visual Studio/Installer/vswhere.exe'
    tools = subprocess.check_output([vswhere, '-latest', '-products', '*', '-find',
                                     r'VC\Tools\MSVC\*\bin\Hostx64\x64\dumpbin.exe'], text=True)
    dependencies = output(tools.splitlines()[0], '/nologo', '/dependents')
    imports = re.findall(r'^\s+(\S+\.dll)\s*$', dependencies.lower(), re.M)
    if 'kernel32.dll' not in imports or set(imports) - {
        'kernel32.dll', 'ntdll.dll', 'advapi32.dll', 'bcryptprimitives.dll', 'ws2_32.dll',
        'api-ms-win-core-synch-l1-2-0.dll', 'bcrypt.dll', 'userenv.dll',
    }:
        raise ValueError(f'unexpected Windows runtime dependencies: {imports}')
    return imports


def _license_texts(folder, name):
    files = [p for p in folder.iterdir() if p.is_file() and p.name.lower().startswith(('license', 'notice', 'copying'))]
    if name == 'aws-lc-sys':
        files.extend([folder / 'aws-lc/LICENSE', folder / 'aws-lc/third_party/fiat/LICENSE'])
    if not files:
        raise ValueError(f'missing license for {name}')
    for path in files:
        text = path.read_text(encoding='utf-8')
        if not text.strip():
            raise ValueError(f'empty notice for {name}')
        yield text


def _dependencies(crate, env):
    raw = subprocess.check_output(['cargo', 'metadata', '--format-version', '1', '--locked',
                                   '--filter-platform', TARGETS[sys.platform]], cwd=crate, env=env)
    return {p['id']: p for p in json.loads(raw)['packages'] if Path(p['manifest_path']).parent != crate}


def notices(crate: Path, env: dict[str, str]) -> str:
    """Ship each locked dependency's original license once across both programs."""
    packages = _dependencies(crate, env) | _dependencies(crate / 'filesystem', env)
    texts = [(crate / name).read_text(encoding='utf-8') for name in ('LICENSE', 'NOTICE')]
    # The source updater can replace the first-party text while retaining
    # the verified licenses of this exact dependency build.
    texts.append('--- Daecore Relay dependency notices ---')
    for key in sorted(packages):
        pkg = packages[key]
        folder = Path(pkg['manifest_path']).parent
        if pkg['source'] != 'registry+https://github.com/rust-lang/crates.io-index' or not pkg['license']:
            raise ValueError(f'unreviewed Relay dependency: {pkg["name"]}')
        texts.append(f'{pkg["name"]} {pkg["version"]} ({pkg["license"]})')
        texts.extend(_license_texts(folder, pkg['name']))
    return '\n\n'.join(texts)


def _compile(crate, env):
    subprocess.run(['cargo', 'test', '--locked', '--release'], cwd=crate, env=env, check=True)
    messages = subprocess.check_output(['cargo', 'build', '--locked', '--release',
                                        '--message-format=json-render-diagnostics'], cwd=crate, env=env)
    records = [json.loads(line) for line in messages.splitlines()]
    binary, = [Path(r['executable']) for r in records if r.get('executable')]
    return binary, records


def _generated(records):
    out, = [Path(r['out_dir']) for r in records if r['reason'] == 'build-script-executed'
            and (Path(r['out_dir']) / 'wire.rs').is_file()]
    return out


def _check_toolchain(crate):
    pin = tomllib.loads((crate / 'rust-toolchain.toml').read_text(encoding='utf-8'))['toolchain']['channel']
    rust = subprocess.check_output(['rustc', '-Vv'], cwd=crate, text=True).splitlines()
    if f'release: {pin}' not in rust or f'host: {TARGETS[sys.platform]}' not in rust:
        raise ValueError('wrong Relay compiler or target')


def _ship(binary, destination, paths, local):
    shipped = destination / binary.name
    shutil.copyfile(binary, shipped)
    shipped.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)
    data = shipped.read_bytes()
    check_paths(data, paths)
    imports = inspect_binary(shipped, data, local=local)
    print(f'{binary.name} {hashlib.sha256(data).hexdigest()} dependencies: {imports}')
    return data


def build(crate: Path, destination: Path, *, local=False) -> str:
    sources = crate_files(crate)
    _check_toolchain(crate)
    _check_toolchain(crate / 'filesystem')
    destination.mkdir(exist_ok=False)
    target = destination / 'build'
    env = build_env(crate, target)
    paths = [crate, target, Path(env['CARGO_HOME']), Path(sys.executable), Path.home()]
    binary, records = _compile(crate, env)
    out = _generated(records)
    data = _ship(binary, destination, paths, local)
    checker, _ = _compile(crate / 'filesystem', env)
    checker_data = _ship(checker, destination, paths, local)
    for file in ('launcher.bin', 'wire.rs'):
        shutil.copyfile(out / file, destination / file)
    for file in (crate / 'mcp_relay.py', out / 'launcher.bin'):
        if hashlib.sha256(file.read_bytes()).hexdigest().encode() not in data:
            raise ValueError(f'missing native content pin for {file.name}')
    license_text = notices(crate, env).encode('utf-8')
    (destination / 'THIRD-PARTY.txt').write_bytes(license_text)
    if sources != crate_files(crate):
        raise ValueError('Relay source changed during the build')
    digest = build_identity(sources, data, license_text, checker=checker_data)
    print(f'Relay build SHA-256: {digest}')
    return digest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('crate', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    build(args.crate.resolve(), args.destination.resolve())
