#!/usr/bin/env python3
"""Build the small libraries that stand in for NVIDIA's cuFFT and cuRAND.

ONNX Runtime's CUDA provider loads only when it finds both libraries, although no model Daecore runs computes a Fourier
transform or a random number. The five cuFFT functions here only answer "not implemented". On Linux the provider also
names cuRAND, but uses none of its functions.

Builds are repeatable, so each result must match its digest below. Use an x64 developer shell with MSVC 14.44.35207 and
the Windows SDK 10.0.22621, or GCC 13.3 on Linux:

    python scripts/build_cuda_stand_ins.py <new folder>

After a deliberate change, run both models with the new libraries on Windows and on Linux before changing a digest.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / 'src/daecore/inference/_cuda'
DIGESTS = {
    'cufft64_11.dll': '42c405a6276bd11100d0579021973133f57942e8f3554660b8a54724d3622fad',
    'libcufft.so': '50bb81971af4477013bc8648418926f785db8a67ccdbdfa3f62c7b0519c5ccee',
    'libcurand.so': '82fea0003338e8b177ee7f939952b34e9c05b0a04c23ae050f58ad88acecb18d',
}
#: Every cuFFT function the provider imports. 14 is cuFFT's own code for "not implemented".
FUNCTIONS = ('cufftCreate', 'cufftDestroy', 'cufftSetStream', 'cufftXtMakePlanMany', 'cufftXtExec')
NOT_IMPLEMENTED = 14

_PROPERTIES = '''1 VERSIONINFO
FILEVERSION 1,0,0,0
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904B0"
    BEGIN
      VALUE "CompanyName", "Daecore"
      VALUE "FileDescription", "Stands in for NVIDIA cuFFT, which Daecore never calls"
      VALUE "FileVersion", "1.0"
      VALUE "OriginalFilename", "cufft64_11.dll"
      VALUE "ProductName", "Daecore"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x0409, 1200
  END
END
'''


def _functions(prefix: str) -> str:
    return ''.join(f'{prefix} int {name}(void) {{ return {NOT_IMPLEMENTED}; }}\n' for name in FUNCTIONS)


def _windows(folder: Path) -> list[Path]:
    (folder / 'cufft.c').write_text(_functions('__declspec(dllexport)'), encoding='ascii', newline='\n')
    (folder / 'cufft.rc').write_text(_PROPERTIES, encoding='ascii', newline='\n')
    for command in (
        ['cl.exe', '/nologo', '/c', '/O1', '/GS-', '/Zl', 'cufft.c'],
        ['rc.exe', '/nologo', '/fo', 'cufft.res', 'cufft.rc'],
        ['link.exe', '/nologo', '/DLL', '/NOENTRY', '/NODEFAULTLIB', '/Brepro', '/OUT:cufft64_11.dll',
         'cufft.obj', 'cufft.res'],
    ):
        subprocess.run(command, cwd=folder, check=True)
    return [folder / 'cufft64_11.dll']


def _linux(folder: Path) -> list[Path]:
    (folder / 'cufft.c').write_text(_functions('__attribute__((visibility("default")))'), encoding='ascii')
    # The provider asks for these functions under the library's version name.
    (folder / 'cufft.map').write_text('libcufft.so.11 { global: cufft*; local: *; };\n', encoding='ascii')
    (folder / 'curand.c').write_text('', encoding='ascii')
    flags = ['-shared', '-nostdlib', '-fPIC', '-O1', '-fno-ident', '-fno-asynchronous-unwind-tables', '-s',
             '-Wl,--build-id=none', '-Wl,-z,noexecstack', '-Wl,-z,noseparate-code']
    for output, soname, more in (('libcufft.so', 'libcufft.so.11', ['cufft.c', '-Wl,--version-script=cufft.map']),
                                 ('libcurand.so', 'libcurand.so.10', ['curand.c'])):
        subprocess.run(['gcc', *flags, f'-Wl,-soname,{soname}', *more, '-o', output], cwd=folder, check=True)
    return [folder / 'libcufft.so', folder / 'libcurand.so']


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('folder', type=Path, help='a folder that does not exist yet')
    folder = parser.parse_args().folder
    folder.mkdir()
    built = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
             for path in (_windows if sys.platform == 'win32' else _linux)(folder)}
    changed = [name for name, digest in built.items() if digest != DIGESTS[name]]
    for name, digest in built.items():
        print(digest, name, '(not the packaged build)' if name in changed else '')
    return 1 if changed else 0


if __name__ == '__main__':
    raise SystemExit(main())
