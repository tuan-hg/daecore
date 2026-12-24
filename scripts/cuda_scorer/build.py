"""Build the platform scorer offline with pinned ONNX Runtime headers and CUDA tools.

Use x64 MSVC or Linux g++ with the manylinux sysroot. Only the build needs a compiler.
The output deliberately excludes the model weights.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

_SOURCE = Path(__file__).resolve().parent
_HEADERS = {
    'onnxruntime_c_api.h': '9ed0d7054a4e74249467365b25b415d36f51a44a6349e2a994a1812e4723d1e2',
    'onnxruntime_cxx_api.h': '5eb8809db561261210ffcafcf9823873f0603fd799542797b6b728bb3f75e5f6',
    'onnxruntime_cxx_inline.h': '022f4559009a35b157bc05a1aae9a59a2603a17e535d9410a49d0f9187f18039',
    'onnxruntime_ep_c_api.h': 'e94ac3490697bdb107844fa9d403952ee7136134132a057eae5c1207b57ce352',
    'onnxruntime_float16.h': '88b242845d25981633a0bbd1c148e273cf8bfb016ea3f57c4af41a06530f72b0',
}


def _checked(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Unexpected input for the CUDA scorer: {path.name}')
    return data


def _graph(source: Path) -> bytes:
    """Replace only the registered export's fused regions, indexed by its exact digest."""
    import onnx
    from onnx import helper

    from daecore.inference.roles.reranker_bundle import RERANK_BUNDLE_SPECS
    from daecore.model_ids import RERANKER_MODEL_ID

    spec = RERANK_BUNDLE_SPECS[RERANKER_MODEL_ID]
    original = next(a for a in spec.artifacts if a.local_path == 'model.onnx')
    if spec.revision != 'f037e4840872b0cc83ce995e14b7fec52d3c4dde':
        raise ValueError('Requalify the scorer for this revision before building')
    model = onnx.load_model_from_string(_checked(source, original.source_sha256))
    graph = model.graph
    if {e.value for t in graph.initializer for e in t.external_data if e.key == 'location'} != {'model.onnx.data'}:
        raise ValueError('Unexpected external weight layout')
    nodes = list(graph.node)
    producers = {key: op for op in nodes for key in op.output}
    domain = 'ai.daecore.ettin'
    replaced = Counter()

    def output(index):
        return nodes[index].output[0]

    def replace(kind, inputs, outputs):
        name = f'daecore_{kind}_{replaced[kind]}'
        op = helper.make_node(kind, inputs, outputs, name=name, domain=domain)
        for key in outputs:
            producers[key] = op
        replaced[kind] += 1

    for i, op in enumerate(nodes):
        if op.op_type != 'Softmax':
            continue
        # The first layer also constructs the shared position inputs.
        projection = i - (38 if i == 82 else 33)
        query = nodes[i - 3].input[0]
        key = nodes[i - 4].input[0]
        value = nodes[i + 1].input[1]
        bias = nodes[i - 1].input[1]
        if (nodes[projection].op_type != 'MatMul' or nodes[i - 4].op_type != 'Transpose'
                or bias not in (output(26), output(34))):
            raise ValueError('Unexpected attention layout')
        replace('Positions', [output(projection), output(56), output(57)], [query, key, value])
        replace('Local' if bias == output(34) else 'Full', [output(i - 2), 'attention_mask'], [output(i)])
        start = next(j for j in range(i + 1, i + 19) if nodes[j].op_type == 'Slice')
        if nodes[start + 7].op_type != 'Mul' or nodes[start + 8].op_type != 'MatMul':
            raise ValueError('Unexpected activation layout')
        replace('Activation', [nodes[start].input[0]], [output(start + 7)])
    if replaced['Positions'] != 22 or replaced['Activation'] != 22 or not replaced['Local'] or not replaced['Full']:
        raise ValueError('Incomplete scorer graph')

    # Walk backwards from the unchanged classifier. Keep original tensor
    # names and shape information so placement can still inspect the graph.
    live, emitted, ordered = set(), set(), []

    def visit(key):
        if key in live:
            return
        live.add(key)
        node = producers.get(key)
        if node is not None and node.output[0] not in emitted:
            emitted.update(node.output)
            for name in node.input:
                visit(name)
            ordered.append(node)

    for result in graph.output:
        visit(result.name)
    # The exporter attaches training-machine paths and stack traces to
    # every node. These annotations have no role in inference.
    for node in ordered:
        node.ClearField('metadata_props')
    for field, retained in ((graph.node, ordered),
                            (graph.value_info, [v for v in graph.value_info if v.name in emitted]),
                            (graph.initializer, [v for v in graph.initializer if v.name in live])):
        del field[:]
        field.extend(retained)
    model.opset_import.append(helper.make_opsetid(domain, 1))
    return model.SerializeToString(deterministic=True)


# Native targets cover the CUDA 12.x column of the pinned cuDNN support
# matrix. Include baseline PTX for later GPUs that can compile it.
_TARGETS = (75, 80, 86, 89, 90, 100, 103, 120, 121)


def _compile(compiler, code: bytes, arch: bytes, *, ptx: bool) -> bytes:
    program = ctypes.c_void_p()

    def check(result):
        if result:
            raise RuntimeError(f'NVRTC error {result} for {arch!r}')

    check(compiler.nvrtcCreateProgram(ctypes.byref(program), code, b'scoring.cu', 0, None, None))
    try:
        target = b'compute_' if ptx else b'sm_'
        args = (ctypes.c_char_p * 2)(b'-arch=' + target + arch, b'--std=c++17')
        size = ctypes.c_size_t()
        if compiler.nvrtcCompileProgram(program, len(args), args):
            check(compiler.nvrtcGetProgramLogSize(program, ctypes.byref(size)))
            log = ctypes.create_string_buffer(size.value)
            check(compiler.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.value.decode(errors='replace'))
        get_size = compiler.nvrtcGetPTXSize if ptx else compiler.nvrtcGetCUBINSize
        get = compiler.nvrtcGetPTX if ptx else compiler.nvrtcGetCUBIN
        check(get_size(program, ctypes.byref(size)))
        image = ctypes.create_string_buffer(size.value)
        check(get(program, image))
        return image.raw
    finally:
        check(compiler.nvrtcDestroyProgram(ctypes.byref(program)))


def _fatbin(compiler, packer) -> bytes:
    """Let the NVIDIA driver choose native code or compile the portable image."""
    def check(result):
        if result:
            raise RuntimeError(f'nvFatbin error {result}')

    code = (_SOURCE / 'scoring.cu').read_bytes().replace(b'\r\n', b'\n')
    handle = ctypes.c_void_p()
    host = b'-host=windows' if os.name == 'nt' else b'-host=linux'
    options = (ctypes.c_char_p * 2)(host, b'-compress-all')
    check(packer.nvFatbinCreate(ctypes.byref(handle), options, len(options)))
    try:
        for target in _TARGETS:
            arch = str(target).encode('ascii')
            image = _compile(compiler, code, arch, ptx=False)
            check(packer.nvFatbinAddCubin(handle, image, ctypes.c_size_t(len(image)), arch, b'sm_' + arch))
        baseline = str(min(_TARGETS)).encode('ascii')
        ptx = _compile(compiler, code, baseline, ptx=True)
        check(packer.nvFatbinAddPTX(handle, ptx, ctypes.c_size_t(len(ptx)), baseline, b'portable', b''))
        size = ctypes.c_size_t()
        check(packer.nvFatbinSize(handle, ctypes.byref(size)))
        data = ctypes.create_string_buffer(size.value)
        check(packer.nvFatbinGet(handle, data))
        return data.raw
    finally:
        check(packer.nvFatbinDestroy(ctypes.byref(handle)))


def _library(root: Path, sysroot: Path | None = None) -> Path:
    from importlib.metadata import distribution

    def sdk(name):
        return Path(distribution(f'nvidia-{name}-cu12').locate_file('nvidia'))

    cuda = sdk('cuda-runtime') / 'cuda_runtime'
    nvrtc = sdk('cuda-nvrtc') / 'cuda_nvrtc'
    packer = sdk('nvfatbin') / 'nvfatbin'
    if sys.platform == 'win32':
        with os.add_dll_directory(str(nvrtc / 'bin')):
            data = _fatbin(ctypes.CDLL(str(nvrtc / 'bin/nvrtc64_120_0.dll')),
                           ctypes.CDLL(str(packer / 'bin/nvfatbin_120_0.dll')))
        # Conforming lambda processing avoids path-dependent function layout.
        command = ['cl.exe', '/nologo', '/O2', '/MD', '/LD', '/EHsc', '/Zc:lambda', '/std:c++17', '/bigobj',
                   '/Brepro', '/DNOMINMAX', '/I.', f'/I{cuda / "include"}', 'operators.cpp',
                   '/link', '/Brepro', '/out:scorer.dll', str(cuda / 'lib/x64/cuda.lib')]
        output = root / 'scorer.dll'
    elif sys.platform == 'linux':
        data = _fatbin(ctypes.CDLL(str(nvrtc / 'lib/libnvrtc.so.12')),
                       ctypes.CDLL(str(packer / 'lib/libnvfatbin.so.12')))
        flags = []
        if sysroot is not None:
            # Host libstdc++ can advertise timed lock APIs newer than the
            # target glibc. The scorer only needs ordinary mutexes.
            (root / 'target.h').write_text(
                '#include <bits/c++config.h>\n#undef _GLIBCXX_USE_PTHREAD_COND_CLOCKWAIT\n'
                '#undef _GLIBCXX_USE_PTHREAD_MUTEX_CLOCKLOCK\n#undef _GLIBCXX_USE_PTHREAD_RWLOCK_CLOCKLOCK\n'
            )
            flags = ['-include', 'target.h', f'--sysroot={sysroot}', f'-L{sysroot}/usr/lib64', f'-L{sysroot}/lib64']
        command = ['g++', *flags, '-std=c++17', '-O2', '-fPIC', '-shared', '-fvisibility=hidden',
                   '-fvisibility-inlines-hidden', '-Wl,-z,relro,-z,now,-z,defs', '-Wl,--build-id=none',
                   '-I.', f'-I{cuda / "include"}', 'operators.cpp', '-ldl', '-pthread', '-o', 'scorer.so']
        output = root / 'scorer.so'
    else:
        raise ValueError('CUDA scoring requires Windows or Linux')
    (root / 'scoring.inc').write_text('alignas(8) static const unsigned char scoring_image[] = {'
                                      + ','.join(map(str, data)) + '};', encoding='ascii')
    (root / 'operators.cpp').write_bytes((_SOURCE / 'operators.cpp').read_bytes().replace(b'\r\n', b'\n'))
    subprocess.run(command, cwd=root, check=True)
    return output


def build(headers: Path, source: Path, destination: Path, sysroot: Path | None) -> None:
    import onnx

    from daecore.inference.cuda_scorer import BUILD
    from daecore.private_files import create_private_directory

    graph = _graph(source)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name, expected in _HEADERS.items():
            (root / name).write_bytes(_checked(headers / name, expected))
        library = _library(root, sysroot)
        onnx.checker.check_model(str(source))
        binary = library.read_bytes()
        files = [(library.name, binary), ('ettin.onnx', graph)]
        for name, data in files:
            print(name, len(data), hashlib.sha256(data).hexdigest())
        if (BUILD.library is None or library.name != BUILD.library.name or len(binary) != BUILD.library.size
                or hashlib.sha256(binary).hexdigest() != BUILD.library.sha256
                or hashlib.sha256(graph).hexdigest() != BUILD.graph):
            raise ValueError('Unqualified scorer build. Review the inputs and repeat numerical qualification.')
        if destination.exists():
            raise FileExistsError(destination)
        create_private_directory(destination)
        for name, data in files:
            with (destination / name).open('xb') as stream:
                stream.write(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headers', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sysroot', type=Path, help='Linux target system headers and libraries')
    opts = parser.parse_args()
    build(opts.headers, opts.model, opts.output, opts.sysroot.resolve() if opts.sysroot else None)
