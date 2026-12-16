# Rebuild and check the CUDA reranker

On Windows and Linux x64 with ONNX Runtime GPU 1.24.4, Daecore
combines three sequences of operations in each of Ettin's 22
layers. It applies position information while rearranging the input,
combines the attention mask with normalization, and computes the
activation and gate together. This avoids writing and reading temporary
arrays between steps. The weights, precision and batch planner stay the
same. The NVIDIA driver picks a compiled version for the GPU or
compiles the portable instructions (PTX). If it cannot load the
operations, Daecore uses the original model.

Each CUDA platform's wheel includes its own library and the same
[model graph](../../src/daecore/inference/_scoring/). The source
archive contains both libraries.
Installing or updating Daecore needs no CUDA compiler. Rebuild these
files only to check a release or qualify a change.

## Prepare an isolated copy

The reference build used Python 3.14, ONNX 1.23.2, ONNX Runtime GPU
1.24.4 and three NVIDIA development packages, `nvidia-cuda-runtime-cu12`
12.9.79, `nvidia-cuda-nvrtc-cu12` 12.9.86 and `nvidia-nvfatbin-cu12`
12.9.82. Use the five headers listed in
[the builder](build.py) from the
[matching ONNX Runtime release](https://github.com/microsoft/onnxruntime/tree/v1.24.4/include/onnxruntime/core/session).
The builder checks each digest before compilation. On Windows, use
an x64 Visual Studio developer shell with MSVC 14.34.31933. On Linux,
use GCC 13.3 and a glibc 2.28 target directory from conda-forge's
`sysroot_linux-64 2.28 he3f20f0_9` and
`kernel-headers_linux-64 4.18.0 he073ed8_9`.

Use a disposable source copy in a private directory and a separate
private copy of the managed models with one registered revision of
the reranker. Set `$modelCopy` to the directory containing `managed`,
`$headers` to the header directory and `$graph` to the revision's
original `model.onnx`. Choose an unused directory for `$output`.

```powershell
$env:PYTHONPATH = (Resolve-Path -LiteralPath src).Path
$env:DAECORE_MODELS_HOME = $modelCopy
python scripts/cuda_scorer/build.py --headers $headers --model $graph --output $output
```

On Linux, set the equivalent environment variables and add
`--sysroot "$sysroot"` to the build command. Point it to the target
directory containing `usr/include` and `usr/lib64`.

The builder checks both outputs against the digests in
[the session loader](../../src/daecore/inference/cuda_scorer.py).
Rebuild twice in different directories. A changed compiler, runtime
or model can invalidate the result. Investigate any mismatch before
qualifying replacements. Keep the original weights outside the wheel.

## Verify the results

Use a machine with enough free GPU memory and no other model worker.
Run the check explicitly against the disposable copy.

```powershell
$env:ETTIN_CUDA_TEST_MODEL = $graph
python -m pytest -q tests/inference/test_cuda_scorer.py
```

Without `ETTIN_CUDA_TEST_MODEL`, pytest skips the GPU comparison.
With it set, the test requires the packaged scorer, checks placement
and compares scores byte for byte against ordinary execution. It
includes all 16 batch sizes, padding and lengths on either side of
the normalization change at 1,024 tokens. A missing build, unsupported
device or changed score fails the check.

Measure recall separately against the previous app with identical
questions and index contents. Record the actual batch shapes. Compare
scores and complete replies for identical inputs, then check result
order, membership and every continuation as free memory varies. Repeat
the previous app as a control. A change in batch shape can move a
result across the relevance threshold even when its rank stays the same.
