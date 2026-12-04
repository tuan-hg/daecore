"""Prepare the current development venv for inference on this machine."""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main() -> None:
    from daecore.runtime_contracts import SUPPORTED_ACCELERATOR_MODES, runtime_install_plan
    from daecore.runtime_use import is_managed_runtime_location

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--accelerator', choices=SUPPORTED_ACCELERATOR_MODES, default='auto')
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix or is_managed_runtime_location(Path(sys.prefix)):
        parser.error('run this with the Python in your development venv')

    from daecore.inference import profile
    from daecore.package_install import install_overlay

    # Probe with the development interpreter, using a private home and model queue.
    with tempfile.TemporaryDirectory(prefix='daecore-dev-') as directory:
        scratch = Path(directory)
        os.environ['DAECORE_HOME'] = str(scratch / 'home')
        mode = profile.resolve_requested(args.accelerator).profile.mode
        if mode != 'cpu':
            # An existing venv can run a graph while holding older accelerator libraries.
            # Apply the lock on every setup, using the developer's normal package cache.
            install_overlay(sys.executable, mode, timeout=900)
        os.environ.update(LOCALAPPDATA=directory, XDG_STATE_HOME=directory)
        from daecore.inference.accelerator import verify_runtime_provider
        if mode != 'cpu':
            verified, detail = verify_runtime_provider(runtime_install_plan(mode))
            if not verified:
                raise RuntimeError(f'{mode} inference failed its development environment check: {detail}')

        # CPU execution is available even when the preferred provider is accelerated.
        # Import ORT only after installation: the overlay can replace its native module.
        import numpy as np
        import onnxruntime as ort
        from onnxruntime.datasets import get_example

        cpu = runtime_install_plan('cpu')
        if ort.__version__ != cpu.runtime_version:
            raise RuntimeError(f'the development environment requires ONNX Runtime {cpu.runtime_version}')
        session = ort.InferenceSession(get_example('sigmoid.onnx'), providers=[cpu.provider])
        values = np.zeros((3, 4, 5), dtype=np.float32)
        output, = session.run(None, {session.get_inputs()[0].name: values})
        if session.get_providers() != [cpu.provider] or not np.array_equal(output, np.full_like(values, 0.5)):
            raise RuntimeError('CPU inference failed its development environment check')
        verified = [cpu.provider]
        if mode != 'cpu':
            verified.append(runtime_install_plan(mode).provider)
        print(f'{sys.executable}: {", ".join(verified)} verified')


if __name__ == '__main__':
    main()
