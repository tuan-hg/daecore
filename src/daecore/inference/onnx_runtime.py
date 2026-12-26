"""Load ONNX Runtime, which runs the models, with its own usage events off."""
from __future__ import annotations


def load():
    """The library, told to record no usage events. Ask for it before each use instead of keeping it.

    On Windows it turns them back on by itself whenever a trace session starts to listen. The few that its import
    records come before any call can stop them: its version, its providers, and the GPU's or NPU's name and driver.
    """
    import onnxruntime as ort

    ort.disable_telemetry_events()
    return ort


__all__ = ['load']
