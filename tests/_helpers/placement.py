"""Fake ONNX boundary for placement proof tests; never loads a graph."""
import json
import sys
from pathlib import Path


class _FakeSession:
    """Enough of ``ort.InferenceSession`` for the probe's control flow."""

    def __init__(self, realized, profile_events, profile_dir: Path):
        self._realized = list(realized)
        self._events = profile_events
        self._profile_dir = profile_dir

    def get_providers(self):
        return list(self._realized)

    def get_inputs(self):
        return []

    def run(self, _names, _inputs):
        import numpy as np

        return [np.asarray([0.5], dtype=np.float32)]

    def end_profiling(self):
        path = self._profile_dir / 'profile.json'
        path.write_text(json.dumps(self._events), encoding='utf-8')
        return str(path)


class _FakeOptions:
    def __init__(self):
        self.entries: dict[str, str] = {}

    def add_session_config_entry(self, key, value):
        self.entries[key] = value

    def add_provider_for_devices(self, devices, options):
        self.devices = devices
        self.device_options = options


def fake_ort(monkeypatch, tmp_path, *, realized, events):
    """A stand-in ``onnxruntime`` whose session realizes ``realized``."""
    import numpy as np

    options = _FakeOptions()
    constructed = []

    def session_options(**kwargs):
        options.log_severity_level = kwargs.get('log_severity_level')
        return options

    monkeypatch.setattr(
        'daecore.inference.providers.resident_session_options', session_options,
    )
    monkeypatch.setattr(
        'daecore.inference.providers.ensure_cuda_ready', lambda chain: None,
    )

    class _Ort:
        disable_telemetry_events = staticmethod(lambda: None)

        @staticmethod
        def InferenceSession(path, sess_options=None, providers=None):  # noqa: N802
            constructed.append((Path(path), sess_options, list(providers) if providers else None))
            return _FakeSession(realized, events, Path(getattr(sess_options, "profile_file_prefix", str(tmp_path / "profile"))).parent)

    monkeypatch.setitem(sys.modules, "onnxruntime", _Ort)
    return _Ort, np, options, constructed
