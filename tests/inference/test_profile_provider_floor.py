"""Invalid execution-profile state cannot inherit installed providers."""
import json
import sys
from unittest import mock

from daecore.inference import profile as execution_profile
from daecore.inference.providers import (
    _embedder_providers,
    bulk_classifier_providers,
    query_path_providers,
    rerank_providers,
)
from tests.inference.test_providers import _IsolatedHome


class FailSafeFloorTests(_IsolatedHome):
    def test_unconfigured_home_serves_the_cpu_floor(self):
        self.assertEqual(_embedder_providers(), ["CPUExecutionProvider"])
        self.assertEqual(query_path_providers(), ["CPUExecutionProvider"])
        self.assertEqual(bulk_classifier_providers(), ["CPUExecutionProvider"])
        self.assertEqual(rerank_providers(), [])

    def test_corrupt_record_never_inherits_advertised_providers(self):
        state_path = execution_profile.state_path()
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text("{broken json", encoding="utf-8")
        execution_profile.invalidate_cache()
        runtime = mock.Mock()
        runtime.get_available_providers.return_value = [
            "CUDAExecutionProvider", "WebGpuExecutionProvider", "CPUExecutionProvider",
        ]
        with mock.patch.dict(sys.modules, {"onnxruntime": runtime}):
            self.assertEqual(_embedder_providers(), ["CPUExecutionProvider"])
            self.assertEqual(rerank_providers(), [])
        runtime.get_available_providers.assert_not_called()
        active = execution_profile.active_profile()
        self.assertEqual(active.provenance, "corrupt")
        self.assertEqual(active.repair, "daecore update --accelerator auto")

    def test_unknown_recorded_profile_is_corrupt_and_serves_the_floor(self):
        self._activate("cpu.r3")
        payload = execution_profile.load_state().record.payload()
        payload["active_profile"] = "coreml.v9"
        execution_profile.state_path().write_text(json.dumps(payload), encoding="utf-8")
        execution_profile.invalidate_cache()
        self.assertEqual(execution_profile.active_profile().provenance, "corrupt")
        self.assertEqual(_embedder_providers(), ["CPUExecutionProvider"])
