"""Invalid execution-profile state cannot inherit installed providers."""
import json
import sys
from unittest import mock

from daecore.inference import profile as execution_profile
from daecore.inference.providers import (
    bulk_classifier_providers,
    embedder_providers,
    query_path_providers,
    rerank_providers,
)
from tests.inference.test_providers import _IsolatedHome


class FailSafeFloorTests(_IsolatedHome):
    def test_unconfigured_home_serves_the_cpu_floor(self):
        assert embedder_providers() == ["CPUExecutionProvider"]
        assert query_path_providers() == ["CPUExecutionProvider"]
        assert bulk_classifier_providers() == ["CPUExecutionProvider"]
        assert rerank_providers() == ["CPUExecutionProvider"]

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
            assert embedder_providers() == ["CPUExecutionProvider"]
            assert rerank_providers() == ["CPUExecutionProvider"]
        runtime.get_available_providers.assert_not_called()
        active = execution_profile.active_profile()
        assert active.provenance == "corrupt"
        assert active.repair == "daecore doctor -v"

    def test_unknown_recorded_profile_is_corrupt_and_serves_the_floor(self):
        self._activate("cpu.r4")
        payload = execution_profile.load_state().record.payload()
        payload["active_profile"] = "coreml.v9"
        execution_profile.state_path().write_text(json.dumps(payload), encoding="utf-8")
        execution_profile.invalidate_cache()
        assert execution_profile.active_profile().provenance == "corrupt"
        assert embedder_providers() == ["CPUExecutionProvider"]
