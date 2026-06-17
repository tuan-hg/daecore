"""Unit tests for the shared int8 quantization helper."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# scripts/ must be on the path so ``from scripts._ft_onnx import ...`` works.
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


class QuantizeToInt8Tests(unittest.TestCase):
    def test_callable(self):
        from scripts._ft_onnx import quantize_to_int8
        self.assertTrue(callable(quantize_to_int8))

    def test_delegates_to_quantize_dynamic_with_qint8(self):
        # quantize_dynamic and QuantType are imported lazily inside the function
        # body (no module-level import), so mock at the source module rather than
        # at the scripts._ft_onnx attribute namespace.
        from scripts._ft_onnx import quantize_to_int8

        fp32 = Path("/fake/model.onnx")
        int8 = Path("/fake/model_int8.onnx")

        mock_qt = mock.MagicMock()
        mock_qt.QInt8 = "QINT8_SENTINEL"

        with mock.patch("onnxruntime.quantization.quantize_dynamic") as mock_qd, \
             mock.patch("onnxruntime.quantization.QuantType", mock_qt):
            quantize_to_int8(fp32, int8)

        mock_qd.assert_called_once_with(
            str(fp32), str(int8), weight_type="QINT8_SENTINEL"
        )

    def test_paths_are_stringified(self):
        """quantize_dynamic must receive str paths, not Path objects."""
        from scripts._ft_onnx import quantize_to_int8

        captured = {}

        def _capture(fp32_str, int8_str, **kw):
            captured["fp32"] = fp32_str
            captured["int8"] = int8_str

        fp32 = Path("/a/b/model.onnx")
        int8 = Path("/a/b/model_int8.onnx")

        with mock.patch("onnxruntime.quantization.quantize_dynamic", side_effect=_capture), \
             mock.patch("onnxruntime.quantization.QuantType"):
            quantize_to_int8(fp32, int8)

        self.assertIsInstance(captured["fp32"], str)
        self.assertIsInstance(captured["int8"], str)
        self.assertEqual(captured["fp32"], str(fp32))
        self.assertEqual(captured["int8"], str(int8))


if __name__ == "__main__":
    unittest.main()
