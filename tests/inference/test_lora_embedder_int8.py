"""Test that LoraOnnxEmbedder prefers model_int8.onnx over model.onnx."""
from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.inference._locked_session import LockedSession  # noqa: E402


def _make_bundle_dir(tmp: Path, *, include_int8: bool) -> Path:
    """Write a minimal ONNX bundle directory for LoraOnnxEmbedder.

    The constructor reads tokenizer.json and optionally opens model.onnx /
    model_int8.onnx via ort.InferenceSession (mocked in tests). The JSON files
    must be real so json.load() and Tokenizer.from_file() succeed without
    mocking the filesystem.
    """
    bundle = tmp / "bundle"
    bundle.mkdir()
    # Bare tokenizer.json — enable_padding/enable_truncation use fallback
    # defaults when the padding key is absent.
    (bundle / "tokenizer.json").write_text(
        json.dumps({"padding": {"pad_id": 0, "pad_token": "[PAD]"}}),
        encoding="utf-8",
    )
    # The fp32 file must always exist (it is the fallback path).
    (bundle / "model.onnx").write_bytes(b"")
    if include_int8:
        (bundle / "model_int8.onnx").write_bytes(b"")
    return bundle


class EmbedderInt8PreferenceTests(unittest.TestCase):
    """LoraOnnxEmbedder must pick model_int8.onnx when it exists."""

    def _load_embedder(self, bundle: Path):
        """Reload the module cleanly and return the class."""
        # Fresh reload so module-level DEFAULT_ONNX_DIR doesn't interfere.
        from daecore.inference import lora_embedder
        return importlib.reload(lora_embedder).LoraOnnxEmbedder

    def test_picks_int8_when_both_present(self):
        with tempfile.TemporaryDirectory(prefix="emb-int8-") as tmp_str:
            tmp = Path(tmp_str)
            bundle = _make_bundle_dir(tmp, include_int8=True)

            session_calls = []

            def _fake_session(path, sess_options=None, providers=None):
                session_calls.append(path)
                s = mock.MagicMock()
                s.get_inputs.return_value = []
                return s

            with mock.patch("onnxruntime.InferenceSession", side_effect=_fake_session), \
                 mock.patch("tokenizers.Tokenizer.from_file", return_value=mock.MagicMock()):
                from daecore.inference import lora_embedder
                mod = importlib.reload(lora_embedder)
                emb = mod.LoraOnnxEmbedder(onnx_dir=bundle)

            self.assertEqual(len(session_calls), 1)
            self.assertIn("model_int8.onnx", session_calls[0])
            self.assertNotIn("model.onnx", session_calls[0].replace("model_int8.onnx", ""))
            self.assertEqual(emb.weights_path, str(bundle / "model_int8.onnx"))
            # The session must be LockedSession-wrapped so concurrent run() is
            # serialized for non-concurrent-safe providers (DirectML).
            self.assertIsInstance(emb.session, LockedSession)

    def test_falls_back_to_fp32_when_int8_absent(self):
        with tempfile.TemporaryDirectory(prefix="emb-fp32-") as tmp_str:
            tmp = Path(tmp_str)
            bundle = _make_bundle_dir(tmp, include_int8=False)

            session_calls = []

            def _fake_session(path, sess_options=None, providers=None):
                session_calls.append(path)
                s = mock.MagicMock()
                s.get_inputs.return_value = []
                return s

            with mock.patch("onnxruntime.InferenceSession", side_effect=_fake_session), \
                 mock.patch("tokenizers.Tokenizer.from_file", return_value=mock.MagicMock()):
                from daecore.inference import lora_embedder
                mod = importlib.reload(lora_embedder)
                emb = mod.LoraOnnxEmbedder(onnx_dir=bundle)

            self.assertEqual(len(session_calls), 1)
            self.assertIn("model.onnx", session_calls[0])
            self.assertEqual(emb.weights_path, str(bundle / "model.onnx"))
            self.assertIsInstance(emb.session, LockedSession)


if __name__ == "__main__":
    unittest.main()
