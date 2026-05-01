"""daecore.training.lora — output-dir safety guards.

`_export_onnx` calls `shutil.rmtree` / `unlink` on every child of the
user-supplied output directory. Without a guard, a misclick on
`--output ~` or `--output .` would destroy unrelated content. The
guard tested here refuses obviously-wrong roots and, for any populated
directory, requires a `.daecore-train-output` sentinel marker.

These tests don't import the training pipeline itself (which pulls
peft / transformers / etc.) — they exercise the pure-stdlib guard.
"""
import tempfile
import unittest
from pathlib import Path

from daecore.training.lora import (
    _OUTPUT_SENTINEL_NAME,
    UnsafeOutputDirError,
    _validate_output_dir_is_safe,
)


class OutputDirSafetyTests(unittest.TestCase):

    def test_fresh_dir_passes(self):
        # Empty (or non-existent) dirs are always safe — nothing to wipe.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'fresh-output'
            _validate_output_dir_is_safe(target)
            target.mkdir()
            _validate_output_dir_is_safe(target)

    def test_populated_dir_without_sentinel_raises(self):
        # The whole point of the guard.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'has-stuff'
            target.mkdir()
            (target / 'precious.bin').write_bytes(b'do not delete')
            with self.assertRaises(UnsafeOutputDirError):
                _validate_output_dir_is_safe(target)
            # The precious file is still there.
            self.assertTrue((target / 'precious.bin').exists())

    def test_populated_dir_with_sentinel_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / 'daecore-output'
            target.mkdir()
            (target / 'old-model.onnx').write_bytes(b'stale')
            (target / _OUTPUT_SENTINEL_NAME).touch()
            # Sentinel present → the dir is owned by `daecore train`.
            _validate_output_dir_is_safe(target)

    def test_home_dir_rejected(self):
        with self.assertRaises(UnsafeOutputDirError):
            _validate_output_dir_is_safe(Path.home())

    def test_cwd_rejected(self):
        with self.assertRaises(UnsafeOutputDirError):
            _validate_output_dir_is_safe(Path.cwd())

    def test_filesystem_root_rejected(self):
        # On Windows this is the drive root (e.g. C:\); on POSIX it's /.
        root = Path(Path.cwd().anchor) if Path.cwd().anchor else Path('/')
        with self.assertRaises(UnsafeOutputDirError):
            _validate_output_dir_is_safe(root)


if __name__ == '__main__':
    unittest.main()
