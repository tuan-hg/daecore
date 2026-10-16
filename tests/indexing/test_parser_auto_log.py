from pathlib import Path

from daecore.parsers import auto, builtin
from tests.indexing.test_parser_auto import _strip_parser_trace


def test_log_extension_is_plaintext(tmp_path: Path) -> None:
    path = tmp_path / "timing.log"
    content = "elapsed: 2.4s"
    path.write_text(content, encoding="utf-8")

    assert auto.detect_shape(path, content).shape == "plaintext_blocks"


def test_log_dispatch_matches_plaintext_parser(tmp_path: Path) -> None:
    path = tmp_path / "benchmark.log"
    path.write_text(
        "The benchmark completed with stable throughput and no errors.\n",
        encoding="utf-8",
    )

    via_auto = auto.parse_auto_outcome(path, "results", {}, tmp_path).chunks
    direct = builtin.parse_plaintext_blocks(path, "results", {}, tmp_path)

    assert _strip_parser_trace(via_auto) == direct
