"""Plain CLI data output retains its stream and JSON contracts."""
import io
import json

from daecore.cli import data


def test_emit_writes_plain_text_with_print_compatible_controls():
    stream = io.StringIO()
    data.emit("record", stream=stream, end="")
    assert stream.getvalue() == "record"


def test_emit_defaults_to_stdout(capsys):
    data.emit("record")
    captured = capsys.readouterr()
    assert captured.out == "record\n"
    assert captured.err == ""


def test_emit_json_uses_stable_pretty_shape(capsys):
    data.emit_json({"z": 1, "a": 2})
    assert json.loads(capsys.readouterr().out) == {"a": 2, "z": 1}
