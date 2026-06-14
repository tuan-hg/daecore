"""Unit tests for the terminal confirm + panel primitives."""
from __future__ import annotations

import io
import sys

import pytest

from daecore import term


class TestConfirm:
    def test_assume_yes_returns_true_without_prompting(self):
        out = io.StringIO()
        assert term.confirm("ok?", assume_yes=True, stream=out) is True
        assert out.getvalue() == ""

    def test_input_yes(self):
        assert term.confirm("ok?", stream=io.StringIO(), input_fn=lambda: "y") is True

    def test_input_yes_word(self):
        assert term.confirm("ok?", stream=io.StringIO(), input_fn=lambda: "YES") is True

    def test_input_no(self):
        assert term.confirm("ok?", stream=io.StringIO(), input_fn=lambda: "n") is False

    def test_empty_uses_default_false(self):
        assert term.confirm("ok?", stream=io.StringIO(), input_fn=lambda: "") is False

    def test_empty_uses_default_true(self):
        assert term.confirm(
            "ok?", default=True, stream=io.StringIO(), input_fn=lambda: ""
        ) is True

    def test_non_interactive_without_assume_yes_raises(self, monkeypatch):
        class _NoTTY:
            def isatty(self):
                return False

        monkeypatch.setattr(sys, "stdin", _NoTTY())
        with pytest.raises(RuntimeError):
            term.confirm("ok?", stream=io.StringIO())


class TestRenderPanel:
    def test_renders_box_with_aligned_rows(self):
        out = io.StringIO()
        term.render_panel("Title", [("a", "1"), ("bb", "22")], stream=out)
        text = out.getvalue()
        assert "Title" in text
        assert "a : 1" in text       # right-aligned label, substring of " a : 1"
        assert "bb : 22" in text
        assert "+--" in text         # box borders present
        for line in text.splitlines():
            assert line.startswith("+") or line.startswith("|")

    def test_empty_rows_still_boxes_title(self):
        out = io.StringIO()
        term.render_panel("Hello", [], stream=out)
        text = out.getvalue()
        assert "Hello" in text
        assert text.count("+") >= 4  # at least two full border bars
