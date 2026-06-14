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


class TestCapabilityDetection:
    def test_no_color_when_not_a_tty(self):
        # io.StringIO is not a TTY and has no utf encoding -> degraded tier.
        assert term.use_color(io.StringIO()) is False
        assert term.use_unicode(io.StringIO()) is False

    def test_no_color_env_forces_plain(self, monkeypatch):
        monkeypatch.setenv("NO_COLOR", "1")
        assert term.use_color(io.StringIO()) is False

    def test_force_color_env_overrides(self, monkeypatch):
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("FORCE_COLOR", "1")
        assert term.use_color(io.StringIO()) is True
        assert term.style("x", "red", stream=io.StringIO()) == "\x1b[31mx\x1b[0m"

    def test_style_is_plain_off_color(self):
        assert term.style("x", "red", stream=io.StringIO()) == "x"

    def test_glyph_falls_back_to_ascii(self):
        assert term.glyph("✓", io.StringIO()) == "+"
        assert term.arrow(io.StringIO()) == "->"


class TestStatusHelpers:
    def test_header_carries_title_and_subtitle_plainly(self):
        out = io.StringIO()
        term.header("daecore update", "incremental", stream=out)
        text = out.getvalue()
        assert "daecore update" in text and "incremental" in text
        assert "\x1b[" not in text  # no ANSI on a non-tty stream

    def test_step_marks_and_columns(self):
        out = io.StringIO()
        term.step("ok", "did a thing", detail="note", elapsed="1.2s", stream=out)
        text = out.getvalue()
        assert "+ did a thing" in text  # ✓ -> '+' on a plain stream
        assert "1.2s" in text and "note" in text
        assert "\x1b[" not in text

    def test_step_skip_glyph(self):
        out = io.StringIO()
        term.step("skip", "deferred", detail="--no-refresh", stream=out)
        assert "- deferred" in out.getvalue()  # ‒ -> '-'

    def test_summary_footer(self):
        out = io.StringIO()
        term.summary("done", elapsed="3.2s", stream=out)
        text = out.getvalue()
        assert "done" in text and "3.2s" in text

    def test_panel_rounded_box_degrades_to_ascii(self):
        out = io.StringIO()
        term.panel("ctx", [("version", "0.1.0"), ("index", "v13.1")], stream=out)
        text = out.getvalue()
        assert "ctx" in text and "version  0.1.0" in text and "index  v13.1" in text
        assert "+" in text  # rounded corners -> '+' on a plain stream


class TestTask:
    def test_non_tty_announces_then_renders_result(self):
        out = io.StringIO()
        with term.task("loading thing", stream=out) as t:
            t.stop("ok", detail="ready")
        text = out.getvalue()
        assert "loading thing ..." in text  # off-tty announcement; '…' -> '...' on a plain stream
        assert "+ loading thing" in text  # the result line
        assert "ready" in text

    def test_no_spinner_thread_off_tty(self):
        # Off a TTY there must be no animation thread (no hang, no \r spam).
        out = io.StringIO()
        with term.task("x", stream=out) as t:
            assert t._thread is None
        assert "\r" not in out.getvalue()

    def test_exception_renders_failure(self):
        out = io.StringIO()
        with pytest.raises(ValueError):
            with term.task("risky", stream=out):
                raise ValueError("boom")
        assert "x risky" in out.getvalue()  # ✗ -> 'x' fail line

    def test_stop_is_idempotent(self):
        out = io.StringIO()
        t = term.task("y", stream=out).__enter__()
        t.stop("ok")
        t.stop("ok")  # second call is a no-op
        assert out.getvalue().count("+ y") == 1
