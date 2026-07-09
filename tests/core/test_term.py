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
    """render_panel folded into panel: one box shape, stderr default kept."""

    def test_renders_box_with_aligned_rows(self):
        out = io.StringIO()
        term.render_panel("Title", [("a", "1"), ("bb", "22")], stream=out)
        text = out.getvalue()
        assert "Title" in text
        assert "1" in text and "22" in text
        assert "a" in text and "bb" in text
        assert "+--" in text         # ASCII box borders on a plain stream
        for line in text.splitlines():
            assert line.startswith("+") or line.startswith("|")
        assert "\x1b[" not in text   # no escapes on a captured stream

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


class TestReport:
    def test_dot_leaders_align_value_column_off_tty(self):
        rows = [
            ("ok", "python", "3.12.5"),
            ("warn", "source-quality", "9 low-confidence shapes flagged"),
            ("ok", "keychain-unreachable-at-startup", "reachable"),
        ]
        out = io.StringIO()
        term.report(rows, stream=out)
        text = out.getvalue()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        assert len(lines) == 3  # off-tty: one un-wrapped line per row, no hanging indent
        value_col = max(len(r[1]) for r in rows) + 7  # leaders end at a fixed column
        for ln, (_, _, val) in zip(lines, rows, strict=True):
            assert ln[value_col:].startswith(val)  # value sits at the fixed column
            assert ln[value_col - 2] == "."  # a dot leader sits just before the value
        assert "+ python" in text and "! source-quality" in text
        assert "\x1b[" not in text  # no ANSI off a non-tty stream

    def test_empty_detail_renders_bare_no_leader(self):
        out = io.StringIO()
        term.report([("ok", "setup", "")], stream=out)
        line = out.getvalue().strip()
        assert line == "+ setup"  # bare mark + label, no leader
        assert "." not in line and "·" not in line

    def test_wraps_with_hanging_indent_on_tty(self, monkeypatch):
        monkeypatch.setenv("COLUMNS", "50")
        monkeypatch.setenv("NO_COLOR", "1")  # plain text, but still unicode + wrapped

        class _FakeTTY(io.StringIO):
            encoding = "utf-8"

            def isatty(self):
                return True

        out = _FakeTTY()
        detail = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"
        term.report([("ok", "lbl", detail)], stream=out)
        lines = out.getvalue().splitlines()
        assert len(lines) > 1  # the long value wrapped
        assert "·" in lines[0]  # dot leader on the first line
        value_col = len("lbl") + 7
        for cont in lines[1:]:
            # Continuation aligns under the value column, never under the label.
            assert cont.startswith(" " * value_col)
            assert cont[value_col] != " "


class TestTask:
    def test_non_tty_announces_then_renders_result(self):
        out = io.StringIO()
        with term.task("loading thing", stream=out) as t:
            t.stop("ok", detail="ready")
        text = out.getvalue()
        assert "loading thing ..." in text  # off-tty announcement; '…' -> '...' on a plain stream
        assert "+ loading thing" in text  # the result line
        assert "ready" in text

    def test_no_live_region_off_tty(self):
        # Off a TTY there must be no live region (no hang, no repaint spam).
        out = io.StringIO()
        with term.task("x", stream=out) as t:
            assert t._rich is None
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
