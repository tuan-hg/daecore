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
    """render_panel folded into panel: one flat titled block, stderr default kept."""

    def test_renders_flat_titled_block_with_aligned_rows(self):
        out = io.StringIO()
        term.render_panel("Title", [("a", "1"), ("bb", "22")], stream=out)
        text = out.getvalue()
        # Borderless flat block: title line, then right-aligned dim labels.
        assert text.splitlines() == ["", "Title", "   a  1", "  bb  22"]
        assert "\x1b[" not in text   # no escapes on a captured stream

    def test_empty_rows_still_render_title(self):
        out = io.StringIO()
        term.render_panel("Hello", [], stream=out)
        assert out.getvalue().splitlines() == ["", "Hello"]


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

    def test_step_ok_is_quiet_with_reason_and_elapsed(self):
        out = io.StringIO()
        term.step("ok", "did a thing", detail="note", elapsed="1.2s", stream=out)
        text = out.getvalue()
        # B′ register: settled success carries no glyph; the reason joins
        # with an em-dash ('--' on a plain stream); elapsed sits at the edge.
        assert "+ did a thing" not in text
        assert "did a thing -- note" in text
        assert text.rstrip().endswith("1.2s")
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

    def test_panel_is_borderless_flat_block(self):
        out = io.StringIO()
        term.panel("ctx", [("version", "0.1.0"), ("index", "v13.1")], stream=out)
        text = out.getvalue()
        assert "ctx" in text and "version  0.1.0" in text and "index  v13.1" in text
        for ch in "╭╮╰╯│+|":  # no border chars on any tier
            assert ch not in text


class TestReport:
    def test_details_align_to_one_column_off_tty(self):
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
        value_col = max(len(r[1]) for r in rows) + 6  # padded labels + two-space gutter
        for ln, (_, _, val) in zip(lines, rows, strict=True):
            assert ln[value_col:].startswith(val)  # detail sits at the fixed column
        # Checklist shape: every row keeps its status glyph (state IS the data).
        assert "+ python" in text and "! source-quality" in text
        assert "·" not in text and ". " not in text  # dot leaders retired
        assert "\x1b[" not in text  # no ANSI off a non-tty stream

    def test_empty_detail_renders_bare_row(self):
        out = io.StringIO()
        term.report([("ok", "setup", "")], stream=out)
        line = out.getvalue().strip()
        assert line == "+ setup"  # bare mark + label, nothing else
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
        assert lines[0].startswith("  ✓ lbl  alpha")  # label, gutter, first chunk
        value_col = len("lbl") + 6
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
        assert "loading thing -- ready" in text  # the quiet B′ result line
        assert "+ loading thing" not in text  # no ok-glyph on settled success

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
        # Exactly two lines total: the announce and ONE settled result line.
        assert len([ln for ln in out.getvalue().splitlines() if ln.strip()]) == 2
