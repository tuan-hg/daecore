"""Unit tests for the terminal confirm + panel primitives."""
from __future__ import annotations

import io
import os
import re
import sys
import time

import pytest

from daecore import term
from daecore.storage.index.schema import SCHEMA_VERSION
from daecore.term import live_region
from tests.term.shape import terminal_screen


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
        # B′ register: settled success carries no glyph; elapsed follows the
        # operation ('-' for '·' on a plain stream), then the reason joins
        # with an em-dash ('--').
        assert text == "    did a thing - 1.2s -- note\n"

    def test_step_skip_glyph(self):
        out = io.StringIO()
        term.step("skip", "deferred", detail="--no-refresh", stream=out)
        assert "- deferred" in out.getvalue()  # ‒ -> '-'

    def test_summary_footer(self):
        out = io.StringIO()
        term.summary("done", elapsed="3.2s", stream=out)
        text = out.getvalue()
        assert "done" in text and "3.2s" in text

    def test_summary_attention_footer_is_not_rendered_as_failure(self):
        out = io.StringIO()
        term.summary("1 area needs attention", elapsed="0.3s", ok=None, stream=out)
        text = out.getvalue()
        assert "! 1 area needs attention" in text
        assert "x 1 area needs attention" not in text

    def test_panel_is_borderless_flat_block(self):
        out = io.StringIO()
        index_version = f"v{SCHEMA_VERSION}"
        term.panel("ctx", [("version", "0.1.0"), ("index", index_version)], stream=out)
        text = out.getvalue()
        assert "ctx" in text and f"  {'version':<17}  0.1.0" in text
        assert f"  {'index':<17}  {index_version}" in text
        for ch in "╭╮╰╯│+|":  # no border chars on any tier
            assert ch not in text


class TestLifecycleFlow:
    class _TTY(io.StringIO):
        encoding = "utf-8"

        def isatty(self):
            return True

    class _AsciiTTY(io.StringIO):
        encoding = "cp1252"

        def isatty(self):
            return True

    def test_unicode_tty_keeps_receipts_and_colours_only_the_verdict(self, monkeypatch):
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("FORCE_COLOR", "1")
        out = self._TTY()

        with term.lifecycle("daecore setup", stream=out) as flow:
            flow.stage("resolved", "Resolved plan", detail="6 actions")
            flow.stage("approval", "Approval", detail="interactive yes")
            flow.stage("apply", "Apply", detail="host config + workspace")
            flow.finish("ready", detail="MCP health verified")

        text = out.getvalue()
        visible = terminal_screen(text)
        assert "\r\x1b[2K" in text
        # Routine stages ("Resolved plan", "Apply") leave no row behind.
        assert visible[:2] == ["daecore setup", "  · Approval — interactive yes"]
        assert re.fullmatch(r"✓ Ready · [\d.]+s", visible[2])
        assert visible[3:] == ["  MCP health verified"]
        coloured = re.findall(r"\x1b\[[0-9;]*3[0-7]m(.*?)\x1b\[0m", text)
        assert coloured == ["✓", "Ready"]

    def test_ascii_tty_has_a_safe_fallback(self, monkeypatch):
        monkeypatch.setenv("COLUMNS", "80")
        monkeypatch.setenv("NO_COLOR", "1")
        monkeypatch.setattr(time, "monotonic", lambda: 100.0)
        out = self._AsciiTTY()

        with term.lifecycle("uninstall", stream=out) as flow:
            flow.stage("preflight", "Preflight", detail="safe")
            flow.finish("complete")

        text = out.getvalue()
        # Without animation a step that runs past its first second gets one line;
        # the suite's loader has no hold, so this step's line shows.
        assert text.splitlines() == ["uninstall", "    Preflight... -- safe", "", "+ Complete - 0.0s"]
        text.encode("ascii")

    def test_pipe_is_append_only_and_chrome_light(self, monkeypatch):
        monkeypatch.setattr(time, "monotonic", lambda: 100.0)
        out = io.StringIO()

        with term.lifecycle("install", stream=out) as flow:
            flow.stage("resolved", "Resolved plan", detail="6 actions")
            flow.finish("partial", detail="warm skipped")

        assert out.getvalue().splitlines() == [
            "install",
            "",
            "! Needs attention - 0.0s",
            "  Warm skipped",
        ]
        assert "\x1b[" not in out.getvalue()
        assert "\r" not in out.getvalue()

    @pytest.mark.skipif(os.name != 'nt', reason='only a Windows console can vanish under a completed command; elsewhere the error is real')
    def test_lifecycle_final_flush_cannot_replace_the_command_result(self, monkeypatch):
        """A broken terminal at close must not turn completed work into a crash."""

        class FinalFlushFails(io.StringIO):
            def __init__(self):
                super().__init__()
                self.flushes = 0

            def flush(self):
                self.flushes += 1
                if self.flushes > 1:
                    raise OSError(22, "Invalid argument")

        monkeypatch.setattr(time, "monotonic", lambda: 100.0)
        out = FinalFlushFails()

        with monkeypatch.context() as context:
            context.setattr(sys, "stdout", out)
            with term.lifecycle("update") as flow:
                flow.finish("complete", detail="Daecore is updated")

        assert flow.finished is True
        assert out.getvalue().endswith("+ Complete - 0.0s\n  Daecore is updated\n")

    @pytest.mark.skipif(os.name != 'nt', reason='only a Windows console can vanish under a completed command; elsewhere the error is real')
    def test_static_render_final_flush_cannot_replace_the_command_result(self, monkeypatch):
        class FlushFails(io.StringIO):
            def flush(self):
                raise OSError(22, "Invalid argument")

        out = FlushFails()

        with monkeypatch.context() as context:
            context.setattr(sys, "stdout", out)
            term.block("diagnosis complete")

        assert out.getvalue() == "diagnosis complete\n"

    def test_redirected_output_failure_is_not_hidden(self):
        class FlushFails(io.StringIO):
            def flush(self):
                raise OSError(22, "Invalid argument")

        with pytest.raises(OSError, match="Invalid argument"):
            term.block("diagnosis complete", stream=FlushFails())

    def test_context_without_finish_closes_as_interrupted(self, monkeypatch):
        monkeypatch.setenv("COLUMNS", "80")
        monkeypatch.setenv("NO_COLOR", "1")
        monkeypatch.setattr(time, "monotonic", lambda: 100.0)
        out = self._TTY()

        with term.lifecycle("install", stream=out):
            pass

        assert out.getvalue().splitlines()[-1] == "‒ Cancelled · 0.0s"

    def test_keyboard_interrupt_closes_as_interrupted(self, monkeypatch):
        monkeypatch.setenv("COLUMNS", "80")
        monkeypatch.setenv("NO_COLOR", "1")
        monkeypatch.setattr(time, "monotonic", lambda: 100.0)
        out = self._TTY()

        with pytest.raises(KeyboardInterrupt):
            with term.lifecycle("install", stream=out):
                raise KeyboardInterrupt

        assert out.getvalue().splitlines()[-1] == "‒ Cancelled · 0.0s"

    def test_narrow_tty_wraps_the_verdict_note_without_losing_words(self, monkeypatch):
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("FORCE_COLOR", "1")
        monkeypatch.setenv("COLUMNS", "32")
        out = self._TTY()

        with term.lifecycle("install", stream=out) as flow:
            flow.stage(
                "resolved",
                "Resolved plan",
                detail="host wiring, native memory, workspace indexing, daemon readiness",
            )
            flow.finish(
                "ready",
                detail=(
                    "MCP verified, host wiring current, and workspace index "
                    "ready for every selected agent"
                ),
            )

        lines = terminal_screen(out.getvalue())
        assert all(len(line) <= 32 for line in lines)
        assert lines[0] == "install" and lines[1].startswith("✓ Ready · ")
        assert len(lines) > 4 and all(line.startswith("  ") for line in lines[2:])
        assert " ".join(line.strip() for line in lines[2:]) == (
            "MCP verified, host wiring current, and workspace index ready for every selected agent"
        )

    def test_terminal_verdict_reports_deterministic_elapsed_time(self, monkeypatch):
        monkeypatch.setenv("COLUMNS", "80")
        monkeypatch.setenv("NO_COLOR", "1")
        clock = [100.0]
        monkeypatch.setattr(time, "monotonic", lambda: clock[0])
        out = self._TTY()

        with term.lifecycle("install", stream=out) as flow:
            clock[0] = 102.5
            flow.finish("ready")

        assert out.getvalue().splitlines()[-1] == "✓ Ready · 2.5s"

    def test_failure_close_is_red(self, monkeypatch):
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("FORCE_COLOR", "1")
        out = self._TTY()

        with term.lifecycle("install", stream=out) as flow:
            flow.stage("verify", "Verify readiness")
            flow.finish("failed", detail="MCP health failed")

        plain = term.ANSI_RE.sub('', out.getvalue())
        assert re.search(r"\n✗ Failed · [\d.]+s\n  MCP health failed\n$", plain)
        assert re.findall(r"\x1b\[1;31m(.*?)\x1b\[0m", out.getvalue()) == ["✗", "Failed"]

    def test_inherited_child_output_suspends_and_redraws_active_row(self, monkeypatch):
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("FORCE_COLOR", "1")
        out = self._TTY()

        with term.lifecycle("install", stream=out) as flow:
            flow.stage("apply", "Apply approved plan")
            with term.suspend_live_output(stream=out):
                out.write("child process output\n")
            flow.finish("complete")

        visible = '\n'.join(terminal_screen(out.getvalue()))
        assert "child process output" in visible
        assert "Apply approved plan" not in visible
        assert "✓" in visible

    def test_stderr_prompt_output_suspends_stdout_flow_on_shared_console(
        self, monkeypatch,
    ):
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("FORCE_COLOR", "1")
        shared: list[str] = []

        class SharedTTY:
            encoding = 'utf-8'

            def isatty(self):
                return True

            def write(self, value):
                shared.append(value)

            def flush(self):
                return None

        stdout = SharedTTY()
        stderr = SharedTTY()
        monkeypatch.setattr(sys, 'stdout', stdout)
        monkeypatch.setattr(sys, 'stderr', stderr)

        with term.lifecycle('setup', stream=stdout) as flow:
            flow.stage('approval', 'Approval')
            term.step('fail', 'prompt refused', stream=stderr)
            flow.finish('failed')

        raw = ''.join(shared)
        assert '\r\x1b[2K' in raw
        rows = re.split(r'[\r\n]', term.ANSI_RE.sub('', raw))
        assert not any('Approval' in row and 'prompt refused' in row for row in rows)
        assert raw.count('Approval') >= 2

    def test_prompt_suite_suspends_and_restores_shared_console_flow(
        self, monkeypatch,
    ):
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("FORCE_COLOR", "1")
        shared: list[str] = []

        class SharedTTY:
            encoding = "utf-8"

            def isatty(self):
                return True

            def write(self, value):
                shared.append(value)

            def flush(self):
                return None

        stdout = SharedTTY()
        stderr = SharedTTY()
        monkeypatch.setattr(sys, 'stdout', stdout)
        monkeypatch.setattr(sys, 'stderr', stderr)

        def answer(value):
            def read():
                shared.append(value + "\n")
                return value

            return read

        with term.lifecycle("setup", stream=stdout) as flow:
            flow.stage("approval", "Approval")
            assert term.ask(
                "workspace?",
                stream=stderr,
                input_fn=answer("repo"),
            ) == "repo"
            assert term.choose(
                "host?",
                ["claude", "codex"],
                stream=stderr,
                input_fn=answer("2"),
            ) == "codex"
            assert term.typed_confirm(
                "purge?",
                "PURGE",
                stream=stderr,
                input_fn=answer("PURGE"),
            )
            flow.finish("complete")

        raw = "".join(shared)
        plain = term.ANSI_RE.sub("", raw)
        assert raw.count("\r\x1b[2K") >= 3
        assert raw.count("Approval") >= 4
        assert "Approvalworkspace?" not in plain
        assert "Approvalhost?" not in plain
        assert "Approvalpurge?" not in plain

    def test_lifecycle_preserves_stdio_for_nested_progress(self, monkeypatch):
        """A live lifecycle must not let Rich replace process-wide stdio.

        Indexing constructs its progress bar from ``sys.stderr`` after the
        outer lifecycle row has started.  If Rich has replaced stderr with a
        ``FileProxy``, the bar loses its UTF-8 capability and every carriage-
        return frame is appended to the lifecycle console as a new row.
        """
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("FORCE_COLOR", "1")
        monkeypatch.setenv("COLUMNS", "90")
        shared: list[str] = []

        class SharedTTY:
            encoding = "utf-8"

            def isatty(self):
                return True

            def write(self, value):
                shared.append(value)
                return len(value)

            def flush(self):
                return None

        stdout = SharedTTY()
        stderr = SharedTTY()
        monkeypatch.setattr(sys, "stdout", stdout)
        monkeypatch.setattr(sys, "stderr", stderr)

        with term.lifecycle("daecore refresh", stream=sys.stdout) as flow:
            flow.stage("apply", "Build and publish index generation")
            assert sys.stdout is stdout
            assert sys.stderr is stderr
            with term.Progress(
                "  ingesting", 100, stream=sys.stderr,
            ) as progress:
                for done in (0, 2, 5, 7, 8, 10, 11, 12):
                    progress.update(done)
            flow.finish("ready")

        raw = "".join(shared)
        visible = terminal_screen(raw)
        assert "[........................]" not in raw
        assert all("ingesting" not in row for row in visible)
        assert visible[0] == "daecore refresh"
        assert visible[-1].startswith("✓ Ready")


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
    def test_captured_task_prints_only_its_settled_row(self):
        out = io.StringIO()
        with term.task("loading thing", stream=out) as t:
            t.stop("ok", detail="ready")
        text = out.getvalue()
        # One quiet settled row: no announce line in a log and no ok-glyph.
        assert re.fullmatch(r"    loading thing - \d+\.\ds -- ready\n", text), text

    def test_no_live_region_off_tty(self):
        # Off a TTY there must be no live region (no hang, no repaint spam).
        out = io.StringIO()
        with term.task("x", stream=out):
            assert not live_region._LIVE_RENDERERS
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
        # Exactly ONE settled result row; captured output has no announce line.
        assert len([ln for ln in out.getvalue().splitlines() if ln.strip()]) == 1


class TestCopyHelpers:
    def test_count_uses_separators_and_plurals(self):
        assert term.count(1, "chunk") == "1 chunk"
        assert term.count(4753, "chunk") == "4,753 chunks"
        assert term.count(2, "memory", "memories") == "2 memories"

    @pytest.mark.parametrize(("size", "text"), [
        (None, "0 B"), (1023, "1023 B"), (1024, "1 KiB"), ((1 << 20) - 1, "1 MiB"),
        (340 << 20, "340 MiB"), ((1 << 30) - 1, "1.0 GiB"), (3 << 29, "1.5 GiB"),
    ])
    def test_format_bytes_picks_the_unit_after_rounding(self, size, text):
        assert term.format_bytes(size) == text

    def test_reason_keeps_the_message_and_never_the_class_name(self):
        assert term.reason(ValueError("bad  input\nhere")) == "bad input here"
        assert term.reason(KeyError()) == "no further detail was reported"

    def test_error_kind_names_a_content_free_cause(self):
        import sqlite3

        assert term.error_kind(KeyboardInterrupt()) == "interrupted"
        assert term.error_kind(sqlite3.OperationalError("private text")) == "database error"
        assert term.error_kind(ConnectionRefusedError()) == "connection refused"
        assert term.error_kind(ValueError("private text")) == "unexpected error"

    def test_error_kind_names_native_driver_errors_without_importing_them(self):
        # Stand-ins carry the modules the encrypted-store driver and ONNX
        # Runtime define their errors in; neither derives from a stdlib type.
        driver = type("OperationalError", (Exception,), {"__module__": "daecore_core.sqlcipher.dbapi2"})
        runtime = type("Fail", (Exception,), {"__module__": "onnxruntime.capi.onnxruntime_pybind11_state"})
        assert term.error_kind(driver("private text")) == "database error"
        assert term.error_kind(runtime("CUDA failure 2: out of memory")) == "model runtime error"
