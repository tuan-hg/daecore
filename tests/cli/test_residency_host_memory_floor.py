"""The processor-only host-memory floor means different things either side of
the offline fence, and only one of them is final.

A live build measures host memory with the daemon resident. Rerunning escalates
into exclusive maintenance, which stops the daemon and re-probes with
``refresh=True`` — so a live floor is not a dead end, and "requires exclusive
maintenance; fix: daecore refresh" is the true remedy there. The offline handler
runs after that re-measurement, with the daemon already stopped and nothing left
to free. Sending its refusal through the live wording produced a loop a live
journey reproduced: refresh escalated itself to offline, failed on the identical
reason, and printed "fix: daecore refresh" again.

Fault model: drop the rule check in ``host_memory_floor_refusal`` and the
offline handler regains the bare rerun hint; extend the check back to the live
surfaces and they start refusing a fence that would have cleared the floor.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes
from daecore.cli.common import host_memory_floor_refusal
from daecore.inference import residency
from daecore.inference.accelerator import MemorySnapshot

# The final processor-only floor is the reduced-batch working set plus the
# unchanged reserve.  A host above this point takes the constrained rung;
# below it the offline refusal remains final.
_FLOOR_AVAILABLE_MB = 3800.0
_EXPECTED_SHORTFALL_MB = (
    residency.CPU_EMBEDDER_CONSTRAINED_WORKING_MB
    + residency.DEFAULT_RAM_RESERVE_MB
    - _FLOOR_AVAILABLE_MB
)


def _decide(*, embedder_target, ram_available_mb, vram_free_mb=None):
    snapshot = MemorySnapshot(
        vram_total_mb=4096.0,
        vram_free_mb=vram_free_mb,
        vram_source="test",
        ram_total_mb=16384.0,
        ram_available_mb=ram_available_mb,
        ram_source="test",
    )
    return residency.decide(
        residency.BuildClass.FULL,
        snapshot,
        vram_reserve_mb=residency.DEFAULT_VRAM_RESERVE_MB,
        ram_reserve_mb=residency.DEFAULT_RAM_RESERVE_MB,
        profile=None,
        override=None,
        embedder_target=embedder_target,
    )


def _floor_decision(ram_available_mb=_FLOOR_AVAILABLE_MB):
    decision = _decide(embedder_target="cpu", ram_available_mb=ram_available_mb)
    assert decision.rule == residency.HOST_MEMORY_FLOOR_RULE
    return decision


def _ram_escalated_offline_decision(ram_available_mb=3072.0):
    # An accelerator-target build with room in VRAM but host RAM below
    # even the smallest live rung's need: the RAM leg walks the whole
    # ladder down to offline. The same floor as the processor-only rule,
    # reached from the other ladder.
    decision = _decide(
        embedder_target='accelerator',
        ram_available_mb=ram_available_mb,
        vram_free_mb=4096.0,
    )
    assert decision.mode is residency.ResidencyMode.OFFLINE_REQUIRED
    assert decision.rule == 'ram-escalation-offline'
    return decision


def _routable_decision():
    # No free accelerator memory to hold a model: an escalation that exclusive
    # maintenance completes for a reason unrelated to host RAM.
    decision = _decide(
        embedder_target="accelerator", ram_available_mb=8192.0, vram_free_mb=128.0,
    )
    assert decision.mode is residency.ResidencyMode.OFFLINE_REQUIRED
    assert decision.rule != residency.HOST_MEMORY_FLOOR_RULE
    return decision


class TestShortfall:
    def test_the_floor_reports_what_is_missing(self):
        assert (
            residency.host_memory_shortfall_mb(_floor_decision())
            == pytest.approx(_EXPECTED_SHORTFALL_MB)
        )

    def test_the_accelerator_ram_floor_reports_its_own_need(self):
        # The missing amount is measured against the smallest live rung
        # this build could have used, not the processor-only embedder's
        # working set -- quoting the larger figure would demand memory
        # the build never needed.
        rung_need = max(
            residency.EMBEDDER_WORKING_MB, residency.CLASSIFIER_WORKING_MB,
        )
        assert residency.host_memory_shortfall_mb(
            _ram_escalated_offline_decision()
        ) == pytest.approx(
            rung_need + residency.DEFAULT_RAM_RESERVE_MB - 3072.0
        )

    def test_a_routable_escalation_reports_no_shortfall(self):
        assert residency.host_memory_shortfall_mb(_routable_decision()) is None

    def test_unmeasured_host_memory_reports_no_number(self):
        # The decider still floors an unmeasurable host; it just cannot say by
        # how much, and a shortfall nobody can quantify is not shown.
        assert residency.host_memory_shortfall_mb(_floor_decision(None)) is None

    def test_the_reason_claims_no_remedy_of_its_own(self):
        # Every caller surfaces this sentence verbatim, from both sides of the
        # fence, where the remedy differs. It used to say "the build is
        # deferred", which was true of neither side.
        reason = _floor_decision().reason
        assert reason == "Host memory is below what a processor-only build needs."


class TestRefusalRendering:
    def test_a_routable_escalation_is_left_alone(self):
        assert host_memory_floor_refusal(
            residency.ResidencyEscalationRequired(_routable_decision()),
            subject="refresh",
        ) is None

    def test_a_non_residency_error_is_left_alone(self):
        assert host_memory_floor_refusal(RuntimeError("disk"), subject="refresh") is None

    def test_an_unmeasurable_host_is_still_refused_as_a_floor(self):
        # Being unable to state the shortfall does not make the refusal
        # routable; without this the case the change exists for falls back to
        # the wording that loops.
        refusal = host_memory_floor_refusal(
            residency.ResidencyEscalationRequired(_floor_decision(None)),
            subject='refresh',
        )
        assert refusal is not None
        assert 'MB more must be free' not in refusal.detail
        assert refusal.fix.startswith('free host memory')

    def test_the_accelerator_ram_floor_is_refused_the_same_way(self):
        # Both host-RAM floors loop identically under the rerun hint, so
        # both get the precondition instead.
        refusal = host_memory_floor_refusal(
            residency.ResidencyEscalationRequired(
                _ram_escalated_offline_decision()
            ),
            subject='refresh',
        )
        assert refusal is not None
        assert 'MB more must be free' in refusal.detail
        assert refusal.fix.startswith('free host memory')

    def test_the_floor_names_the_precondition_not_the_command(self):
        refusal = host_memory_floor_refusal(
            residency.ResidencyEscalationRequired(_floor_decision()),
            subject="refresh",
        )
        assert refusal.title == "refresh cannot run on this host right now"
        assert "296 MB more must be free" in refusal.detail
        assert "maintenance" not in refusal.detail
        # Still names the command, but only behind the thing that has to change.
        assert refusal.fix.startswith("free host memory")
        assert refusal.fix != "daecore refresh"

    def test_a_host_at_the_reduced_batch_floor_is_admitted(self):
        decision = _decide(
            embedder_target="cpu",
            ram_available_mb=(
                residency.CPU_EMBEDDER_CONSTRAINED_WORKING_MB
                + residency.DEFAULT_RAM_RESERVE_MB
            ),
        )

        assert decision.mode is residency.ResidencyMode.SEQUENTIAL
        assert decision.rule == residency.CPU_CONSTRAINED_RULE


class TestRefreshSurfaces:
    @pytest.mark.parametrize(
        'decide',
        [_routable_decision, _floor_decision, _ram_escalated_offline_decision],
    )
    def test_a_live_refusal_always_points_at_the_fence(self, decide, capsys):
        # Including at the floor: the fence stops the daemon and re-probes, so
        # the rerun measures a host this refusal could not.
        from daecore.cli.retrieval_commands import refresh

        rc = refresh._refuse_live_residency_escalation(
            residency.ResidencyEscalationRequired(decide()),
        )

        err = capsys.readouterr().err
        assert rc == exit_codes.FAILED
        assert "refresh requires exclusive maintenance" in err
        assert "fix: daecore refresh" in err

    @pytest.mark.parametrize(
        'floored', [_floor_decision, _ram_escalated_offline_decision],
    )
    def test_the_offline_surface_has_nowhere_left_to_send_the_operator(
        self, floored, monkeypatch, capsys,
    ):
        # This scope runs after the fence re-measured a host with its daemon
        # stopped, so repeating the command returns the identical refusal.
        from daecore.cli.retrieval_commands import refresh
        from daecore.operations import runtime as operations_runtime

        def _refuse(*_args, **_kwargs):
            raise residency.ResidencyEscalationRequired(floored())

        monkeypatch.setattr(operations_runtime, 'domain_operation_scope', _refuse)

        rc = refresh._cmd_refresh_offline(
            SimpleNamespace(),
            SimpleNamespace(),
            _routable_decision(),
            reembed_only=False,
        )

        err = capsys.readouterr().err
        assert rc == exit_codes.FAILED
        assert 'refresh cannot run on this host right now' in err
        assert 'fix: free host memory' in err
        # Exactly one next action, and it is not the one that loops.
        assert err.count('fix: ') == 1
        assert 'Traceback' not in err

    def test_the_offline_surface_still_enters_the_fence_for_a_floor(
        self, monkeypatch, capsys,
    ):
        # The pre-fence verdict measured a host the daemon was still resident
        # on. Refusing on it would skip the one re-measurement that can clear
        # the floor, and would strand an interrupted publication as well.
        from daecore.cli.retrieval_commands import refresh
        from daecore.operations import runtime as operations_runtime

        entered = []

        def _entering(*_args, **_kwargs):
            entered.append('scope')
            raise RuntimeError('the fence lease is held elsewhere')

        monkeypatch.setattr(operations_runtime, 'domain_operation_scope', _entering)

        rc = refresh._cmd_refresh_offline(
            SimpleNamespace(),
            SimpleNamespace(),
            _floor_decision(),
            reembed_only=False,
        )

        assert entered == ['scope']
        assert rc == exit_codes.FAILED
        assert 'offline refresh did not complete' in capsys.readouterr().err

    def test_a_generic_offline_failure_keeps_the_neutral_refusal(
        self, monkeypatch, capsys,
    ):
        from daecore.cli.retrieval_commands import refresh
        from daecore.operations import runtime as operations_runtime

        def _break(*_args, **_kwargs):
            raise RuntimeError('the index generation could not be published')

        monkeypatch.setattr(operations_runtime, 'domain_operation_scope', _break)

        rc = refresh._cmd_refresh_offline(
            SimpleNamespace(),
            SimpleNamespace(),
            _routable_decision(),
            reembed_only=False,
        )

        err = capsys.readouterr().err
        assert rc == exit_codes.FAILED
        assert 'offline refresh did not complete' in err
        assert 'fix: daecore refresh' in err


@pytest.mark.parametrize(
    'decide', [_floor_decision, _ram_escalated_offline_decision],
)
def test_the_floor_sentence_stays_free_of_telemetry_and_paths(decide):
    # The decision reason is surfaced verbatim by every caller, so it must stay
    # number-free and path-free; the shortfall is the caller's to add.
    reason = decide().reason
    assert not any(ch.isdigit() for ch in reason)
    assert sys.prefix not in reason
