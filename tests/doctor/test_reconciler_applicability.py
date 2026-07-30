"""Reconciler applicability for the doctor NOT_OBSERVING split.

The daemon wires live evidence suppliers into EncryptionReconciler and
EventSchemaReconciler at reconciler-loop startup, so those two are APPLICABLE:
a NOT_OBSERVING from either means the supplier wiring regressed, and doctor
must surface that blindness loud (ACTIVATION), never as SKIP. Only the two
stubs whose native capability has not shipped are typed inapplicable. An
unknown reconciler defaults to applicable so a genuinely blind monitor still
surfaces loud rather than silently routing to SKIP.
"""
from __future__ import annotations

from tests._server_test_helpers import _stub_deps

_stub_deps()

from daecore.doctor.checks import salience  # noqa: E402


def test_wired_encryption_reconciler_is_applicable():
    # The daemon wires the encrypted-store doctor battery as its supplier;
    # NOT_OBSERVING now means that wiring regressed — loud, never SKIP.
    assert salience._reconciler_applicable("EncryptionReconciler", object()) is True


def test_wired_event_schema_reconciler_is_applicable():
    assert salience._reconciler_applicable("EventSchemaReconciler", object()) is True


def test_not_yet_shipped_stubs_are_inapplicable():
    assert salience._reconciler_applicable("AnchorFreshnessReconciler", object()) is False
    # Retired ids fall back to the unknown-id default: loud, never SKIP.
    assert salience._reconciler_applicable("FeedbackConsumptionReconciler", object()) is True


def test_unknown_reconciler_defaults_applicable():
    # An unrecognised reconciler stays loud on NOT_OBSERVING — a genuinely blind
    # monitor must not silently route to SKIP.
    assert salience._reconciler_applicable("ChainIntegrityReconciler", object()) is True
