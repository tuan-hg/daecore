"""TPM opt-in health checks use the shared keystore snapshot."""

from tests.doctor.test_encstore_signals import (
    _EncstoreSignalsBase,
    _make_mint_tracking_resolver,
)


class TpmUnavailableAfterOptInTests(_EncstoreSignalsBase):
    """The TPM arm shares one ``create=False`` keystore probe.

    A read-only diagnostic may inspect the configured tier before a store
    exists, but it must never mint or seal key material as a side effect.
    """

    def test_storeless_probe_is_read_only_and_skips_for_a_strong_tier(self) -> None:
        """A store-less home still checks the configured tier without minting."""
        (self._home / '.tpm_opted_in').touch()
        # No store.enc anywhere under self._home.

        calls: list[dict] = []

        def tracking_fake(**kwargs):
            calls.append(kwargs)
            return self._healthy_verdict
        self._keystore.resolve_key = tracking_fake

        from daecore.doctor.checks.encryption import (
            _capture_keystore_snapshot,
            _tpm_unavailable_finding,
        )
        finding = _tpm_unavailable_finding(_capture_keystore_snapshot(None))

        self.assertEqual(finding.status, 'SKIP')
        self.assertEqual(len(calls), 1)
        self.assertIs(
            calls[0].get('create'), False,
            'the store-less tier probe must remain read-only',
        )
        self.assertFalse((self._home / '.keystore').exists())

    def test_never_mints_when_store_present_but_keystore_absent(self) -> None:
        """Marker + store.enc present, no keystore artifact -> probe must
        pass create=False and must not seal a fresh key.

        On the unfixed check (default create=True) this
        would hit the Windows DPAPI branch's first-call seal; the fake mints
        into <home>/.keystore/ whenever `create` is not explicitly False so
        the test pins the invariant without touching a real OS keychain."""
        (self._home / '.tpm_opted_in').touch()
        store_dir = self._home / 'projects' / 'default'
        store_dir.mkdir(parents=True, exist_ok=True)
        (store_dir / 'store.enc').write_bytes(b'')
        self.assertFalse((self._home / '.keystore').exists())

        calls: list[dict] = []
        self._keystore.resolve_key = _make_mint_tracking_resolver(
            self._home, calls,
            self._keystore.KeystoreVerdict(
                backend=self._keystore.KeystoreBackend.UNAVAILABLE, key=None,
                warning='synthetic: nothing provisioned yet',
            ),
        )

        from daecore.doctor.checks.encryption import (
            _capture_keystore_snapshot,
            _tpm_unavailable_finding,
        )
        finding = _tpm_unavailable_finding(_capture_keystore_snapshot(None))

        self.assertTrue(calls, 'resolve_key must still be probed once a store exists')
        self.assertIs(
            calls[0].get('create'), False,
            'tpm-unavailable-after-opt-in must probe with create=False (get-only)',
        )
        self.assertFalse(
            (self._home / '.keystore').exists(),
            'a read-only diagnostic must never mint/seal key material as a side effect',
        )
        self.assertIn(finding.status, ('SKIP', 'WARN'))
