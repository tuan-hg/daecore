"""State-hermetic verification of an installed Daecore release artifact.

The source suite is pinned to the repository's ``src/`` tree and guards against
an installed package shadowing it. That is the right contract for source tests
and it is exactly why they cannot answer the questions this package exists for:
whether a non-editable wheel installs, whether the shipped bytes match the ones
custody attested to, what the installed system costs to operate, and how it
behaves when something goes wrong.

Modules:

* :mod:`~installation_verifier.sandbox` — the owned run root, the child
  environment allow-list, and cleanup that refuses an unsentinelled target;
* :mod:`~installation_verifier.receipt` — the single
  ``daecore.installation-verification.v1`` evidence contract;
* :mod:`~installation_verifier.equivalence` — exact source/wheel/source-archive/
  installed payload comparison;
* :mod:`~installation_verifier.profiles` — closed quick, update, and release
  obligation sets;
* :mod:`~installation_verifier.tooling` — pinned verifier pipx, a bounded
  digest-checked model transfer cache, and local failure diagnostics;
* :mod:`~installation_verifier.runner` — installed command execution and
  measurement; and
* :mod:`~installation_verifier.scenarios` — profile-owned behavioral flows.

This package builds nothing. ``scripts/build_release.py`` remains the only
release builder, and every artifact this package consumes arrives with the
custody manifest that binds it.
"""
