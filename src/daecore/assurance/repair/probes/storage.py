"""Plaintext-residue repair probe."""
from __future__ import annotations

from pathlib import Path

from daecore.assurance.repair.probes.findings import ProbeFinding
from daecore.paths import home


def _encrypted_store_presence(_config=None) -> tuple[str, str | None]:
    """Return a non-provisioning census of canonical encrypted stores."""
    try:
        from daecore.paths import memory_store_dirs

        present = any(
            (directory / "store.enc").is_file()
            for directory in memory_store_dirs(home())
        )
    except OSError as exc:
        return "error", f"{type(exc).__name__}: {exc}"
    return ("present", None) if present else ("absent", None)


def _plaintext_wal_residues(_config) -> list[Path]:
    from daecore.storage.integrity import plaintext_wal_residue_paths

    return list(plaintext_wal_residue_paths(home()))


def _plaintext_auxiliary_residues(_config) -> list[Path]:
    from daecore.storage.integrity import plaintext_auxiliary_residue_paths

    return list(plaintext_auxiliary_residue_paths(home()))


def _plaintext_index_residues(config) -> list[Path]:
    from daecore.storage.integrity import plaintext_index_residue_paths

    return list(plaintext_index_residue_paths(config))


def _serving_index_memory_probe(config) -> tuple[str, str | None]:
    """Lazy adapter shared by the probe and its repair verifier."""
    from daecore.storage.integrity import serving_index_encryption_probe

    return serving_index_encryption_probe(config)


def _content_bearing_state(path: Path) -> str:
    """Lazy adapter shared by the probe and its repair verifier."""
    from daecore.storage.integrity import content_bearing_state

    return content_bearing_state(path)


def _check_plaintext_at_rest(config=None) -> ProbeFinding:
    """Map the authoritative plaintext census to a repair finding.

    The probe reports paths only. It never renders or retains record content,
    and an unreadable subject is a warning rather than a clean result.
    """
    from daecore.storage.integrity import inspect_plaintext_residue

    presence, detail = _encrypted_store_presence(config)
    if presence == "error":
        return ProbeFinding(
            "plaintext-at-rest",
            "WARN",
            "at-rest policy could not be evaluated because encrypted-store "
            f"presence is unknown ({detail})",
        )

    report = inspect_plaintext_residue(
        home(),
        config,
        serving_probe=_serving_index_memory_probe,
        candidates_supplier=lambda current: (
            *_plaintext_wal_residues(current),
            *_plaintext_auxiliary_residues(current),
            *_plaintext_index_residues(current),
        ),
        bearing_probe=_content_bearing_state,
    )
    if report.exposed_paths:
        return ProbeFinding(
            "plaintext-at-rest",
            "ACTIVATION",
            "encrypted-only storage is active but plaintext durable artifacts "
            "remain: "
            + ", ".join(map(str, report.exposed_paths))
            + ". A plaintext serving index heals with "
            "`daecore refresh --all --cold`, followed by `daecore restart`. "
            "Retired application journals, stamp ledgers, and forget snapshots "
            "must be preserved until encrypted reads prove their content is "
            "served, then removed. Paths only; record content is never rendered.",
        )
    if report.unverified_reasons:
        return ProbeFinding(
            "plaintext-at-rest",
            "WARN",
            "at-rest exposure could not be verified: "
            + "; ".join(report.unverified_reasons)
            + ". Repair read access or checkpoint the index, then run Doctor again.",
        )
    return ProbeFinding(
        "plaintext-at-rest",
        "OK",
        "no plaintext memory-content or derived-index artifacts were found",
    )


__all__ = ["_check_plaintext_at_rest"]
