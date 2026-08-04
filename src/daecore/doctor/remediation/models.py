"""Model-cache (reranker/classifier) warm remediations."""

from __future__ import annotations

from daecore.doctor.remediation._common import (
    RemediationContext,
    RemediationOutcome,
)


def _remediate_warm_reranker(ctx: RemediationContext) -> RemediationOutcome:
    """Re-download the reranker bundle by replaying the warm step."""
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would run `daecore runtime warm` to refresh reranker bundle',
        )
    try:
        from daecore.doctor.checks import _check_reranker_cache
        from daecore.inference.warm import warm_models
        reranker_available = warm_models(ctx.config)
        if reranker_available is False:
            return RemediationOutcome(
                status='skipped',
                detail='reranker requires CUDA; search will serve fusion-only',
            )
        finding = _check_reranker_cache(ctx.config)
        if finding.status != 'OK':
            return RemediationOutcome(
                status='error',
                detail=f'warm completed but reranker check is still {finding.status}: {finding.message}',
            )
        return RemediationOutcome(status='fixed', detail='reranker bundle refreshed')
    except ImportError:
        return RemediationOutcome(
            status='error',
            detail='daecore.inference.warm.warm_models not importable in this build',
        )
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(status='error', detail=f'warm failed: {exc}')


def _remediate_warm_classifier(ctx: RemediationContext) -> RemediationOutcome:
    """Stage the comprehension-classifier bundle by replaying the warm step.

    Mirrors :func:`_remediate_warm_reranker`. ``warm_classifier`` is best-effort
    and never raises, so success is confirmed by re-running the check rather
    than by the staging call returning."""
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would run `daecore runtime warm` to stage classifier bundle',
        )
    try:
        from daecore.doctor.checks import _check_classifier_cache
        from daecore.inference.warm import warm_models
        warm_models(ctx.config)
        finding = _check_classifier_cache(ctx.config)
        if finding.status != 'OK':
            return RemediationOutcome(
                status='error',
                detail=f'warm completed but classifier check is still {finding.status}: {finding.message}',
            )
        return RemediationOutcome(status='fixed', detail='classifier bundle staged')
    except ImportError:
        return RemediationOutcome(
            status='error',
            detail='daecore.inference.warm.warm_models not importable in this build',
        )
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(status='error', detail=f'warm failed: {exc}')
