from __future__ import annotations


def _event_health():
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    return next(
        health
        for health in build_builtin_catalog().health_contracts.values()
        if health.provider_id == 'observability.event-schema.provider'
    )


def test_campaign_event_verification_includes_retained_query_archives(tmp_path) -> None:
    from daecore.observability.assurance_provider import (
        EventSchemaCampaignProvider,
        EventSchemaProvider,
    )
    from daecore.observability.telemetry_seal import (
        archive_dir,
        configure_telemetry_key,
    )

    configure_telemetry_key(b'k' * 32)
    retained = archive_dir(tmp_path / 'queries.jsonl')
    retained.mkdir()
    (retained / ('0' * 64 + '.jsonl.enc')).write_text(
        'dtl1:not-valid-base64\n',
        encoding='utf-8',
    )
    health = _event_health()
    bounded = EventSchemaProvider(tmp_path)

    # Monitoring observation stays bounded to the live ring.
    assert bounded.observe(health).verdict.value == 'pass'

    campaign = EventSchemaCampaignProvider(bounded, tmp_path)
    plan = campaign.plan(health)
    result = campaign.observe_campaign(health, plan, lambda _done, action=None: None)

    assert result.verdict.value == 'fail'
    assert result.reason_code == 'event_schema_integrity_failed'
    assert result.counts['issues'] == 1
    assert result.counts['integrity_failures'] == 1
