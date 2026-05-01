---
title: Feature flag scope
date: 2026-03-08
---

# Feature flag scope

## Context

Feature flags spreading across services; consistency hard to track.

## Decision

LaunchDarkly is canonical for runtime toggles; build-time flags use
env vars; rollout flags require an expiry date.

## Consequences

- Stale flag cleanup gets a quarterly cadence.
- All flags ship with owner metadata.
