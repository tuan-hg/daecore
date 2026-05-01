---
title: Catalog runbooks
---

# Catalog runbooks

## Currency feed stale

Currency conversion uses cached rates; a >24h stale feed triggers a
hard read-failure rather than serving stale rates.

## SKU activation

New SKUs require a 1h cache warmup before going live.
