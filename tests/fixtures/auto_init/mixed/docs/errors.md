## 2026-04-12 - Stripe webhook signature mismatch in production

- **Issue:** All Stripe webhook events 400'd with `signature mismatch` for ~3h after deploy.
- **Root Cause:** New deploy serialized the request body via `JSON.stringify(req.body)` before HMAC verification; Stripe expects the *raw* body bytes.
- **Fix:** Capture `req.rawBody` (Buffer) at the proxy layer and verify HMAC against that, not the parsed object.
- **Verification:** Replayed last 24h of stored webhooks; all verified clean.

## 2026-04-19 - Lockup on currency conversion under load

- **Issue:** p99 latency spiked from 50ms → 8s under 5x normal traffic; affected every endpoint that touched the catalog.
- **Root Cause:** Currency-conversion cache used `Map<string, Promise<Rate>>` with a per-pair lock; a stuck Promise blocked all subsequent calls.
- **Fix:** Bound the in-flight count via a semaphore (`max=64`), and add a 5s timeout on each conversion.
- **Verification:** Load test at 10x baseline now sustains <100ms p99.
