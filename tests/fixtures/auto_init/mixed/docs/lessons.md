## 2026-04-10

- TRAP (2026-04-10): bcrypt cost factor 10 is too low for modern hardware; bump to 12+.
- PATTERN (2026-04-10): every secret-handling utility carries a unit test that hashes a known value and asserts the cost factor.

## 2026-04-17

- REVIEW_PATTERN (2026-04-17): JWT validation must verify `iss`, `aud`, AND `exp`; signature alone is necessary but insufficient.
- TRAP (2026-04-17): `Date.now()` is millisecond UTC, but `time.time()` (Python) is float seconds. Mixing in cross-language compare is a foot-gun.
- PATTERN (2026-04-17): one canonical timestamp helper per language; cross-language compare goes through ISO 8601 strings.
