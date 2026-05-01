<!-- Daecore starter: project terms. `parser = "auto"` detects the heading structure. -->
<!-- A glossary surfaces project-specific terminology so newcomers (human or AI) can map names to concepts quickly. -->

# Glossary

## Idempotency key

A request token (UUID or stable hash) attached to mutating operations so retries don't double-process. The server stores the key; a duplicate key returns the prior result instead of re-executing.

Replace this section with terms specific to your project. The recall surface is most useful when each entry leads with a precise definition followed by a concrete example.
