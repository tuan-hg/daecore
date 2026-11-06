## 2037-08-12 - Mossleaf gallery caption gap

- **Issue:** A fern illustration appeared without its authored caption in the local gallery preview.
- **Root Cause:** The figure template closed before reading the optional caption field.
- **Fix:** Place the caption inside the figure and inspect the rendered gallery with a long description.
