## - 2037-08-12 Missing image captions

- **Issue:** Mossleaf's gallery page displayed the photographs but left their captions outside the generated figure elements.
- **Root Cause:** The image-list template ended each figure before consulting the caption field in the page's picture catalogue.
- **Fix:** Render the caption within its figure and inspect the generated page with both a short label and a wrapping sentence.

## - 2037-09-05 Repeated theme swatches

- **Issue:** The theme sampler placed the same swatch beside several different colour names, making the preview difficult to compare.
- **Root Cause:** A loop reused the first swatch element while updating the visible label for each later entry in the theme palette.
- **Fix:** Create a separate swatch element for every palette entry and check the sampler against a handwritten list of colour names.
