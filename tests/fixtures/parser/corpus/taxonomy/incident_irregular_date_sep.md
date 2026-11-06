## 2037-08-12 — Mossleaf illustration order

- **Issue:** The picture index changed its order between previews, making it difficult for an author to compare captions beside the same drawings.
- **Root Cause:** The gallery builder kept the order returned by directory enumeration instead of the order written in the picture catalogue.
- **Fix:** Walk the catalogue entries in their authored sequence and test the preview with filenames whose alphabetical order differs from that sequence.

## 2037-09-05: Contents panel width

- **Issue:** A long chapter name widened the contents panel until it squeezed the essay column into a much narrower strip than the theme intended.
- **Root Cause:** The panel's intrinsic minimum width included the entire chapter name, even when the label could safely wrap between words.
- **Fix:** Allow the panel labels to wrap within the theme's chosen width and include a long chapter name in the small-screen preview.

## 2037-10-17 — Inline sketch captions

- **Issue:** A caption appeared beside the next sketch instead of the drawing it described when an essay included several small inline figures.
- **Root Cause:** The layout collected captions separately from their figure nodes and paired the two lists after decorative images had been removed.
- **Fix:** Keep each caption attached to its figure throughout rendering and check an essay that alternates decorative and informative illustrations.

## 2037-11-03: Missing heading marker

- **Issue:** A contents link for an essay subsection pointed to a name that was absent from the generated heading, leaving the reader at the page top.
- **Root Cause:** A theme override replaced the heading element and omitted the identifier supplied by Mossleaf's completed document tree.
- **Fix:** Preserve the heading identifier in the override and inspect the generated contents links with the compact and illustrated themes.

## 2037-12-09 — Preview stylesheet order

- **Issue:** The local catalogue showed a different paragraph spacing from the ordinary site, although both pages selected the same notebook theme.
- **Root Cause:** The catalogue inserted its demonstration stylesheet after the theme rules and unintentionally changed the reading column's paragraph gap.
- **Fix:** Scope demonstration rules to their sample panels and compare a plain essay rendered through both entry points before updating the catalogue.
