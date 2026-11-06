## 2037-08-24 - Mossleaf thumbnail captions

  - **Issue:** A narrow gallery placed a long caption below the next thumbnail instead of beneath the picture it described.
  - **Root Cause:** The theme aligned captions as independent grid items, so a wrapping line changed their position relative to the figures.
  - **Fix:** Keep the caption inside its figure and let the figure establish its own height within the gallery grid.
  - **Check:** Compare portrait and landscape drawings with captions of different lengths in the small-screen catalogue view.

## 2037-10-08 - Duplicate contents labels

  - **Issue:** Two essay sections named Sketches shared a contents destination, leaving the later section unreachable from the sidebar.
  - **Root Cause:** The sidebar recreated heading identifiers from their labels instead of reading the identifiers already assigned to the nodes.
  - **Fix:** Preserve the node identifiers and check both contents links after adding a repeated heading to the sample essay.

## 2037-12-09 - Theme preview ornaments

  - **Issue:** A decorative leaf covered the final word of a long page title when the illustrated theme was viewed in a narrow window.
  - **Root Cause:** The ornament used an absolute position based on the title's first line, without allowing room for another line of text.
  - **Fix:** Position the ornament outside the title's text box and let the heading determine the height of its own surrounding region.
  - **Check:** Open a short title and a wrapping title with keyboard focus on the first link, confirming that the ornament obscures neither.
