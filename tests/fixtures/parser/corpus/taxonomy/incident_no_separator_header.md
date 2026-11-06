## 2037-10-17 Nested contents list disappears

- **Issue:** Mossleaf's guide preview showed the chapter names but omitted the smaller headings from the table of contents sidebar.
- **Root Cause:** The sidebar builder discarded children when a chapter had introductory prose before its first smaller heading.
- **Fix:** Retain the chapter's child list while rendering its introduction and inspect a guide containing both kinds of material.

## 2037-11-03 Empty photo credit line

- **Issue:** A picture with no author name left an empty credit line beneath its caption, adding an unexplained gap to the gallery.
- **Root Cause:** The figure template created the credit paragraph before checking whether the optional author field held any text.
- **Fix:** Construct the credit paragraph only for a named author and compare neighbouring figures with and without that optional field.
