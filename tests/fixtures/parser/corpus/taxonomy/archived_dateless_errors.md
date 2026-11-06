## Archived 2037-08-14 (4 entries)

## Caption baseline alignment

- **Issue:** A wrapping caption began at a different vertical position from the short caption beside it in the illustrated notebook preview.
- **Root Cause:** The gallery aligned the caption paragraphs as separate grid elements instead of keeping each paragraph with its own figure.
- **Fix:** Keep each caption inside its figure and compare a tall drawing with a wide drawing before adjusting the space around the whole row.

## - Small thumbnail labels

- **Issue:** The label beneath a small thumbnail was clipped when the author used a longer plant name than the catalogue's short example names.
- **Root Cause:** The label container inherited a fixed height from the initial sample instead of allowing text to wrap within the figure width.
- **Fix:** Remove the fixed label height and use a long botanical name in the small-screen sample to show whether the new wrapping remains readable.

## Accent colour preview

- **Issue:** Several palette names appeared beside the same coloured swatch, even though the theme description assigned a different colour to each entry.
- **Root Cause:** The sampler changed the text on a reused swatch element while keeping the colour chosen for the first item in the palette list.
- **Fix:** Create an independent element for each swatch and inspect the generated palette beside the plain list of names in the theme description.

## Illustration order notes

- **Issue:** Renaming a drawing changed its position in the gallery preview while the author had left the illustration catalogue sequence untouched.
- **Root Cause:** The preview sorted source filenames, whereas the ordinary notebook page followed the explicitly ordered illustration entries.
- **Fix:** Use the catalogue sequence for both views and include a sample whose filenames sort differently from the intended order of the drawings.

## Archived 2037-09-18 (4 entries)

## Repeated chapter names

- **Issue:** The contents links for two chapters named Sketches both opened the earlier chapter, leaving the later one unreachable from the sidebar.
- **Root Cause:** The contents builder recreated heading identifiers from visible text instead of using the identifiers already assigned to each node.
- **Fix:** Read identifiers from the completed heading tree and check both links in an essay containing repeated chapter names and distinct body text.

## Narrow essay title

- **Issue:** A decorative leaf covered the final word of a long essay title after that title wrapped onto another line in a narrow preview window.
- **Root Cause:** The ornament was positioned against the title's first line rather than the complete text box produced by the wrapped heading.
- **Fix:** Position the ornament outside the title box and compare a short title with a long botanical title before choosing its final offset.

## Quiet quotation margin

- **Issue:** A block quotation extended beyond the reading column when an author included a long italic phrase near the end of its opening line.
- **Root Cause:** The quotation combined a fixed width with its own side padding, making its rendered box wider than the column that contained it.
- **Fix:** Let the quotation fit its containing column and inspect the long phrase at narrow and wide sizes alongside an ordinary paragraph.

## Print heading placement

- **Issue:** The printed notebook left a chapter heading alone at the bottom of a sheet, with its first paragraph starting on the following page.
- **Root Cause:** The print stylesheet allowed a break immediately after a heading, ignoring the nearby paragraph that introduced the chapter.
- **Fix:** Keep a heading with its following paragraph and preview a chapter that begins just above a page boundary in the generated print view.

## Archived 2037-10-29 (4 entries)

## Optional image credits

- **Issue:** A figure without an author name still displayed a blank credit line below its caption, creating an unexplained gap in the sample gallery.
- **Root Cause:** The template opened the credit paragraph before inspecting the optional author field, so an empty field still created a page element.
- **Fix:** Create the paragraph only when an author is named and compare adjacent figures that differ only in whether they carry that field.

## Literal example headings

- **Issue:** A heading shown inside a code example appeared as a contents entry in a draft catalogue page, although it was part of the displayed sample.
- **Root Cause:** The catalogue's own example index scanned the raw sample text instead of using the heading nodes in the rendered document tree.
- **Fix:** Build the catalogue index from document nodes and include a heading-shaped comment inside a sample so the example stays visibly intact.

## Empty tag navigation

- **Issue:** Removing the final essay with a particular tag left an empty tag page linked from the notebook's sidebar after the next local build.
- **Root Cause:** The sidebar was assembled from the earlier tag list before the builder finished collecting the essays visible in that build.
- **Fix:** Construct navigation from the completed tag index and verify that removing its last essay also removes the empty page's sidebar link.

## Draft illustration labels

- **Issue:** An unfinished sketch looked like a missing image because the gallery omitted the draft label that the author had supplied in the catalogue.
- **Root Cause:** The preview card copied the image path and caption but did not carry the optional draft label into the generated figure.
- **Fix:** Preserve the label with the figure data and inspect an unfinished sketch beside a completed drawing in the notebook's picture index.

## Archived 2037-12-09 (4 entries)

## Stylesheet sequence

- **Issue:** The theme catalogue showed a larger paragraph gap than the ordinary notebook, even though both pages selected the same reading theme.
- **Root Cause:** A demonstration stylesheet followed the base theme rules and changed paragraph spacing outside the panel it was meant to illustrate.
- **Fix:** Limit demonstration rules to their own panels and compare a plain essay rendered through the catalogue and through the ordinary site build.

## Figure reading order

- **Issue:** Keyboard focus jumped from the first illustration to the final caption when a wide gallery rearranged its figures into several columns.
- **Root Cause:** The theme changed document order to achieve its visual layout instead of leaving the authored sequence intact beneath the grid.
- **Fix:** Keep the catalogue's figure order in the document and use layout rules for positioning, then traverse the entire gallery with the keyboard.

## Chapter summary spacing

- **Issue:** A short chapter summary touched the opening illustration when the author left out the optional introduction paragraph on that page.
- **Root Cause:** The spacing rule depended on an introduction element being present instead of describing the relationship between the summary and figure.
- **Fix:** Give the summary and following figure an explicit gap and preview pages with and without an introduction before changing the theme defaults.

## Local preview links

- **Issue:** Opening the notebook from a local folder sent a gallery link outside the generated site instead of to the adjacent illustration index.
- **Root Cause:** The theme example used a leading slash for the link, treating the local filesystem root as if it were the site's output directory.
- **Fix:** Generate the link relative to the containing page and follow it from both the notebook index and a nested essay in the local preview.
