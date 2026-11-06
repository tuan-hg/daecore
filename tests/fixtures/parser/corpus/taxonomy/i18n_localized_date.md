## 2037年08月12日 - 画像一覧の並び順が変わる

- **Issue:** Mossleaf's illustration list changed order after a drawing was renamed, even though the author had left its place in the picture catalogue unchanged.
- **Root Cause:** The gallery preview used directory order while the ordinary notebook page used catalogue order, so the two views disagreed about the same group of drawings.
- **Fix:** Use the authored catalogue sequence in both views and check a sample whose picture names deliberately sort differently from their intended reading order.

## 2037年09月05日 - 長い見出しが飾りに重なる

- **Issue:** A long essay heading wrapped beneath a decorative leaf in the illustrated theme, hiding the end of the title on a narrow screen.
- **Root Cause:** The ornament was positioned against the first heading line rather than the heading's complete text box, which could grow when the title wrapped.
- **Fix:** Place the ornament outside the heading box and compare a short title with a long botanical title in the same small-screen preview.

## 2037-10-17 - Mossleaf caption spacing

- **Issue:** A gallery without picture credits left blank lines beneath several captions, making the page look as if some author names had failed to load.
- **Root Cause:** The figure template created a credit paragraph before checking whether the optional author field contained any text for that illustration.
- **Fix:** Create the paragraph only for a named author and inspect neighbouring figures with and without credits to confirm that their spacing remains intentional.

## 2037年11月03日 - 目次のリンク先が重なる

- **Issue:** Repeated subsection titles led to duplicate contents destinations, so the sidebar could reach the first occurrence but not the later section.
- **Root Cause:** The contents builder guessed identifiers from visible text instead of keeping the identifiers assigned to each heading in the completed document tree.
- **Fix:** Read the identifiers from the heading nodes and follow every contents link in an essay containing several sections with the same short title.
