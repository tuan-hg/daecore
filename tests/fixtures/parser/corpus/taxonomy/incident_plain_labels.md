## 2037-08-12 - Mossleaf book index wraps unevenly

- Issue: A long essay title pushed its page number below the neighbouring entries in the generated book index, leaving a confusing gap.
- Cause: The index template put each title and number in separate wrapping containers instead of keeping them together as one list item.
- Fix: Keep the number beside the final title line and allow the title to use the space available within its own index entry.
- Check: Open the sample book at a narrow width and compare a short heading, a long heading and a heading containing a botanical name.

## 2037-09-05 - Caption style appears too early

- Issue: A gallery caption used the decorative heading font even though the selected theme called for the ordinary reading font.
- Cause: The theme preview listed its optional illustration stylesheet before the base rules that establish the reading text styles.
- Fix: Give each theme an explicit stylesheet order and use that same order when building both the preview and an ordinary site.
- Check: Compare the gallery caption with a nearby paragraph, then switch the theme and confirm that both use the selected reading face.

## 2037-10-17 - Contents links select the wrong heading

- Issue: The second section named Notes could not be reached from the contents list; both links opened the first section with that name.
- Cause: The contents builder guessed an identifier from the visible heading instead of using the identifier attached to that heading node.
- Fix: Read identifiers from the completed heading tree and keep duplicate titles visible as separate entries in document order.

## 2037-11-03 - Preview image opens outside the gallery

- Issue: Selecting a thumbnail from a nested page opened a missing image path instead of the full illustration stored beside the gallery.
- Cause: The preview formed image links from the current page directory, although the image catalogue already held the correct relative path.
- Fix: Resolve the catalogue's image path from the site output root and test the thumbnail from both the index and a nested essay page.

## 2037-12-09 - Empty tag page remains in navigation

- Issue: The sidebar still offered a tag page after the author removed the last essay carrying that tag from the current notebook build.
- Cause: The navigation sample was assembled before the builder finished collecting the visible essays for the tag index.
- Fix: Build the tag navigation from the completed index and omit a page whose list of visible essays is empty.
- Check: Remove the final tagged essay in the sample notebook and verify that the page and its sidebar entry disappear together.
