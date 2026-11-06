## 2037年08月24日 - 図版の説明が見本から消える

- **Issue:** Mossleaf's theme catalogue displayed a finished drawing without the authored description that accompanied it in the source picture list.
- **Root Cause:** The catalogue copied the image path into its preview card but left the description behind when constructing the figure element.
- **Fix:** Carry the path and description together into the figure and inspect the generated page with images disabled to check the reading order.

## 2037年10月08日 - 見出しの余白が狭くなる

- **Issue:** A wrapping chapter heading sat too close to the first paragraph when the notebook theme was opened in a narrow preview window.
- **Root Cause:** A demonstration rule set the heading's height from a single-line sample and did not allow its text box to grow with the title.
- **Fix:** Let the heading use its natural height and compare the short and long sample titles before changing the surrounding paragraph spacing.

## 2037年12月09日 - 空の分類ページが残る

- **Issue:** The sidebar kept a link to an empty tag page after the final essay using that tag was removed from the current Mossleaf notebook.
- **Root Cause:** Navigation was assembled from an earlier tag list before the builder had finished collecting the essays visible in this build.
- **Fix:** Assemble the sidebar from the completed tag index and confirm that an empty list removes both the generated page and its navigation link.
