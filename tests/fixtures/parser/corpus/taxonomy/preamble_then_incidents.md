Mossleaf notebook preview journal

This journal collects observations made while building a small illustrated notebook with Mossleaf. The notebook is fictional, and its drawings are simple stand-ins for garden sketches. The examples give theme contributors a shared page to inspect when they discuss how headings, captions and navigation behave.

The local preview contains an introductory essay, a picture index and a few short notes. Each page is generated from authored text and an explicit illustration list. A contributor can open the resulting folder without a network connection and follow its links in the same way as a reader of the finished notebook.

The opening essay uses headings of different lengths. One title fits on a single line, another wraps in a narrow window, and a botanical name supplies a long word. These details help distinguish a layout that happens to fit one sample from a layout that gives ordinary prose enough room.

The gallery combines portrait and landscape drawings. Some figures have short captions, others have longer descriptions, and one drawing has no visible credit. The catalogue keeps those choices explicit so an unexpected blank line can be traced to a particular figure rather than hidden in a generic spacing rule.

Contributors inspect the source page and its generated HTML together. The source explains what the author intended to show; the generated page shows where the builder placed that material. A difference between them belongs in a concrete observation that names the affected element and the smallest useful check.

The theme sampler uses the same stylesheet order as an ordinary notebook. Demonstration panels have their own local rules, and those rules should not change the surrounding essay. Comparing the sampler with the plain generated page is a useful way to notice a decoration that has escaped its intended panel.

Keyboard navigation follows the document's authored order. A sidebar may appear beside the essay on a wide screen, but changing its visual placement should not make focus jump between unrelated parts of the page. Contributors follow the contents links before inspecting colours or other purely decorative choices.

Image descriptions are authored text, not guesses assembled from filenames. A caption can be visible beneath a figure while a description serves a reader who cannot see the image. The preview keeps both fields available so a theme change can be checked without conflating those different purposes.

The dated entries below record the outcome of individual preview sessions. They are deliberately shorter than this introduction. Each entry identifies an observed page problem, its immediate explanation and the corresponding change to the notebook example.

## 2037-08-24 - Mossleaf contents link order

- **Issue:** The picture index listed chapter links in alphabetical order even though the essay introduced those chapters in a different reading sequence.
- **Root Cause:** The sidebar reused the catalogue's name-sorted lookup rather than the ordered heading nodes from the completed essay document.
- **Fix:** Render the sidebar from the heading sequence and follow its links from the first chapter to the final notes in the local preview.

## 2037-10-08 - Figure credit spacing

- **Issue:** A drawing without a named author left an unexplained blank line below its caption, unlike an otherwise identical neighbouring figure.
- **Root Cause:** The theme created the credit paragraph before checking the optional author field, so an empty field still produced layout space.
- **Fix:** Omit the credit element when the field is empty and compare the two figures again at both narrow and wide preview sizes.
