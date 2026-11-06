+++
title = "Mossleaf theme catalogue"
date = "2037-09-18"
layout = "theme-notebook"
+++

The theme catalogue is a local preview of Mossleaf's page frames. It gives a theme author a stable place to compare typography, illustration placement and keyboard navigation before choosing a default frame for a small documentation site.

## Sample pages

The catalogue includes a reading page, a picture index and a short contributor list. Each sample uses authored text with different paragraph lengths. This makes a cramped heading or an oversized illustration visible without requiring a separate demonstration site for every theme.

## Typography

The reading sample combines a short title with a longer subtitle and several levels of headings. Its font choices stay in the theme description. The page builder copies those choices into the preview stylesheet so the catalogue and an ordinary generated site show the same text geometry.

## Image placement

The picture index contains both portrait and landscape illustrations. Captions remain part of their figure elements. When the grid narrows, the catalogue preserves the reading order from the source page, letting keyboard navigation follow the same sequence as the visible gallery.

## Quiet decoration

Decorative leaves and corner ornaments use empty image descriptions. They must not interrupt a screen reader's reading of the page title or its navigation. The catalogue places an ornament near a long heading to reveal overlaps that a shorter sample would conceal.

## Local preview

The author opens the catalogue from the local build directory. Links between samples use paths within that directory, and the preview names any missing illustration. The catalogue can therefore be checked while disconnected from a network and shared as an ordinary folder.
