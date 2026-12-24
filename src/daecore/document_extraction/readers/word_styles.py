"""What a Word document's styles say of the text that names them."""
from __future__ import annotations

from daecore.document_extraction.readers.word_xml import W, is_on

_VANISH = f'{W}rPr/{W}vanish'


class WordStyles:
    """The name of each paragraph's style, and whether Word hides a run's text."""

    def __init__(self, root):
        styles = list(root.iter(W + 'style'))
        # Read once: a long document asks for a style name once per paragraph. The first of two styles with one id
        # counts, and the last of two defaults.
        first = {style.get(W + 'styleId'): style for style in reversed(styles)}
        self._names = {style_id: _name(style) for style_id, style in first.items() if _is_paragraph_style(style)}
        self._default_name = next((_name(style) for style in reversed(styles)
                                   if _is_paragraph_style(style) and is_on(style.get(W + 'default'))), '')
        self._styles = {style.get(W + 'styleId'): style for style in styles}
        # A paragraph that names no style takes the document's default paragraph style.
        self._default_paragraph = next((style.get(W + 'styleId') for style in styles
                                        if style.get(W + 'type') == 'paragraph' and is_on(style.get(W + 'default'))),
                                       None)
        self._hidden_by_default = _says(root, f'{W}docDefaults/{W}rPrDefault/{_VANISH}') or False

    def name_of(self, paragraph) -> str | None:
        """The name of the paragraph style a paragraph takes: the one it names, else the document's default."""
        named = paragraph.find(f'{W}pPr/{W}pStyle')
        return self._names.get(None if named is None else named.get(W + 'val'), self._default_name)

    def of_paragraph(self, paragraph) -> str | None:
        """The id of the style a paragraph takes."""
        style = paragraph.find(f'{W}pPr/{W}pStyle')
        return self._default_paragraph if style is None else style.get(W + 'val')

    def hides(self, run, paragraph_style: str | None) -> bool:
        """Whether Word's ``vanish`` setting hides a run: as its own properties set it, else its character style,
        else its paragraph's style, each through the styles it is based on, else the document's defaults. The first
        that says decides; Word's switching of a setting both styles give is not followed."""
        says = _says(run, _VANISH)
        if says is None:
            character = run.find(f'{W}rPr/{W}rStyle')
            says = self._style_says(None if character is None else character.get(W + 'val'))
        if says is None:
            says = self._style_says(paragraph_style)
        return self._hidden_by_default if says is None else says

    def _style_says(self, style_id: str | None) -> bool | None:
        """What the nearest style that sets it says, from this one through the styles it is based on."""
        seen: set[str] = set()
        while style_id and style_id not in seen and style_id in self._styles:
            seen.add(style_id)
            style = self._styles[style_id]
            says = _says(style, _VANISH)
            if says is not None:
                return says
            based = style.find(W + 'basedOn')
            style_id = None if based is None else based.get(W + 'val')
        return None


def _is_paragraph_style(style) -> bool:
    return style.get(W + 'type') == 'paragraph'


def _name(style) -> str | None:
    name = style.find(W + 'name')
    return None if name is None else name.get(W + 'val')


def _says(element, path: str) -> bool | None:
    vanish = element.find(path)
    return None if vanish is None else is_on(vanish.get(W + 'val', 'true'))
