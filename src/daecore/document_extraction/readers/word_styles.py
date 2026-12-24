"""What a Word document's styles say of the text that names them."""
from __future__ import annotations

from dataclasses import dataclass

from daecore.document_extraction.limits import NESTING
from daecore.document_extraction.readers.office_xml import is_on
from daecore.document_extraction.readers.word_xml import W

_VANISH = f'{W}rPr/{W}vanish'


@dataclass(frozen=True, slots=True)
class Style:
    """A style's name, and whether it hides the text that takes it."""

    name: str = ''
    hides: bool = False


class WordStyles:
    """The style each paragraph takes, and whether Word hides a run's text."""

    def __init__(self, root):
        styles = list(root.iter(W + 'style'))
        # The first of two styles with one id counts, and the last of two defaults.
        elements = {(_kind(style), style.get(W + 'styleId')): style for style in reversed(styles)}
        # Read once: a long document asks for a style once per paragraph and per run.
        self._styles = {key: Style(_name(style), _hides(style, elements)) for key, style in elements.items()}
        self._default = next((Style(_name(style), _hides(style, elements)) for style in reversed(styles)
                              if _kind(style) == 'paragraph' and is_on(style.get(W + 'default'))), Style())
        self._hidden_by_default = _says(root, f'{W}docDefaults/{W}rPrDefault/{_VANISH}') or False

    def of_paragraph(self, paragraph) -> Style:
        """The paragraph style a paragraph names, else the document's default."""
        return self._named(paragraph.find(f'{W}pPr/{W}pStyle'), 'paragraph', self._default)

    def hides(self, run, paragraph_style: Style) -> bool:
        """Whether Word's ``vanish`` setting hides a run's text. The run's own setting decides, else the document's
        defaults if they hide it. Its two styles cancel each other out when both hide it (ISO 29500-1, 17.7.3)."""
        says = _says(run, _VANISH)
        if says is not None:
            return says
        character_style = self._named(run.find(f'{W}rPr/{W}rStyle'), 'character', Style())
        return self._hidden_by_default or character_style.hides != paragraph_style.hides

    def _named(self, reference, kind: str, otherwise: Style) -> Style:
        return otherwise if reference is None else self._styles.get((kind, reference.get(W + 'val')), otherwise)


def _kind(style) -> str:
    return style.get(W + 'type', 'paragraph')


def _name(style) -> str:
    name = style.find(W + 'name')
    return '' if name is None else name.get(W + 'val', '')


def _hides(style, elements: dict) -> bool:
    """What the nearest style that sets it says, from this one through the styles it is based on."""
    for _level in range(NESTING):  # two styles can be based on each other
        if style is None:
            break
        if (says := _says(style, _VANISH)) is not None:
            return says
        based = style.find(W + 'basedOn')
        style = None if based is None else elements.get((_kind(style), based.get(W + 'val')))
    return False


def _says(element, path: str) -> bool | None:
    vanish = element.find(path)
    return None if vanish is None else is_on(vanish.get(W + 'val', 'true'))
