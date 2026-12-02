"""The declared title, lead and date options shared by text readers."""
import re

from daecore.time_utils import leading_instant


def reader_metadata(fields, options, stem, sections):
    def field(option, default=None):
        key = options.get(option, default)
        return fields.get(key) if isinstance(key, str) else None

    title = field('title_field', 'title')
    if not title and options.get('doc_title_from_first_h1', True):
        title = next((s.title for s in sections if s.level == 1 and s.title), None)
    if not title and options.get('title_from_filename', True):
        title = stem
    description = field('lead_field')
    lead = f'{title} — {description}' if title and description and title != description else title or description

    stated = field('date_field', 'date')
    date_prefix = r'\d{4}-\d{2}-\d{2}'
    date = None
    if stated and re.match(date_prefix, stated):
        # A timestamp that names its offset keeps its UTC instant; anything else keeps its day.
        date = leading_instant(stated) or stated[:10]
    elif options.get('date_from_filename', True) and re.match(date_prefix, stem):
        date = stem[:10]
    return title, lead, date
